#!/usr/bin/env python3
"""SP-08 turnkey speculative-drafter catalog, sidecar detection, fit planner, and conversion plans."""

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

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

try:
    import roofline_ceiling as rc  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    rc = None

SCHEMA = "sandrune.drafter_catalog_sp08.v1"
DRAFTER_FAMILIES: tuple[str, ...] = (
    "draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark",
    "draft-lilicorr", "draft-mtp", "draft-simple",
)
TASK_CLASSES: tuple[str, ...] = ("code", "json", "chat")
DRAFT_COST_RATIO: dict[str, float] = dict(_pb.load_planner_catalog("drafter_catalog.draft_cost_ratio"))
VERIFY_OVERHEAD = 1.15
VOCAB_CAP_FAMILIES: frozenset[str] = frozenset({"draft-eagle3", "draft-dflash2", "draft-mtp"})
DRAFTER_ARCH_TO_FAMILY: dict[str, str] = {
    "eagle3": "draft-eagle3", "dflash": "draft-dflash", "dflash2": "draft-dflash2",
    "dspark": "draft-dspark", "lilicorr": "draft-lilicorr",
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

SPEC_BW_TYPE1_WALL_GBS = 100.0
SPEC_BW_AUTO_RECOMMEND_GBS = 120.0
DFLASH2_TREE_NODES_MOE = 4
DFLASH2_TREE_NODES_MOE_OFFLOAD = 2
DFLASH2_DRAFT_MAX_MOE_OFFLOAD = 4
DFLASH2_TREE_NODES_DENSE = 8
LARGE_VOCAB_SP09_THRESHOLD = 128_000
DEFAULT_SP09_DRAFT_VOCAB_LIMIT = 32_768
SP09_DRAFT_VOCAB_FLOOR = 256
MOE_TARGET_ARCHES: frozenset[str] = frozenset({
    "moe", "qwen4exp", "qwen4moe", "qwen35moe", "afmoe", "minicpm5_moe",
    "inkling2", "inkling2_loop", "lfm2moe", "nemotron_h_moe", "deepseek2",
})
FULL_VOCAB_SP09_FAMILIES: frozenset[str] = frozenset({
    "draft-eagle3", "draft-dflash2", "draft-dspark", "draft-mtp",
})
LORA_BASE_DFLASH_FAMILIES: frozenset[str] = frozenset({"draft-dflash", "draft-dflash2"})
TREE_NODES_FLAG = "--spec-draft-tree-nodes"
DEFAULT_TARGET_EXAMPLE = "llama-server"
# All --spec-draft-* binaries parse the flag (#505), but only speculative-simple consumes tree_max_nodes;
# llama-server, llama-cli and llama-speculative warn and fall back to linear draft verification.
TREE_NODES_EXAMPLES: frozenset[str] = frozenset({"llama-speculative-simple"})

_UNRESOLVED = "draft"
_SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_QUANT_TOKEN_RE = re.compile(
    r"^(?:q[2-8]_(?:0|1|k(?:_[sml])?)|iq(?:1_[sm]|2_(?:xxs|xs|s)|3_(?:xxs|xs|s)|4_(?:nl|xs))|f16|bf16|mxfp4)$"
)
_DRAFTER_ALIASES: dict[str, str] = dict(_pb.load_planner_catalog("drafter_catalog.drafter_aliases"))
DRAFTER_ALIASES_SHORT: frozenset[str] = frozenset(_DRAFTER_ALIASES)


class DrafterCatalogError(ValueError):
    """Fail-closed error for invalid catalog queries, fits, or conversion plans."""


@dataclass(frozen=True)
class TargetModel:
    name: str
    arch: str
    vocab_size: int
    ref_quant: str
    ref_size_gib: float
    params_b: float
    source: str


TARGET_MODELS: dict[str, TargetModel] = {
    entry["name"]: TargetModel(**entry)
    for entry in _pb.load_planner_catalog("drafter_catalog.target_models")
}
_REQUIRED_TARGETS: tuple[str, ...] = (
    "Qwen4-35B-A3B", "Qwen3-4B", "Qwen3-8B", "Qwen3-32B",
    "Llama-3.1-8B", "Cascade-3-30B-A3B", "MiniCPM5-15B-A2.5B",
)


@dataclass(frozen=True)
class DrafterEntry:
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
            "drafter_id": self.drafter_id, "spec_type": self.spec_type,
            "target_model": self.target_model, "target_arch": self.target_arch,
            "target_vocab_size": self.target_vocab_size, "vocab_size": self.vocab_size,
            "recommended_quant": self.recommended_quant, "est_size_gib": self.est_size_gib,
            "expected_accept_rate": dict(self.expected_accept_rate),
            "recommended_n_max": self.recommended_n_max,
            "supports_vocab_cap": self.supports_vocab_cap,
            "draft_cost_ratio": self.draft_cost_ratio,
            "recommended_flags": list(self.recommended_flags),
            "sidecar_filename": self.sidecar_filename, "receipt": self.receipt,
        }


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _sidecar_filename(target_model: str, spec_type: str, quant: str) -> str:
    return f"{_slug(target_model)}.{spec_type.removeprefix('draft-')}.{quant}.gguf"


def is_moe_target(target_arch: str, *, is_moe: bool | None = None) -> bool:
    if is_moe is not None:
        return bool(is_moe)
    arch_norm = str(target_arch or "").strip().lower()
    return arch_norm in MOE_TARGET_ARCHES or "moe" in arch_norm


def _normalize_target_example(target_example: str) -> str:
    raw = _pb.require_str(target_example, "target_example", error_cls=DrafterCatalogError)
    base = raw.strip().replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")
    if not base or base in (".", ".."):
        raise DrafterCatalogError(f"target_example must name a binary (got {target_example!r})")
    return base


def tree_nodes_supported(target_example: str = DEFAULT_TARGET_EXAMPLE) -> bool:
    """Return True when target_example consumes --spec-draft-tree-nodes (#490, llama-speculative-simple only)."""
    return _normalize_target_example(target_example) in TREE_NODES_EXAMPLES


def cap_draft_max_for_moe_offload(draft_min: int, draft_max: int) -> int:
    """arxiv:2612.47734 draft-length cap for partially offloaded MoE experts.

    Verification cost is dominated by per-draft-token expert reload from host RAM, so drafts
    beyond DFLASH2_DRAFT_MAX_MOE_OFFLOAD tokens stop paying for themselves; the result never
    drops below draft_min (which matters when draft_min > 4, keeping draft_min <= draft_max).
    """
    lo = _pb.require_int(draft_min, "draft_min", min_value=1, error_cls=DrafterCatalogError)
    hi = _pb.require_int(draft_max, "draft_max", min_value=1, error_cls=DrafterCatalogError)
    return max(lo, min(hi, DFLASH2_DRAFT_MAX_MOE_OFFLOAD))


def _plan_dflash2_tree_nodes(
    target_arch: str,
    *,
    host_bw_gbs: float,
    is_moe: bool | None,
    spec_type: str,
    explicit_request: bool,
    experts_offloaded: bool = False,
    n_cpu_moe: int = 0,
) -> int:
    """Calibrated DFlash2 lattice tree node cap before the #505 target-binary gate."""
    bw = _pb.require_finite_float(host_bw_gbs, "host_bw_gbs", min_value=0.0, error_cls=DrafterCatalogError)
    _pb.require_bool(experts_offloaded, "experts_offloaded", error_cls=DrafterCatalogError)
    cpu_moe = _pb.require_int(n_cpu_moe, "n_cpu_moe", min_value=0, error_cls=DrafterCatalogError)
    raw_st = str(spec_type or "").strip().lower()
    norm_st = _DRAFTER_ALIASES.get(raw_st.removeprefix("draft-"), raw_st)
    if norm_st != "draft-dflash2":
        return 0
    moe = is_moe_target(target_arch, is_moe=is_moe)
    if moe:
        if 0.0 < bw < SPEC_BW_TYPE1_WALL_GBS and not explicit_request:
            return 0
        return DFLASH2_TREE_NODES_MOE_OFFLOAD if (experts_offloaded or cpu_moe > 0) else DFLASH2_TREE_NODES_MOE
    if bw >= SPEC_BW_AUTO_RECOMMEND_GBS:
        return DFLASH2_TREE_NODES_DENSE
    return DFLASH2_TREE_NODES_MOE if explicit_request else 0


def plan_dflash2_tree_nodes(
    target_arch: str,
    *,
    host_bw_gbs: float = 166.9,
    is_moe: bool | None = None,
    spec_type: str = "draft-dflash2",
    explicit_request: bool = False,
    target_example: str = DEFAULT_TARGET_EXAMPLE,
    experts_offloaded: bool = False,
    n_cpu_moe: int = 0,
) -> int:
    """Plan calibrated DFlash2 lattice tree node cap (#490 --spec-draft-tree-nodes).

    Returns 0 unless target_example consumes the flag: only llama-speculative-simple builds a
    tree, so plans for the other binaries omit it and avoid the linear-verification warning (#505).
    With offloaded MoE experts (experts_offloaded or n_cpu_moe > 0, arxiv:2612.47734) the MoE cap
    shrinks from DFLASH2_TREE_NODES_MOE to DFLASH2_TREE_NODES_MOE_OFFLOAD nodes to amortize
    per-verify expert reload latency.
    """
    supported = tree_nodes_supported(target_example)
    nodes = _plan_dflash2_tree_nodes(
        target_arch, host_bw_gbs=host_bw_gbs, is_moe=is_moe, spec_type=spec_type, explicit_request=explicit_request,
        experts_offloaded=experts_offloaded, n_cpu_moe=n_cpu_moe,
    )
    return nodes if supported else 0


def build_sp09_vocab_guidance(
    vocab_size: int,
    *,
    spec_type: str | None = None,
    draft_vocab_limit: int | None = None,
) -> dict[str, Any]:
    """Return SP-09 SANDRUNE_DRAFT_VOCAB_LIMIT guidance for large-vocab (>= 128K) targets."""
    vocab = _pb.require_int(vocab_size, "vocab_size", min_value=0, error_cls=DrafterCatalogError)
    raw_st = str(spec_type or "").strip().lower()
    norm_st = _DRAFTER_ALIASES.get(raw_st.removeprefix("draft-"), raw_st) if raw_st else None
    applies = norm_st is None or norm_st in FULL_VOCAB_SP09_FAMILIES
    large_vocab = vocab >= LARGE_VOCAB_SP09_THRESHOLD
    eff_limit: int | None = None
    if draft_vocab_limit is not None:
        lim = _pb.require_int(draft_vocab_limit, "draft_vocab_limit", min_value=SP09_DRAFT_VOCAB_FLOOR, error_cls=DrafterCatalogError)
        if vocab == 0 or lim < vocab:
            eff_limit = lim
    elif large_vocab and applies and vocab > DEFAULT_SP09_DRAFT_VOCAB_LIMIT:
        eff_limit = DEFAULT_SP09_DRAFT_VOCAB_LIMIT
    frac = round(eff_limit / float(vocab), 4) if (eff_limit is not None and vocab > 0) else 1.0
    savings_pct = round((1.0 - frac) * 100.0, 2) if eff_limit is not None else 0.0
    advisory = ""
    if large_vocab and applies:
        cap_val = eff_limit if eff_limit is not None else DEFAULT_SP09_DRAFT_VOCAB_LIMIT
        advisory = (
            f"SP-09 large-vocab target (vocab={vocab}): set SANDRUNE_DRAFT_VOCAB_LIMIT={cap_val} "
            f"(--draft-vocab-limit {cap_val}, floor {SP09_DRAFT_VOCAB_FLOOR}) on full-vocab drafters "
            f"to cut draft LM-head traffic by {savings_pct:.1f}% once tokenizer frequency order is verified."
        )
    return {
        "vocab_size": vocab,
        "large_vocab": large_vocab,
        "applies_to_drafter": applies,
        "recommended_draft_vocab_limit": eff_limit,
        "active_row_fraction": frac,
        "head_traffic_savings_pct": savings_pct,
        "env_hint": f"SANDRUNE_DRAFT_VOCAB_LIMIT={eff_limit}" if eff_limit is not None else None,
        "cli_flags": ["--draft-vocab-limit", str(eff_limit)] if eff_limit is not None else [],
        "advisory": advisory,
    }


def _flags_for(
    spec_type: str, sidecar: str, n_max: int, vocab_cap: bool, *,
    target_arch: str = "", target_example: str = DEFAULT_TARGET_EXAMPLE,
) -> tuple[str, ...]:
    flags = ["--draft-model", sidecar, "--spec-type", spec_type, "--spec-draft-n-max", str(n_max)]
    if spec_type in ("draft-dflash2", "draft-dspark", "draft-lilicorr"):
        p_min = "0.55" if (spec_type == "draft-dflash2" and target_arch and is_moe_target(target_arch)) else "0.35"
        flags += ["--spec-draft-p-min", p_min]
    if spec_type == "draft-dflash2" and target_arch:
        tree_nodes = plan_dflash2_tree_nodes(
            target_arch, host_bw_gbs=166.9, spec_type=spec_type, target_example=target_example,
        )
        if tree_nodes > 0:
            flags += [TREE_NODES_FLAG, str(tree_nodes)]
    if vocab_cap:
        flags += ["--draft-vocab-limit", "32768"]
    return tuple(flags)


def _build_entry(
    *, drafter_id: str, target_model: str, vocab_size: int, recommended_quant: str,
    est_size_gib: float, accept: tuple[float, float, float], recommended_n_max: int,
    supports_vocab_cap: bool,
) -> DrafterEntry:
    target = TARGET_MODELS[target_model]
    sidecar = _sidecar_filename(target_model, drafter_id, recommended_quant)
    return DrafterEntry(
        drafter_id=drafter_id, spec_type=drafter_id, target_model=target_model,
        target_arch=target.arch, target_vocab_size=target.vocab_size, vocab_size=vocab_size,
        recommended_quant=recommended_quant, est_size_gib=est_size_gib,
        expected_accept_rate={"code": accept[0], "json": accept[1], "chat": accept[2]},
        recommended_n_max=recommended_n_max, supports_vocab_cap=supports_vocab_cap,
        draft_cost_ratio=DRAFT_COST_RATIO[drafter_id],
        recommended_flags=_flags_for(drafter_id, sidecar, recommended_n_max, supports_vocab_cap, target_arch=target.arch),
        sidecar_filename=sidecar, receipt=target.source,
    )


CATALOG_ENTRIES: tuple[DrafterEntry, ...] = tuple(
    _build_entry(**{**row, "accept": tuple(row["accept"])})
    for row in _pb.load_planner_catalog("drafter_catalog.catalog_entries")
)


def _validate_catalog() -> None:
    seen: set[tuple[str, str]] = set()
    for e in CATALOG_ENTRIES:
        key = (e.drafter_id, e.target_model)
        if key in seen:
            raise DrafterCatalogError(f"duplicate catalog entry {key}")
        seen.add(key)
        if e.drafter_id not in DRAFTER_FAMILIES or e.spec_type != e.drafter_id:
            raise DrafterCatalogError(f"bad family id in entry {key}")
        if e.target_model not in TARGET_MODELS or e.target_arch != TARGET_MODELS[e.target_model].arch:
            raise DrafterCatalogError(f"target/arch mismatch in entry {key}")
        if e.recommended_quant not in KNOWN_QUANTS:
            raise DrafterCatalogError(f"unknown quant {e.recommended_quant!r} in entry {key}")
        if set(e.expected_accept_rate) != set(TASK_CLASSES):
            raise DrafterCatalogError(f"accept-rate keys must be {TASK_CLASSES} in entry {key}")
        for task, alpha in e.expected_accept_rate.items():
            if not isinstance(alpha, float) or not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
                raise DrafterCatalogError(f"accept rate {task}={alpha!r} out of (0,1) in entry {key}")
        if e.recommended_n_max < 1 or not (0 < e.vocab_size <= e.target_vocab_size):
            raise DrafterCatalogError(f"n_max or vocab out of range in entry {key}")
        if not math.isfinite(e.est_size_gib) or e.est_size_gib <= 0.0 or not math.isfinite(e.draft_cost_ratio) or e.draft_cost_ratio <= 0.0:
            raise DrafterCatalogError(f"size or draft_cost_ratio invalid in entry {key}")
        flags = e.recommended_flags
        if not flags or len(flags) % 2 != 0 or any(not isinstance(f, str) or not f.startswith("-") for f in flags[0::2]):
            raise DrafterCatalogError(f"recommended_flags must be flag/value pairs in entry {key}")
        if e.supports_vocab_cap != (e.drafter_id in VOCAB_CAP_FAMILIES):
            raise DrafterCatalogError(f"vocab-cap flag mismatch in entry {key}")
    for name in _REQUIRED_TARGETS:
        if name not in TARGET_MODELS or not any(e.target_model == name for e in CATALOG_ENTRIES):
            raise DrafterCatalogError(f"required SP-08 target missing or unmapped: {name}")
    for family in DRAFTER_FAMILIES:
        if not any(e.drafter_id == family for e in CATALOG_ENTRIES):
            raise DrafterCatalogError(f"drafter family has no entry: {family}")


_validate_catalog()


def catalog_entries_for(target_query: str) -> list[DrafterEntry]:
    if not isinstance(target_query, str) or not target_query.strip():
        raise DrafterCatalogError("target_query must be a nonempty string")
    q = target_query.strip().lower()
    return [e for e in CATALOG_ENTRIES if q in e.target_model.lower()]


def entries_for_family(family: str | None = None) -> list[DrafterEntry]:
    if family is not None and family not in DRAFTER_FAMILIES:
        raise DrafterCatalogError(f"unknown drafter family {family!r}; expected one of {DRAFTER_FAMILIES}")
    return [e for e in CATALOG_ENTRIES if family is None or e.drafter_id == family]


def best_entry_for(target_query: str, task_class: str = "code") -> DrafterEntry:
    entries = catalog_entries_for(target_query)
    if not entries:
        raise DrafterCatalogError(f"no catalog entry matches target {target_query!r}")
    if task_class not in TASK_CLASSES:
        raise DrafterCatalogError(f"task_class must be one of {TASK_CLASSES}")

    def score(e: DrafterEntry) -> float:
        alpha = e.expected_accept_rate[task_class]
        n = e.recommended_n_max
        return (1.0 + sum(alpha ** k for k in range(1, n + 1))) / (VERIFY_OVERHEAD + n * e.draft_cost_ratio)

    return max(entries, key=lambda e: (score(e), e.drafter_id))


@dataclass(frozen=True)
class SidecarMatch:
    path: Path
    drafter_id: str | None
    spec_type: str | None
    resolved: bool
    size_gib: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path), "drafter_id": self.drafter_id, "spec_type": self.spec_type,
            "resolved": self.resolved, "size_gib": self.size_gib, "source": self.source,
        }


def _reject_control_chars(value: str, label: str) -> None:
    if _pb.has_control_chars(value) or any(0x80 <= ord(c) <= 0x9F or 0x202A <= ord(c) <= 0x202E or 0x2066 <= ord(c) <= 0x2069 for c in value):
        raise DrafterCatalogError(f"{label} contains control characters: {value!r}")


def _resolve_sidecar_token(token: str) -> str | None:
    parts = re.split(r"[-.]", token.lower())
    if not parts or any(not p for p in parts):
        return None
    if len(parts) == 1 and "_" in parts[0]:
        sub = parts[0].split("_")
        if len(sub) == 2 and all(sub) and "draft" in sub:
            parts = sub
    start, has_leading_draft = 0, False
    if parts[0] == "draft":
        if len(parts) == 1 or (len(parts) == 2 and _QUANT_TOKEN_RE.fullmatch(parts[1])):
            return _UNRESOLVED
        has_leading_draft, start = True, 1
    family = _DRAFTER_ALIASES.get(parts[start])
    if family is None:
        return None
    rest = parts[start + 1:]
    if not rest:
        return family
    if has_leading_draft:
        return family if (len(rest) == 1 and _QUANT_TOKEN_RE.fullmatch(rest[0])) else None
    if rest == ["draft"] or (len(rest) == 1 and _QUANT_TOKEN_RE.fullmatch(rest[0])):
        return family
    if len(rest) == 2 and "draft" in rest:
        other = rest[0] if rest[1] == "draft" else rest[1]
        if _QUANT_TOKEN_RE.fullmatch(other):
            return family
    return None


def _target_base_stem(target_gguf_path: Path) -> str:
    return _SHARD_SUFFIX_RE.sub("", target_gguf_path.stem)


def is_drafter_gguf_tensor_compatible(
    meta: dict[str, Any],
    tensors: Any,
    spec_type: str | None = None,
) -> tuple[bool, str]:
    """Validate draft GGUF tensor names against mainline SandRunes loader contracts."""
    if not meta.get("_header_complete", False) or not tensors:
        return True, "ok"
    names = {str(t.get("name") or "") for t in tensors}
    if "dspark_fuse.weight" in names or any(n.endswith(".dflare_norm.weight") for n in names):
        return False, "unsupported_dflare_dspark_export_missing_fc_and_markov_w2"
    has_alt_backbone = ("dflash.dsv4.hc_mult" in meta) or ("dflash.attention.q_lora_rank" in meta)
    has_blk = any(n.startswith("blk.") for n in names)
    if not has_alt_backbone and (
        "markov_w1.weight" in names
        or (spec_type == "draft-dspark" and has_blk and len(names) >= 2)
    ):
        if "markov_w2.weight" not in names:
            return False, "dspark_missing_markov_w2_weight"
    arch = str(meta.get("general.architecture") or "").strip().lower()
    if (
        arch == "dflash"
        and not has_alt_backbone
        and not bool(meta.get("dflash.no_encoder"))
        and has_blk
        and len(names) >= 2
        and "fc.weight" not in names
    ):
        return False, "dflash_missing_fc_weight"
    return True, "ok"


def _header_drafter_info(path: Path) -> tuple[str | None, str | None, frozenset[str]]:
    if rc is None:
        return None, None, frozenset()
    try:
        meta, tensors = rc.read_gguf_header_and_tensors(path)
    except (OSError, ValueError, KeyError, RuntimeError):
        return None, None, frozenset()
    raw_arch = meta.get("general.architecture")
    arch = raw_arch.lower() if isinstance(raw_arch, str) else None
    if arch is None:
        return None, None, frozenset()
    inferred = DRAFTER_ARCH_TO_FAMILY.get(arch)
    if arch == "dflash":
        if "dflash.selector_top_k" in meta:
            inferred = "draft-dflash2"
        elif any(k in meta for k in ("dflash.has_markov_context", "dflash.sample_from_anchor", "dflash.has_confidence_head")):
            inferred = "draft-dspark"
        else:
            inferred = "draft-dflash"
    compat_ok, _reason = is_drafter_gguf_tensor_compatible(meta, tensors, inferred)
    if not compat_ok:
        return arch, None, frozenset({"__incompatible__"})
    return arch, inferred, DRAFTER_ARCH_COMPATIBLE_FAMILIES.get(arch, frozenset())


def _header_arch(path: Path) -> str | None:
    return _header_drafter_info(path)[0]


def _match_prefix_sidecar(cand_stem: str, base_stem: str) -> str | None:
    c_parts = [p for p in re.split(r"[-._]+", cand_stem) if p]
    b_parts = [p for p in re.split(r"[-._]+", base_stem) if p]
    if len(c_parts) < 3 or len(b_parts) < 2:
        return None
    family = _DRAFTER_ALIASES.get(c_parts[0])
    if family is None:
        return None
    rejoined = cand_stem[len(c_parts[0]) + 1:]
    m_q = re.match(r"^(.+?)[-._]([a-z0-9_]+)$", rejoined)
    model_part = m_q.group(1) if (m_q and _QUANT_TOKEN_RE.fullmatch(m_q.group(2))) else rejoined
    m_parts = [p for p in re.split(r"[-._]+", model_part) if p]
    if len(m_parts) < 2 or len(b_parts) < len(m_parts):
        return None
    return family if b_parts[:len(m_parts)] == m_parts else None


def detect_sidecar_drafters(target_gguf_path: Path, search_dirs: list[Path] | None = None) -> list[SidecarMatch]:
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
            family = family or _match_prefix_sidecar(cand_stem, base_stem)
            if family is None:
                continue
            drafter_id: str | None = family if family != _UNRESOLVED else None
            source = "name"
            arch, inferred, compat = _header_drafter_info(cand)
            if "__incompatible__" in compat:
                continue
            if drafter_id is None and inferred is not None:
                drafter_id, source = inferred, "gguf-header"
            elif drafter_id is not None and arch is not None:
                if (compat and drafter_id not in compat) or (not compat and drafter_id != "draft-simple"):
                    continue
            try:
                size_gib = cand.stat().st_size / (1024 ** 3)
            except OSError:
                size_gib = 0.0
            matches[cand_real] = SidecarMatch(cand, drafter_id, drafter_id, drafter_id is not None, round(size_gib, 6), source)
    return sorted(matches.values(), key=lambda m: (str(m.path), m.drafter_id or ""))


def _positive_finite(value: Any, label: str) -> float:
    try:
        return _pb.require_finite_float(value, label, positive=True, error_cls=DrafterCatalogError)
    except OverflowError as exc:
        raise DrafterCatalogError(f"{label} overflows float, got {value!r}") from exc


def estimate_drafter_fit(
    target_size_gib: float,
    target_tps: float,
    vram_budget_gib: float,
    drafter_entry: DrafterEntry,
    task_class: str = "code",
) -> dict[str, Any]:
    tgt = _positive_finite(target_size_gib, "target_size_gib")
    tps = _positive_finite(target_tps, "target_tps")
    budget = _positive_finite(vram_budget_gib, "vram_budget_gib")
    if not isinstance(drafter_entry, DrafterEntry):
        raise DrafterCatalogError(f"drafter_entry must be a DrafterEntry, got {type(drafter_entry).__name__}")
    if task_class not in TASK_CLASSES:
        raise DrafterCatalogError(f"task_class must be one of {TASK_CLASSES}, got {task_class!r}")
    draft = _positive_finite(drafter_entry.est_size_gib, "drafter_entry.est_size_gib")
    cost = _positive_finite(drafter_entry.draft_cost_ratio, "drafter_entry.draft_cost_ratio")
    if not isinstance(drafter_entry.expected_accept_rate, dict) or task_class not in drafter_entry.expected_accept_rate:
        raise DrafterCatalogError(f"drafter_entry.expected_accept_rate missing task_class {task_class!r}")
    alpha = _positive_finite(drafter_entry.expected_accept_rate[task_class], f"drafter_entry.expected_accept_rate[{task_class!r}]")
    if not alpha < 1.0:
        raise DrafterCatalogError(f"drafter_entry.expected_accept_rate[{task_class!r}] must be < 1, got {alpha!r}")
    n = _pb.require_int(drafter_entry.recommended_n_max, "drafter_entry.recommended_n_max", min_value=1, error_cls=DrafterCatalogError)
    try:
        tokens_per_pass = 1.0 + sum(alpha ** k for k in range(1, n + 1)) if n <= 1024 else 1.0 + alpha * (1.0 - alpha ** n) / (1.0 - alpha)
        net_tps = tokens_per_pass * tps / (VERIFY_OVERHEAD + n * cost)
        speedup, total_vram, vram_headroom = net_tps / tps, tgt + draft, budget - (tgt + draft)
    except OverflowError as exc:
        raise DrafterCatalogError(f"fit calculation overflowed: {exc}") from exc
    for nm, val in (("tokens_per_pass", tokens_per_pass), ("net_tps", net_tps), ("speedup", speedup), ("total_vram_gib", total_vram), ("vram_headroom_gib", vram_headroom)):
        if not math.isfinite(val):
            raise DrafterCatalogError(f"computed {nm} is non-finite: {val!r}")
    sp09 = build_sp09_vocab_guidance(drafter_entry.target_vocab_size, spec_type=drafter_entry.drafter_id)
    return {
        "schema": SCHEMA, "drafter_id": drafter_entry.drafter_id, "target_model": drafter_entry.target_model,
        "task_class": task_class, "target_size_gib": tgt, "target_tps": tps, "vram_budget_gib": budget,
        "draft_vram_gib": draft, "total_vram_gib": total_vram, "vram_headroom_gib": vram_headroom,
        "fits": total_vram <= budget, "accept_rate": alpha, "n_max": n, "draft_cost_ratio": cost,
        "tokens_per_pass": tokens_per_pass, "net_tps": net_tps, "speedup": speedup,
        "recommended_flags": list(drafter_entry.recommended_flags),
        "sp09_guidance": sp09,
    }


def _normalize_spec_family(spec_type: str | None, draft_model: str | Path | None = None) -> str | None:
    if spec_type is not None:
        raw = str(spec_type).strip().lower()
        if not raw:
            return None
        mapped = _DRAFTER_ALIASES.get(raw.removeprefix("draft-"), raw)
        if mapped not in DRAFTER_FAMILIES:
            raise DrafterCatalogError(f"unknown spec_type {spec_type!r}; expected one of {DRAFTER_FAMILIES}")
        return mapped
    if draft_model is not None:
        low = Path(str(draft_model)).stem.lower()
        for tok in ("dflash2", "dflash", "dspark", "eagle3", "eagle", "lilicorr", "mtp", "simple"):
            if re.search(rf"(?:^|[-._]){re.escape(tok)}(?:$|[-._])", low):
                return _DRAFTER_ALIASES[tok]
    return None


def _match_target_for_policy(query: str) -> tuple[DrafterEntry | None, str, int]:
    q = str(query or "").strip()
    if not q:
        raise DrafterCatalogError("target_model_or_arch must be a nonempty string")
    low = Path(q).stem.lower() if q.lower().endswith(".gguf") else q.lower()
    if "selfforge" in low and "35b" in low:
        entries = catalog_entries_for("Qwen4-35B-A3B")
    elif "selfforge" in low and "12b" in low:
        entries = catalog_entries_for("SelfForge-12B-Dense")
    elif "minicpm-o" in low or "minicpm_o" in low or "minicpmo" in low:
        entries = catalog_entries_for("MiniCPM-o-5.5")
    else:
        entries = catalog_entries_for(low)
        if not entries:
            for tname in TARGET_MODELS:
                if _slug(tname) in _slug(low):
                    entries = catalog_entries_for(tname)
                    if entries:
                        break
    if entries:
        best = max(entries, key=lambda e: (e.expected_accept_rate["code"], e.drafter_id))
        return best, best.target_arch, best.target_vocab_size
    return None, low, 0


def plan_speculative_draft(
    target_model_or_arch: str,
    *,
    host_bw_gbs: float,
    is_uma: bool = True,
    is_moe: bool | None = None,
    spec_type: str | None = None,
    draft_model: str | Path | None = None,
    task_class: str = "code",
    lora_active: bool = False,
    lora_adapted_drafter: bool = False,
    explicit_request: bool = False,
    vocab_size: int | None = None,
    draft_vocab_limit: int | None = None,
    target_example: str = DEFAULT_TARGET_EXAMPLE,
    experts_offloaded: bool = False,
    n_cpu_moe: int = 0,
) -> dict[str, Any]:
    """Bandwidth-aware speculative auto-gate, LoRA-mismatch guard, DFlash2 tree planner, and SP-09 guidance.

    target_example gates --spec-draft-tree-nodes (#505): the default llama-server never receives it.
    experts_offloaded / n_cpu_moe (arxiv:2612.47734) mark partially offloaded MoE experts: the
    DFlash2 tree shrinks to DFLASH2_TREE_NODES_MOE_OFFLOAD nodes and draft length is capped at
    DFLASH2_DRAFT_MAX_MOE_OFFLOAD tokens (GPU-resident experts keep the full 4-node tree, where
    shortening measurably hurt throughput).
    """
    bw = _pb.require_finite_float(host_bw_gbs, "host_bw_gbs", min_value=0.0, error_cls=DrafterCatalogError)
    _pb.require_bool(is_uma, "is_uma", error_cls=DrafterCatalogError)
    _pb.require_bool(lora_active, "lora_active", error_cls=DrafterCatalogError)
    _pb.require_bool(lora_adapted_drafter, "lora_adapted_drafter", error_cls=DrafterCatalogError)
    _pb.require_bool(explicit_request, "explicit_request", error_cls=DrafterCatalogError)
    _pb.require_bool(experts_offloaded, "experts_offloaded", error_cls=DrafterCatalogError)
    cpu_moe = _pb.require_int(n_cpu_moe, "n_cpu_moe", min_value=0, error_cls=DrafterCatalogError)
    offloaded = experts_offloaded or cpu_moe > 0
    norm_example = _normalize_target_example(target_example)
    if task_class not in TASK_CLASSES:
        raise DrafterCatalogError(f"task_class must be one of {TASK_CLASSES}, got {task_class!r}")

    matched_entry, inferred_arch, inferred_vocab = _match_target_for_policy(target_model_or_arch)
    if matched_entry is not None and spec_type is None:
        matched_all = catalog_entries_for(matched_entry.target_model)
        if matched_all:
            matched_entry = best_entry_for(matched_entry.target_model, task_class)
    moe = is_moe_target(inferred_arch, is_moe=is_moe)
    eff_vocab = _pb.require_int(vocab_size, "vocab_size", min_value=0, error_cls=DrafterCatalogError) if vocab_size is not None else inferred_vocab
    resolved_spec = _normalize_spec_family(spec_type, draft_model)
    if resolved_spec is None:
        resolved_spec = matched_entry.drafter_id if matched_entry is not None else "draft-dflash2"

    sp09 = build_sp09_vocab_guidance(eff_vocab, spec_type=resolved_spec, draft_vocab_limit=draft_vocab_limit)
    advisories: list[str] = []

    if lora_active and not lora_adapted_drafter:
        if resolved_spec in LORA_BASE_DFLASH_FAMILIES:
            advisories.append(
                f"LoRA mismatch guard: --lora is active with an unadapted base-model {resolved_spec} drafter "
                "(proven on SelfForge-35B where draft acceptance fell to 9.9% and halved decode throughput "
                "13.90 -> 7.84 tok/s); auto-enabling is suppressed unless a LoRA-adapted drafter is supplied "
                "or --draft-model is requested explicitly."
            )
            if not explicit_request:
                if sp09["advisory"]:
                    advisories.append(sp09["advisory"])
                return {
                    "schema": SCHEMA,
                    "target": target_model_or_arch,
                    "target_arch": inferred_arch,
                    "is_moe": moe,
                    "host_bw_gbs": bw,
                    "is_uma": is_uma,
                    "spec_type": resolved_spec,
                    "enabled": False,
                    "auto_recommend": False,
                    "suppressed_lora_mismatch": True,
                    "gate": "lora_drafter_mismatch",
                    "n_max": 0,
                    "p_min": None,
                    "tree_nodes": 0,
                    "tree_nodes_planned": 0,
                    "target_example": norm_example,
                    "verify_tokens_bound": 1,
                    "flags": [],
                    "sp09_guidance": sp09,
                    "advisories": advisories,
                }
        else:
            advisories.append(
                f"LoRA advisory: --lora is active with base drafter {resolved_spec}; validate draft acceptance "
                "against the LoRA adapter before enabling in production."
            )
            if not explicit_request:
                if sp09["advisory"]:
                    advisories.append(sp09["advisory"])
                return {
                    "schema": SCHEMA,
                    "target": target_model_or_arch,
                    "target_arch": inferred_arch,
                    "is_moe": moe,
                    "host_bw_gbs": bw,
                    "is_uma": is_uma,
                    "spec_type": resolved_spec,
                    "enabled": False,
                    "auto_recommend": False,
                    "suppressed_lora_mismatch": True,
                    "gate": "lora_drafter_unvalidated",
                    "n_max": 0,
                    "p_min": None,
                    "tree_nodes": 0,
                    "tree_nodes_planned": 0,
                    "target_example": norm_example,
                    "verify_tokens_bound": 1,
                    "flags": [],
                    "sp09_guidance": sp09,
                    "advisories": advisories,
                }

    if (moe or inferred_arch == "inkling2_loop") and is_uma and bw < SPEC_BW_TYPE1_WALL_GBS and not explicit_request:
        advisories.append(
            f"Bandwidth gate: host memory bandwidth {bw:.1f} GB/s < {SPEC_BW_TYPE1_WALL_GBS:.0f} GB/s UMA Type I wall "
            "for MoE / inkling2_loop targets; keeping speculative drafter OFF by default."
        )
        return {
            "schema": SCHEMA,
            "target": target_model_or_arch,
            "target_arch": inferred_arch,
            "is_moe": moe,
            "host_bw_gbs": bw,
            "is_uma": is_uma,
            "spec_type": resolved_spec,
            "enabled": False,
            "auto_recommend": False,
            "suppressed_lora_mismatch": False,
            "gate": "type1_bw_wall_below_100gbs",
            "n_max": 0,
            "p_min": None,
            "tree_nodes": 0,
            "tree_nodes_planned": 0,
            "target_example": norm_example,
            "verify_tokens_bound": 1,
            "flags": [],
            "sp09_guidance": sp09,
            "advisories": advisories,
        }

    if bw < SPEC_BW_AUTO_RECOMMEND_GBS and not explicit_request:
        advisories.append(
            f"Bandwidth gate: host memory bandwidth {bw:.1f} GB/s < {SPEC_BW_AUTO_RECOMMEND_GBS:.0f} GB/s "
            "auto-recommend threshold; speculative drafter remains opt-in."
        )
        return {
            "schema": SCHEMA,
            "target": target_model_or_arch,
            "target_arch": inferred_arch,
            "is_moe": moe,
            "host_bw_gbs": bw,
            "is_uma": is_uma,
            "spec_type": resolved_spec,
            "enabled": False,
            "auto_recommend": False,
            "suppressed_lora_mismatch": False,
            "gate": "below_120gbs_auto_threshold",
            "n_max": 0,
            "p_min": None,
            "tree_nodes": 0,
            "tree_nodes_planned": 0,
            "target_example": norm_example,
            "verify_tokens_bound": 1,
            "flags": [],
            "sp09_guidance": sp09,
            "advisories": advisories,
        }

    n_max = 3 if moe else (matched_entry.recommended_n_max if (matched_entry is not None and matched_entry.drafter_id == resolved_spec) else 6)
    if moe and offloaded:
        n_max = cap_draft_max_for_moe_offload(1, n_max)
    p_min: float | None = 0.55 if moe else (0.35 if resolved_spec in ("draft-dflash2", "draft-dspark", "draft-lilicorr") else None)
    planned_tree_nodes = _plan_dflash2_tree_nodes(
        inferred_arch, host_bw_gbs=bw, is_moe=moe, spec_type=resolved_spec, explicit_request=explicit_request,
        experts_offloaded=experts_offloaded, n_cpu_moe=n_cpu_moe,
    )
    tree_supported = tree_nodes_supported(target_example)
    tree_nodes = planned_tree_nodes if tree_supported else 0
    if planned_tree_nodes > 0 and not tree_supported:
        advisories.append(
            f"tree_nodes_server_unsupported: {TREE_NODES_FLAG} {planned_tree_nodes} (#490) is consumed only by "
            f"llama-speculative-simple; {norm_example} accepts it but warns and falls back to linear draft "
            f"verification; suppressed. Use llama-speculative-simple for DFlash2 tree drafting."
        )
    if moe and offloaded and planned_tree_nodes > 0:
        src = "experts_offloaded" if experts_offloaded else f"n_cpu_moe={cpu_moe}"
        advisories.append(
            f"moe_offload_draft_cap: MoE experts are offloaded ({src}); per arxiv:2612.47734 the DFlash2 tree is "
            f"capped to {DFLASH2_TREE_NODES_MOE_OFFLOAD} nodes (GPU-resident: {DFLASH2_TREE_NODES_MOE}) and draft "
            f"length bounded by {DFLASH2_DRAFT_MAX_MOE_OFFLOAD} tokens, because each verified draft token pays an expert "
            "reload from host RAM; full-length drafting only pays off once every expert is GPU-resident."
        )
    verify_bound = (1 + tree_nodes) if tree_nodes > 0 else (1 + n_max)

    sidecar_arg = (
        str(draft_model)
        if draft_model is not None
        else (matched_entry.sidecar_filename if (matched_entry is not None and matched_entry.drafter_id == resolved_spec) else None)
    )
    flags: list[str] = []
    if sidecar_arg is not None:
        flags.extend(["--draft-model", sidecar_arg])
    flags.extend(["--spec-type", resolved_spec, "--spec-draft-n-max", str(n_max)])
    if p_min is not None:
        flags.extend(["--spec-draft-p-min", f"{p_min:g}"])
    if tree_nodes > 0:
        flags.extend([TREE_NODES_FLAG, str(tree_nodes)])
    if sp09["recommended_draft_vocab_limit"] is not None and resolved_spec in VOCAB_CAP_FAMILIES:
        flags.extend(["--draft-vocab-limit", str(sp09["recommended_draft_vocab_limit"])])
    if sp09["advisory"]:
        advisories.append(sp09["advisory"])

    return {
        "schema": SCHEMA,
        "target": target_model_or_arch,
        "target_arch": inferred_arch,
        "is_moe": moe,
        "host_bw_gbs": bw,
        "is_uma": is_uma,
        "spec_type": resolved_spec,
        "enabled": True,
        "auto_recommend": bw >= SPEC_BW_AUTO_RECOMMEND_GBS and not explicit_request,
        "suppressed_lora_mismatch": False,
        "gate": "explicit_override" if explicit_request else "auto_recommended_ge_120gbs",
        "n_max": n_max,
        "p_min": p_min,
        "tree_nodes": tree_nodes,
        "tree_nodes_planned": planned_tree_nodes,
        "target_example": norm_example,
        "verify_tokens_bound": verify_bound,
        "flags": flags,
        "sp09_guidance": sp09,
        "advisories": advisories,
    }


def _sanitize_base_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "drafter"


def _canonical_source_stem(source: str) -> str:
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
    if not isinstance(source, (str, Path)):
        raise DrafterCatalogError(f"source must be a str or pathlib.Path, got {type(source).__name__}")
    s = str(source)
    if not s.strip():
        raise DrafterCatalogError("source must be a nonempty path or HF repo id")
    _reject_control_chars(s, "source")
    if "\x00" in s or "\\" in s:
        raise DrafterCatalogError(f"source must be a POSIX path or HF repo id, got {s!r}")
    components = s.split("/")
    for i, comp in enumerate(components):
        if comp in ("..", ".") or (comp == "" and i != 0) or comp.startswith("-"):
            raise DrafterCatalogError(f"invalid source path component {comp!r}: {s!r}")
    if s.lower().endswith(".gguf"):
        return s, "gguf"
    if len(components) >= 2 and components[0]:
        return s, ("hf_dir" if Path(s).is_dir() else "hf_repo")
    raise DrafterCatalogError(f"ambiguous source {s!r}: expected an HF repo id (org/model), a local HF directory, or a .gguf path")


def build_conversion_plan(source_repo_or_path: str | Path, spec_type: str, out_quant: str = DEFAULT_OUT_QUANT) -> dict[str, Any]:
    if not isinstance(spec_type, str) or spec_type not in DRAFTER_FAMILIES:
        raise DrafterCatalogError(f"spec_type must be one of {DRAFTER_FAMILIES}, got {spec_type!r}")
    if not isinstance(out_quant, str) or out_quant not in KNOWN_QUANTS:
        raise DrafterCatalogError(f"out_quant must be one of {sorted(KNOWN_QUANTS)}, got {out_quant!r}")
    source, kind = _validate_source(source_repo_or_path)
    short = spec_type.removeprefix("draft-")
    staged_f16: str | None = None
    if kind == "gguf":
        out_path = Path(source).parent / f"{_canonical_source_stem(source)}.{short}.{out_quant}.gguf"
        if _same_path(out_path, Path(source)):
            raise DrafterCatalogError(f"refusing conversion plan that overwrites source file in place: {source!r}")
        steps = [[QUANTIZE_BIN, source, str(out_path), out_quant]]
    else:
        base = _sanitize_base_name(source.rstrip("/").split("/")[-1])
        out_dir = Path(".") if kind == "hf_repo" else Path(source).parent
        staged_f16 = str(out_dir / f"{base}.{short}.f16.gguf")
        out_path = out_dir / f"{base}.{short}.{out_quant}.gguf"
        if _same_path(Path(staged_f16), out_path):
            raise DrafterCatalogError(f"refusing conversion plan where out_quant={out_quant!r} overwrites staged f16 path: {staged_f16!r}")
        steps = [["python3", CONVERT_SCRIPT, source, "--outfile", staged_f16], [QUANTIZE_BIN, staged_f16, str(out_path), out_quant]]
    return {
        "schema": SCHEMA, "spec_type": spec_type, "source": source, "source_kind": kind,
        "out_quant": out_quant, "staged_f16_path": staged_f16, "out_path": steps[-1][2],
        "steps": steps, "argv_style": "plain argv lists for subprocess shell=False",
    }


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
    target_size = args.target_size if args.target_size is not None else TARGET_MODELS[entry.target_model].ref_size_gib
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
        print(json.dumps({"schema": SCHEMA, "families": list(DRAFTER_FAMILIES), "entries": [e.to_dict() for e in entries]}, indent=2, sort_keys=True, allow_nan=False))
        return 0
    for e in entries:
        rates = ", ".join(f"{t}={e.expected_accept_rate[t]:.2f}" for t in TASK_CLASSES)
        print(
            f"{e.drafter_id}  target={e.target_model}  arch={e.target_arch}  vocab={e.vocab_size}  "
            f"quant={e.recommended_quant}  size={e.est_size_gib:.2f} GiB  n_max={e.recommended_n_max}  "
            f"vocab_cap={'yes' if e.supports_vocab_cap else 'no'}"
        )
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
            "schema": SCHEMA, "target": args.target,
            "resolved_path": str(path) if path is not None else None,
            "entries": [e.to_dict() for e in entries], "sidecars": [s.to_dict() for s in sidecars], "fits": fits,
        }, indent=2, sort_keys=True, allow_nan=False))
        return 0
    for e in entries:
        fit = fits[f"{e.drafter_id}|{e.target_model}"]
        print(f"{e.drafter_id} x {e.target_model}: {'FITS' if fit['fits'] else 'OVER BUDGET'} ({fit['total_vram_gib']:.2f}/{fit['vram_budget_gib']:.2f} GiB, ~{fit['net_tps']:.2f} t/s, {fit['speedup']:.2f}x at alpha={fit['accept_rate']:.2f})")
    for s in sidecars:
        print(f"sidecar: {s.path.name} -> {s.drafter_id if s.resolved else 'unresolved drafter family'} ({s.size_gib:.2f} GiB, via {s.source})")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    entries, _path = _resolve_cli_target(args.target)
    if not entries:
        print(f"ERROR: no catalog entry matches target {args.target!r}", file=sys.stderr)
        return 1
    if args.spec_type is not None:
        compatible = [e for e in entries if e.drafter_id == args.spec_type]
        if not compatible:
            print(f"ERROR: {args.spec_type!r} is not verified for {args.target!r}; verified families: {sorted({e.drafter_id for e in entries})}", file=sys.stderr)
            return 1
        entry = compatible[0]
    else:
        targets = sorted({e.target_model for e in entries})
        if len(targets) > 1:
            print(f"ERROR: {args.target!r} matches multiple targets {targets}; narrow the name or pass --spec-type", file=sys.stderr)
            return 1
        entry = best_entry_for(targets[0], args.task)
    fit = _fit_for_entry(args, entry)
    qs = f".{entry.recommended_quant}.gguf"
    default_source = entry.sidecar_filename[:-len(qs)] + ".f16.gguf" if entry.sidecar_filename.endswith(qs) else entry.sidecar_filename
    plan = build_conversion_plan(args.source if args.source is not None else default_source, entry.drafter_id, args.out_quant)
    if args.json:
        print(json.dumps({"schema": SCHEMA, "target": args.target, "entry": entry.to_dict(), "fit": fit, "conversion": plan}, indent=2, sort_keys=True, allow_nan=False))
        return 0
    print(f"plan: {entry.drafter_id} x {entry.target_model} [{args.task}]")
    print(f"  fit:    {'FITS' if fit['fits'] else 'OVER BUDGET'} {fit['total_vram_gib']:.2f}/{fit['vram_budget_gib']:.2f} GiB (target {fit['target_size_gib']:.2f} + draft {fit['draft_vram_gib']:.2f})")
    print(f"  speed:  {fit['tokens_per_pass']:.3f} tokens/pass at alpha={fit['accept_rate']:.2f}, n_max={fit['n_max']} -> ~{fit['net_tps']:.2f} t/s ({fit['speedup']:.2f}x vs {fit['target_tps']:.2f} t/s)")
    print(f"  flags:  {shlex.join(fit['recommended_flags'])}")
    print(f"  build:  {plan['source_kind']} source -> {plan['out_path']} [{plan['out_quant']}]")
    for step in plan["steps"]:
        print(f"    $ {shlex.join(step)}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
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
    for name, fn, help_txt in (
        ("match", _cmd_match, "match a target against the catalog and local sidecars"),
        ("plan", _cmd_plan, "plan drafter fit + conversion for one target"),
    ):
        sp = sub.add_parser(name, help=help_txt)
        sp.add_argument("target", help="target model name, or path to a target GGUF")
        sp.add_argument("--task", choices=TASK_CLASSES, default="code")
        sp.add_argument("--vram", type=float, default=DEFAULT_VRAM_BUDGET_GIB)
        sp.add_argument("--target-tps", type=float, default=DEFAULT_TARGET_TPS)
        sp.add_argument("--target-size", type=float, default=None)
        if name == "match":
            sp.add_argument("--search-dir", action="append", default=None, help="extra sidecar search dir")
        else:
            sp.add_argument("--spec-type", choices=DRAFTER_FAMILIES, default=None)
            sp.add_argument("--out-quant", default=DEFAULT_OUT_QUANT)
            sp.add_argument("--source", default=None, help="HF repo id, HF dir, or .gguf drafter source")
        sp.set_defaults(func=fn)
    return parser


def main(argv: list[str] | None = None) -> int:
    return _pb.run_planner_cli(
        _build_parser,
        lambda args: int(args.func(args)),
        error_cls=(DrafterCatalogError, ValueError, OverflowError),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
