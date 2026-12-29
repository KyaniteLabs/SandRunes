#!/usr/bin/env python3
"""Row 11 empirical quant-selection and per-silicon Pareto runner (pure stdlib).

Evaluates the 14 canonical SandRunes quant IDs bound to one base checkpoint
provenance bundle (base weights, tokenizer, WikiText-2, and prompt-set SHA-256),
scores WikiText-2 KLD tiers and exact n=200 top-p agreement (Wilson 95% CI),
runs N=12 cold paired ABBA comparisons via stat_bench.py with joint
Holm-Bonferroni correction per f"{silicon_id}::{model_id}", excludes allowlisted
UNSUPPORTED_CONFIG rows from Holm m and Pareto dominance, and emits
schema-compatible patch dicts for planner_catalogs.json, model_recommender.py,
model_catalog.json (schema_version=1), and QUALITY_GATE_REGISTRY.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import datetime as _dt
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import fitq_bridge as _fb  # noqa: E402
import model_recommender as _mr  # noqa: E402
import planner_base as _pb  # noqa: E402
import quant_planner as _qp  # noqa: E402
import roofline_ceiling as _rc  # noqa: E402
import stat_bench as _sb  # noqa: E402

SCHEMA_VERSION = "sandrune.quant_pareto_receipt.v1"
BASELINE_QUANT_ID = "Q8_0"

ROW11_CANONICAL_QUANTS: tuple[str, ...] = (
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "UD-Q4_K_XL",
    "IQ4_NL",
    "IQ4_XS",
    "IQ3_XXS",
    "IQ2_XXS",
    "FITQ2-fq4",
    "FITQ2-fq2",
    "NVFP4",
    "MXFP4",
    "Q1_0",
)

# 7 pure distinct-kernel basis quants for unconfounded single-factor kernel sweeps.
CORE_KERNEL_BASIS_QUANTS: tuple[str, ...] = (
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "IQ4_XS",
    "Q3_K_M",
    "IQ3_XXS",
)

# Scoped specials evaluated only when matched to model training precision or RAM ceiling.
SCOPED_SPECIAL_QUANTS: dict[str, str] = {
    "UD-Q4_K_XL": "dynamic mixed-precision when QAT-matched",
    "UD-Q3_K_XL": "Unsloth-only 27B/30B repos (mixed-precision)",
    "UD-IQ2_XXS": ">=27B models under <=12-16 GiB RAM ceiling only",
    "UD-IQ2_XS": ">=27B models under <=12-16 GiB RAM ceiling only",
    "UD-IQ1_S": ">=27B MoE models under <=12-16 GiB RAM ceiling only",
    "Q1_0": "1-bit QAT models (e.g. Bonsai-27B) only",
    "NVFP4": "native FP4 checkpoints only",
    "MXFP4": "native FP4 checkpoints only",
    "KV_Q8_0": "KV-cache quant (-ctk/-ctv q8_0)",
    "KV_Q4_0": "KV-cache quant (-ctk/-ctv q4_0)",
    "KV_IQ4_NL": "KV-cache quant (-ctk/-ctv iq4_nl)",
}

# Whole-model defaults pruned from sweeps/general recommendations (internal per-tensor QT-01 dtypes stay intact).
PRUNED_WHOLE_MODEL_QUANTS: frozenset[str] = frozenset({
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q3_K_S",
    "Q3_K_L",
    "Q4_K_S",
    "Q5_K_S",
    "Q5_K_L",
    "Q6_K_L",
    "Q8_K_L",
    "IQ2_S",
    "IQ2_M",
    "IQ3_S",
    "IQ3_M",
    "BF16_AGX_VK",
    "FITQ2-fq2",
})

SUPPORTED_BACKENDS: tuple[str, ...] = ("cpu", "vulkan", "metal", "cuda")
PRIMARY_METRICS: tuple[tuple[str, bool], ...] = (
    ("pp512_tps", True),
    ("tg64_tps", True),
    ("peak_vram_mib", False),
)

KLD_TIER_A_MAX = 0.05
KLD_TIER_B_MAX = 0.15
TOPP_REQUIRED_ITEMS = 200
WILSON_Z_95 = 1.959963984540054

ABBA_N_BLOCKS = 12
ABBA_WARMUP = 2
ABBA_RAW_PER_ARM = ABBA_N_BLOCKS * 2
ABBA_TOTAL_MEASURED_PASSES = ABBA_RAW_PER_ARM * 2
DEFAULT_ALPHA = 0.05

STATUS_MEASURED = "MEASURED"
STATUS_UNSUPPORTED = "UNSUPPORTED_CONFIG"
VALID_STATUSES: frozenset[str] = frozenset({STATUS_MEASURED, STATUS_UNSUPPORTED})

UNSUPPORTED_REASONS: frozenset[str] = frozenset({
    "FITQ2_BACKEND_UNSUPPORTED",
    "QUANT_TYPE_UNSUPPORTED_ON_BACKEND",
    "INSUFFICIENT_DEVICE_MEMORY",
    "KERNEL_MISSING",
})

PROVENANCE_KEYS: tuple[str, ...] = (
    "base_weights_sha256",
    "tokenizer_sha256",
    "wikitext2_sha256",
    "prompt_set_sha256",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ParetoRunnerError(ValueError):
    """Fail-closed error carrying a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class QuantSpec:
    quant_id: str
    planner_key: str
    ggml_type_id: int | None
    bpw: float
    container: str
    supported_backends: tuple[str, ...]
    fitq_code: str | None = None
    composite: bool = False


def _ggml_bpw(type_id: int) -> float:
    blk_el, blk_bytes = _pb.GGML_TYPE_SPEC[type_id]
    return (float(blk_bytes) * 8.0) / float(blk_el)


def _fitq_bpw(code_name: str) -> float:
    spec = _fb.CODE_TYPES_V2[code_name]
    return float(spec.bits)


QUANT_SPECS: dict[str, QuantSpec] = {
    "Q8_0": QuantSpec("Q8_0", "q8_0", 8, _ggml_bpw(8), "gguf", SUPPORTED_BACKENDS),
    "Q6_K": QuantSpec("Q6_K", "q6_k", 14, _ggml_bpw(14), "gguf", SUPPORTED_BACKENDS),
    "Q5_K_M": QuantSpec("Q5_K_M", "q5_k", 13, _ggml_bpw(13), "gguf", SUPPORTED_BACKENDS, composite=True),
    "Q4_K_M": QuantSpec("Q4_K_M", "q4_k", 12, _ggml_bpw(12), "gguf", SUPPORTED_BACKENDS, composite=True),
    "UD-Q4_K_XL": QuantSpec("UD-Q4_K_XL", "ud_q4_k_xl", 12, _ggml_bpw(12), "gguf", SUPPORTED_BACKENDS, composite=True),
    "IQ4_NL": QuantSpec("IQ4_NL", "iq4_nl", 20, _ggml_bpw(20), "gguf", SUPPORTED_BACKENDS),
    "IQ4_XS": QuantSpec("IQ4_XS", "iq4_xs", 23, _ggml_bpw(23), "gguf", SUPPORTED_BACKENDS),
    "IQ3_XXS": QuantSpec("IQ3_XXS", "iq3_xxs", 18, _ggml_bpw(18), "gguf", SUPPORTED_BACKENDS),
    "IQ2_XXS": QuantSpec("IQ2_XXS", "iq2_xxs", 16, _ggml_bpw(16), "gguf", SUPPORTED_BACKENDS),
    "FITQ2-fq4": QuantSpec("FITQ2-fq4", "fitq2_fq4", None, _fitq_bpw("fq4"), "fitq2", ("cpu",), fitq_code="fq4"),
    "FITQ2-fq2": QuantSpec("FITQ2-fq2", "fitq2_fq2", None, _fitq_bpw("fq2"), "fitq2", ("cpu",), fitq_code="fq2"),
    "NVFP4": QuantSpec("NVFP4", "nvfp4", 40, _ggml_bpw(40), "gguf", SUPPORTED_BACKENDS),
    "MXFP4": QuantSpec("MXFP4", "mxfp4", 39, _ggml_bpw(39), "gguf", SUPPORTED_BACKENDS),
    "Q1_0": QuantSpec("Q1_0", "q1_0", 41, _ggml_bpw(41), "gguf", SUPPORTED_BACKENDS),
}

ALL_QUANT_SPECS: dict[str, QuantSpec] = {
    **QUANT_SPECS,
    "Q3_K_M": QuantSpec("Q3_K_M", "q3_k", 11, _ggml_bpw(11), "gguf", SUPPORTED_BACKENDS, composite=True),
}

# Ordered most-specific first so MXFP4/NVFP4/UD-Q4_K_XL/FITQ2 never fold into Q4_K_M.
EMITTER_QUANT_TAG_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:^|[^A-Z0-9])(FITQ2[-_]?FQ4)(?:$|[^A-Z0-9])", "FITQ2-fq4"),
    (r"(?:^|[^A-Z0-9])(FITQ2[-_]?FQ2)(?:$|[^A-Z0-9])", "FITQ2-fq2"),
    (r"(?:^|[^A-Z0-9])(UD[-_]?Q4_?K_?XL)(?:$|[^A-Z0-9])", "UD-Q4_K_XL"),
    (r"(?:^|[^A-Z0-9])(NVFP4)(?:$|[^A-Z0-9])", "NVFP4"),
    (r"(?:^|[^A-Z0-9])(MXFP4)(?:$|[^A-Z0-9])", "MXFP4"),
    (r"(?:^|[^A-Z0-9])(Q1_?0|IQ1_?[SM])(?:$|[^A-Z0-9])", "Q1_0"),
    (r"(?:^|[^A-Z0-9])(IQ2_?(?:XXS|XS|S|M)|Q2_?[K0])(?:$|[^A-Z0-9])", "IQ2_XXS"),
    (r"(?:^|[^A-Z0-9])(IQ3_?(?:XXS|XS|S|M)|Q3_?K(?:_?[SML])?)(?:$|[^A-Z0-9])", "IQ3_XXS"),
    (r"(?:^|[^A-Z0-9])(IQ4_?NL)(?:$|[^A-Z0-9])", "IQ4_NL"),
    (r"(?:^|[^A-Z0-9])(IQ4_?XS)(?:$|[^A-Z0-9])", "IQ4_XS"),
    (r"(?:^|[^A-Z0-9])(Q4_?K(?:_?[SML])?|Q4_?[01])(?:$|[^A-Z0-9])", "Q4_K_M"),
    (r"(?:^|[^A-Z0-9])(Q5_?K(?:_?[SML])?|Q5_?[01])(?:$|[^A-Z0-9])", "Q5_K_M"),
    (r"(?:^|[^A-Z0-9])(Q6_?K)(?:$|[^A-Z0-9])", "Q6_K"),
    (r"(?:^|[^A-Z0-9])(Q8_?0)(?:$|[^A-Z0-9])", "Q8_0"),
)

_MODEL_CATALOG_DEFAULTS: dict[str, Any] = {
    "family": "Custom",
    "release_year": 2026,
    "arch": "dense",
    "total_params_b": 1.0,
    "active_params_b": 1.0,
    "n_layers": 1,
    "full_attn_frac": 1.0,
    "n_kv_heads": 1,
    "head_dim": 128,
    "tasks": ["general"],
    "base_quality": 80.0,
    "hf_hint": "local/unregistered",
    "summary": "Empirical Row 11 quant sweep entry",
    "release_date": "2026-12-28",
}


def _require_sha256(value: Any, label: str) -> str:
    text = _pb.require_str(value, label, error_cls=ValueError)
    if not _HEX64_RE.fullmatch(text):
        raise ParetoRunnerError("INVALID_PROVENANCE", f"{label} must be 64 lowercase hex chars")
    return text


def _require_safe_id(value: Any, label: str) -> str:
    try:
        text = _pb.require_str(value, label, max_len=128, error_cls=ValueError)
    except ValueError as exc:
        raise ParetoRunnerError("INVALID_ID", str(exc)) from exc
    if not _SAFE_ID_RE.fullmatch(text):
        raise ParetoRunnerError("INVALID_ID", f"{label} contains forbidden characters: {text!r}")
    return text


def _require_fin_float(
    value: Any,
    label: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    positive: bool = False,
    code: str = "INVALID_NUMBER",
) -> float:
    try:
        return _pb.require_finite_float(
            value,
            label,
            min_value=min_value,
            max_value=max_value,
            positive=positive,
            error_cls=ValueError,
        )
    except ValueError as exc:
        raise ParetoRunnerError(code, str(exc)) from exc


def _require_int_val(
    value: Any,
    label: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    code: str = "INVALID_INT",
) -> int:
    try:
        return _pb.require_int(
            value,
            label,
            min_value=min_value,
            max_value=max_value,
            error_cls=ValueError,
        )
    except ValueError as exc:
        raise ParetoRunnerError(code, str(exc)) from exc


def validate_provenance(raw: Any, label: str = "provenance") -> dict[str, str]:
    """Validate a complete SHA-256 provenance bundle."""
    if not isinstance(raw, Mapping):
        raise ParetoRunnerError("INVALID_PROVENANCE", f"{label} must be an object")
    missing = [k for k in PROVENANCE_KEYS if k not in raw]
    if missing:
        raise ParetoRunnerError(
            "INVALID_PROVENANCE",
            f"{label} missing required SHA-256 field(s): {', '.join(missing)}",
        )
    out: dict[str, str] = {}
    for key in PROVENANCE_KEYS:
        try:
            out[key] = _require_sha256(raw[key], f"{label}.{key}")
        except ValueError as exc:
            raise ParetoRunnerError("INVALID_PROVENANCE", str(exc)) from exc
    return out


def verify_provenance_match(expected: Mapping[str, str], actual: Any, label: str) -> dict[str, str]:
    """Fail closed if any provenance SHA-256 field differs from expected."""
    exp_clean = validate_provenance(expected, "expected_provenance")
    act_clean = validate_provenance(actual, label)
    mismatches = [k for k in PROVENANCE_KEYS if exp_clean[k] != act_clean[k]]
    if mismatches:
        raise ParetoRunnerError(
            "PROVENANCE_MISMATCH",
            f"{label} SHA-256 mismatch on field(s): {', '.join(mismatches)}",
        )
    return act_clean


def default_unsupported_reason(quant_id: str, backend: str) -> str | None:
    """Return canonical allowlisted UNSUPPORTED_CONFIG reason when unsupported."""
    spec = ALL_QUANT_SPECS.get(quant_id)
    if spec is None:
        return None
    if backend not in spec.supported_backends:
        if spec.container == "fitq2":
            return "FITQ2_BACKEND_UNSUPPORTED"
        return "QUANT_TYPE_UNSUPPORTED_ON_BACKEND"
    return None


def classify_kld_tier(
    kld: Any,
    *,
    track: str = "default",
    registry: Mapping[str, _rc.QualityThresholds] | None = None,
) -> dict[str, Any]:
    """Classify WikiText-2 KLD into TIER_A / TIER_B / REJECT without loosening track Tier A."""
    reg = registry if registry is not None else _rc.QUALITY_GATE_REGISTRY
    if track not in reg:
        raise ParetoRunnerError(
            "UNKNOWN_QUALITY_TRACK",
            f"unknown quality track {track!r} (registered: {', '.join(sorted(reg))})",
        )
    val = _require_fin_float(kld, "wikitext2_kld", min_value=0.0, code="INVALID_KLD")
    track_kld_max = _require_fin_float(
        reg[track].kld_max,
        f"registry[{track}].kld_max",
        min_value=0.0,
        code="INVALID_KLD",
    )
    tier_a_max = min(KLD_TIER_A_MAX, track_kld_max)
    if val <= tier_a_max:
        tier = "TIER_A"
    elif val <= KLD_TIER_B_MAX:
        tier = "TIER_B"
    else:
        tier = "REJECT"
    return {
        "kld": val,
        "tier": tier,
        "track": track,
        "tier_a_max": tier_a_max,
        "tier_b_max": KLD_TIER_B_MAX,
        "track_kld_max": track_kld_max,
        "passes_tier_a": tier == "TIER_A",
        "passes_tier_b": tier in ("TIER_A", "TIER_B"),
    }


def wilson_ci_95(k: int, n: int, *, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval clamped to [0.0, 1.0]."""
    k_i = _require_int_val(k, "k", min_value=0)
    n_i = _require_int_val(n, "n", min_value=1)
    if k_i > n_i:
        raise ParetoRunnerError("INVALID_TOPP_AGREEMENT", f"k ({k_i}) must be <= n ({n_i})")
    z_f = _require_fin_float(z, "z", positive=True)
    p_hat = float(k_i) / float(n_i)
    z2 = z_f * z_f
    denom = 1.0 + (z2 / float(n_i))
    center = (p_hat + z2 / (2.0 * float(n_i))) / denom
    rad = (z_f * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * float(n_i))) / float(n_i))) / denom
    lo = 0.0 if k_i == 0 else max(0.0, center - rad)
    hi = 1.0 if k_i == n_i else min(1.0, center + rad)
    return lo, hi


def evaluate_topp_agreement(n_agree: Any, n_items: Any = TOPP_REQUIRED_ITEMS) -> dict[str, Any]:
    """Validate exact n_items == 200 top-p agreement and compute Wilson 95% CI."""
    items = _require_int_val(n_items, "topp.n_items", min_value=1, code="INVALID_TOPP_ITEM_COUNT")
    if items != TOPP_REQUIRED_ITEMS:
        raise ParetoRunnerError(
            "INVALID_TOPP_ITEM_COUNT",
            f"Row 11 requires exact n_items == {TOPP_REQUIRED_ITEMS} (got {items})",
        )
    agree = _require_int_val(
        n_agree,
        "topp.n_agree",
        min_value=0,
        max_value=items,
        code="INVALID_TOPP_AGREEMENT",
    )
    lo, hi = wilson_ci_95(agree, items)
    return {
        "n_agree": agree,
        "n_items": items,
        "agreement": float(agree) / float(items),
        "ci95_low": lo,
        "ci95_high": hi,
        "z": WILSON_Z_95,
    }


def _validate_abba_samples(raw_samples: Any, label: str) -> tuple[list[float], list[float]]:
    if not isinstance(raw_samples, Mapping):
        raise ParetoRunnerError("INVALID_ABBA", f"{label} must be an object with raw_a and raw_b")
    raw_a = raw_samples.get("raw_a")
    raw_b = raw_samples.get("raw_b")
    if not isinstance(raw_a, list) or not isinstance(raw_b, list):
        raise ParetoRunnerError("INVALID_ABBA", f"{label} must provide raw_a and raw_b lists")
    if len(raw_a) != ABBA_RAW_PER_ARM or len(raw_b) != ABBA_RAW_PER_ARM:
        raise ParetoRunnerError(
            "INVALID_ABBA",
            f"{label} requires exactly {ABBA_RAW_PER_ARM} samples per arm "
            f"(N={ABBA_N_BLOCKS} ABBA blocks, {ABBA_TOTAL_MEASURED_PASSES} measured passes; "
            f"got len(raw_a)={len(raw_a)}, len(raw_b)={len(raw_b)})",
        )
    clean_a = [_require_fin_float(v, f"{label}.raw_a[{i}]", positive=True, code="INVALID_ABBA") for i, v in enumerate(raw_a)]
    clean_b = [_require_fin_float(v, f"{label}.raw_b[{i}]", positive=True, code="INVALID_ABBA") for i, v in enumerate(raw_b)]
    return clean_a, clean_b


def _validate_run_matrix(
    run_spec: Mapping[str, Any],
    *,
    require_known_silicon: bool = True,
    core_basis: bool = False,
) -> tuple[str, str, str, str, str, dict[str, str], list[Mapping[str, Any]]]:
    if not isinstance(run_spec, Mapping):
        raise ParetoRunnerError("INVALID_RUN_SPEC", "run spec must be a JSON object")
    silicon_id = _require_safe_id(run_spec.get("silicon_id"), "silicon_id")
    if require_known_silicon and silicon_id not in _mr.ACCELERATOR_CLASSES:
        raise ParetoRunnerError(
            "UNKNOWN_SILICON",
            f"silicon_id {silicon_id!r} not in ACCELERATOR_CLASSES: {', '.join(_mr.ACCELERATOR_CLASSES)}",
        )
    model_id = _require_safe_id(run_spec.get("model_id"), "model_id")
    backend = _pb.require_str(run_spec.get("backend"), "backend", error_cls=ValueError).lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ParetoRunnerError(
            "UNSUPPORTED_BACKEND",
            f"backend {backend!r} must be one of {', '.join(SUPPORTED_BACKENDS)}",
        )
    quality_track = _pb.require_str(
        run_spec.get("quality_track", "default"),
        "quality_track",
        error_cls=ValueError,
    )
    if quality_track not in _rc.QUALITY_GATE_REGISTRY:
        raise ParetoRunnerError(
            "UNKNOWN_QUALITY_TRACK",
            f"unknown quality_track {quality_track!r}",
        )
    baseline_quant = _pb.require_str(
        run_spec.get("baseline_quant", BASELINE_QUANT_ID),
        "baseline_quant",
        error_cls=ValueError,
    )
    expected_quants = CORE_KERNEL_BASIS_QUANTS if core_basis else ROW11_CANONICAL_QUANTS
    spec_map = ALL_QUANT_SPECS if core_basis else QUANT_SPECS
    if baseline_quant not in spec_map:
        raise ParetoRunnerError("INVALID_BASELINE", f"unknown baseline_quant {baseline_quant!r}")
    expected_prov = validate_provenance(run_spec.get("provenance"), f"{silicon_id}::{model_id}.provenance")
    rows = run_spec.get("rows")
    if not isinstance(rows, list):
        raise ParetoRunnerError("INVALID_MATRIX", "run spec 'rows' must be a list")

    seen: set[str] = set()
    clean_rows: list[Mapping[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ParetoRunnerError("INVALID_MATRIX", f"rows[{idx}] must be an object")
        qid = row.get("quant_id")
        if not isinstance(qid, str) or qid not in spec_map:
            raise ParetoRunnerError("UNKNOWN_QUANT", f"rows[{idx}].quant_id invalid: {qid!r}")
        if qid in seen:
            raise ParetoRunnerError("DUPLICATE_QUANT", f"duplicate quant_id {qid!r} in {silicon_id}::{model_id}")
        seen.add(qid)
        verify_provenance_match(expected_prov, row.get("provenance"), f"{silicon_id}::{model_id}[{qid}].provenance")
        clean_rows.append(row)

    expected_set = set(expected_quants)
    missing = [q for q in expected_quants if q not in seen]
    extra = sorted(seen - expected_set)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if extra:
            parts.append(f"extra={extra}")
        label = "core 7-quant basis" if core_basis else "Row 11 matrix"
        err_code = "INCOMPLETE_CORE_BASIS_MATRIX" if core_basis else "INCOMPLETE_ROW11_MATRIX"
        raise ParetoRunnerError(
            err_code,
            f"{silicon_id}::{model_id} {label} must contain all {len(expected_quants)} quants ({'; '.join(parts)})",
        )
    return silicon_id, model_id, backend, quality_track, baseline_quant, expected_prov, clean_rows


def _dominates(cand_a: Mapping[str, Any], cand_b: Mapping[str, Any]) -> bool:
    """True iff cand_a strictly Pareto-dominates cand_b on (min kld, max pp512, max tg64, min peak_vram)."""
    a_kld, b_kld = float(cand_a["kld"]), float(cand_b["kld"])
    a_pp, b_pp = float(cand_a["pp512_tps"]), float(cand_b["pp512_tps"])
    a_tg, b_tg = float(cand_a["tg64_tps"]), float(cand_b["tg64_tps"])
    a_mem, b_mem = float(cand_a["peak_vram_mib"]), float(cand_b["peak_vram_mib"])
    no_worse = (a_kld <= b_kld) and (a_pp >= b_pp) and (a_tg >= b_tg) and (a_mem <= b_mem)
    strictly_better = (a_kld < b_kld) or (a_pp > b_pp) or (a_tg > b_tg) or (a_mem < b_mem)
    return no_worse and strictly_better


def compute_pareto_frontier(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministic Pareto dominance over (min kld, max pp512_tps, max tg64_tps, min peak_vram_mib)."""
    eligible: list[dict[str, Any]] = []
    excluded_unsupported: list[str] = []
    excluded_kld_reject: list[str] = []
    seen_ids: set[str] = set()

    for raw in candidates:
        qid = _pb.require_str(raw.get("quant_id"), "candidate.quant_id", error_cls=ValueError)
        if qid in seen_ids:
            raise ParetoRunnerError("DUPLICATE_QUANT", f"duplicate candidate quant_id {qid!r}")
        seen_ids.add(qid)
        status = str(raw.get("status", STATUS_MEASURED))
        if status == STATUS_UNSUPPORTED:
            excluded_unsupported.append(qid)
            continue
        if status != STATUS_MEASURED:
            raise ParetoRunnerError("INVALID_STATUS", f"invalid status {status!r} for {qid}")
        tier = str(raw.get("kld_tier", "TIER_A"))
        if tier == "REJECT":
            excluded_kld_reject.append(qid)
            continue
        eligible.append({
            "quant_id": qid,
            "kld": _require_fin_float(raw.get("kld"), f"{qid}.kld", min_value=0.0, code="INVALID_KLD"),
            "pp512_tps": _require_fin_float(raw.get("pp512_tps"), f"{qid}.pp512_tps", positive=True),
            "tg64_tps": _require_fin_float(raw.get("tg64_tps"), f"{qid}.tg64_tps", positive=True),
            "peak_vram_mib": _require_fin_float(raw.get("peak_vram_mib"), f"{qid}.peak_vram_mib", positive=True),
            "kld_tier": tier,
        })

    # Canonical input order before dominance checks guarantees determinism.
    eligible.sort(key=lambda r: (r["kld"], -r["tg64_tps"], -r["pp512_tps"], r["peak_vram_mib"], r["quant_id"]))

    dominated_by: dict[str, list[str]] = {}
    frontier: list[dict[str, Any]] = []
    for cand in eligible:
        dominators = sorted(
            other["quant_id"]
            for other in eligible
            if other["quant_id"] != cand["quant_id"] and _dominates(other, cand)
        )
        if dominators:
            dominated_by[cand["quant_id"]] = dominators
        else:
            frontier.append(cand)

    return {
        "frontier": frontier,
        "frontier_ids": [r["quant_id"] for r in frontier],
        "dominated_by": dict(sorted(dominated_by.items())),
        "excluded_unsupported": sorted(excluded_unsupported),
        "excluded_kld_reject": sorted(excluded_kld_reject),
    }


def evaluate_silicon_model_run(
    run_spec: Mapping[str, Any],
    *,
    n_resamples: int = _sb.DEFAULT_BOOT_RESAMPLES,
    seed: int = _sb.DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    require_known_silicon: bool = True,
    registry: Mapping[str, _rc.QualityThresholds] | None = None,
    core_basis: bool = False,
) -> dict[str, Any]:
    """Validate and statistically evaluate one (silicon_id, model_id) quant matrix."""
    expected_quants = CORE_KERNEL_BASIS_QUANTS if core_basis else ROW11_CANONICAL_QUANTS
    silicon_id, model_id, backend, quality_track, baseline_quant, expected_prov, rows = _validate_run_matrix(
        run_spec,
        require_known_silicon=require_known_silicon,
        core_basis=core_basis,
    )
    family_key = f"{silicon_id}::{model_id}"
    row_by_id = {str(r["quant_id"]): r for r in rows}

    # Baseline row must be measured (never UNSUPPORTED_CONFIG).
    base_row = row_by_id[baseline_quant]
    if str(base_row.get("status", STATUS_MEASURED)) != STATUS_MEASURED:
        raise ParetoRunnerError(
            "INVALID_BASELINE",
            f"{family_key} baseline {baseline_quant!r} must have status={STATUS_MEASURED}",
        )

    evaluated_rows: dict[str, dict[str, Any]] = {}
    unsupported_rows: list[dict[str, Any]] = []
    holm_records: list[dict[str, Any]] = []
    pareto_inputs: list[dict[str, Any]] = []

    for qid in expected_quants:
        row = row_by_id[qid]
        spec = ALL_QUANT_SPECS[qid]
        status = str(row.get("status", STATUS_MEASURED))
        if status not in VALID_STATUSES:
            raise ParetoRunnerError("INVALID_STATUS", f"{family_key}[{qid}] invalid status {status!r}")

        auto_reason = default_unsupported_reason(qid, backend)
        if status == STATUS_UNSUPPORTED:
            reason = row.get("reason")
            if not isinstance(reason, str) or reason not in UNSUPPORTED_REASONS:
                raise ParetoRunnerError(
                    "UNKNOWN_UNSUPPORTED_REASON",
                    f"{family_key}[{qid}] reason {reason!r} not in UNSUPPORTED_REASONS",
                )
            entry = {
                "quant_id": qid,
                "status": STATUS_UNSUPPORTED,
                "reason": reason,
                "container": spec.container,
                "bpw": spec.bpw,
                "ggml_type_id": spec.ggml_type_id,
                "provenance": dict(expected_prov),
                "excluded_from_holm": True,
                "excluded_from_pareto": True,
            }
            evaluated_rows[qid] = entry
            unsupported_rows.append(entry)
            pareto_inputs.append(entry)
            continue

        if auto_reason is not None:
            raise ParetoRunnerError(
                "UNSUPPORTED_BACKEND_MEASURED",
                f"{family_key}[{qid}] cannot be {STATUS_MEASURED} on backend {backend!r} "
                f"(expected {STATUS_UNSUPPORTED} with reason={auto_reason})",
            )

        warmup = row.get("warmup_passes", ABBA_WARMUP)
        warmup_i = _require_int_val(warmup, f"{family_key}[{qid}].warmup_passes", min_value=ABBA_WARMUP, code="INVALID_ABBA")
        cold_start = row.get("cold_start", True)
        if not isinstance(cold_start, bool) or not cold_start:
            raise ParetoRunnerError("INVALID_ABBA", f"{family_key}[{qid}].cold_start must be true")

        kld_info = classify_kld_tier(row.get("wikitext2_kld"), track=quality_track, registry=registry)
        topp_raw = row.get("topp")
        if not isinstance(topp_raw, Mapping):
            raise ParetoRunnerError("INVALID_TOPP_AGREEMENT", f"{family_key}[{qid}].topp must be an object")
        topp_info = evaluate_topp_agreement(topp_raw.get("n_agree"), topp_raw.get("n_items", TOPP_REQUIRED_ITEMS))

        size_gib = _require_fin_float(row.get("size_gib"), f"{family_key}[{qid}].size_gib", positive=True)
        active_gb = _require_fin_float(row.get("active_gb", size_gib), f"{family_key}[{qid}].active_gb", positive=True)

        abba_raw = row.get("abba")
        if not isinstance(abba_raw, Mapping):
            raise ParetoRunnerError("INVALID_ABBA", f"{family_key}[{qid}].abba must be an object")

        metrics_summary: dict[str, dict[str, Any]] = {}
        medians: dict[str, float] = {}
        for metric_name, higher_is_better in PRIMARY_METRICS:
            metric_label = f"{family_key}[{qid}].abba.{metric_name}"
            if qid == baseline_quant:
                raw_a, raw_b = _validate_abba_samples(abba_raw.get(metric_name), metric_label)
                # Baseline summary uses its own arm-A block means.
                a_blocks, _ = _sb.abba_blocks_from_samples(raw_a, raw_b)
                b_sum = _sb.summary_stats(a_blocks)
                medians[metric_name] = float(b_sum["median"])
                metrics_summary[metric_name] = {
                    "metric": metric_name,
                    "higher_is_better": higher_is_better,
                    "n_blocks": ABBA_N_BLOCKS,
                    "measured_passes": ABBA_TOTAL_MEASURED_PASSES,
                    "baseline_self": True,
                    "b_block_summary": b_sum,
                    "verdict": "BASELINE",
                    "p_wilcoxon": 1.0,
                    "p_holm": 1.0,
                }
            else:
                raw_a, raw_b = _validate_abba_samples(abba_raw.get(metric_name), metric_label)
                a_blocks, b_blocks = _sb.abba_blocks_from_samples(raw_a, raw_b)
                stat_res = _sb.analyze_paired_blocks(
                    a_blocks,
                    b_blocks,
                    higher_is_better=higher_is_better,
                    raw_a=raw_a,
                    raw_b=raw_b,
                    n_resamples=n_resamples,
                    seed=seed,
                    alpha=alpha,
                )
                stat_res["family"] = family_key
                stat_res["quant_id"] = qid
                stat_res["metric"] = metric_name
                stat_res["measured_passes"] = ABBA_TOTAL_MEASURED_PASSES
                holm_records.append(stat_res)
                metrics_summary[metric_name] = stat_res
                medians[metric_name] = float(stat_res["b_block_summary"]["median"])

        row_entry = {
            "quant_id": qid,
            "status": STATUS_MEASURED,
            "reason": None,
            "container": spec.container,
            "bpw": spec.bpw,
            "ggml_type_id": spec.ggml_type_id,
            "size_gib": size_gib,
            "active_gb": active_gb,
            "warmup_passes": warmup_i,
            "cold_start": True,
            "kld_info": kld_info,
            "kld": kld_info["kld"],
            "kld_tier": kld_info["tier"],
            "topp": topp_info,
            "pp512_tps": medians["pp512_tps"],
            "tg64_tps": medians["tg64_tps"],
            "peak_vram_mib": medians["peak_vram_mib"],
            "metrics": metrics_summary,
            "provenance": dict(expected_prov),
            "excluded_from_holm": qid == baseline_quant,
            "excluded_from_pareto": kld_info["tier"] == "REJECT",
        }
        evaluated_rows[qid] = row_entry
        pareto_inputs.append(row_entry)

    # Joint Holm-Bonferroni per f"{silicon_id}::{model_id}" excluding UNSUPPORTED_CONFIG rows.
    _sb.apply_family_holm(holm_records, p_key="p_wilcoxon", alpha=alpha)
    pareto = compute_pareto_frontier(pareto_inputs)
    frontier_set = set(pareto["frontier_ids"])
    for qid, entry in evaluated_rows.items():
        if entry["status"] == STATUS_MEASURED:
            entry["on_pareto_frontier"] = qid in frontier_set
        else:
            entry["on_pareto_frontier"] = False

    # Recommended quant: highest tg64_tps on frontier preferring TIER_A over TIER_B.
    best_rec: str | None = None
    if pareto["frontier"]:
        ranked = sorted(
            pareto["frontier"],
            key=lambda r: (0 if r["kld_tier"] == "TIER_A" else 1, -r["tg64_tps"], r["kld"], r["peak_vram_mib"], r["quant_id"]),
        )
        best_rec = str(ranked[0]["quant_id"])

    measured_count = sum(1 for r in evaluated_rows.values() if r["status"] == STATUS_MEASURED)
    return {
        "family_key": family_key,
        "silicon_id": silicon_id,
        "model_id": model_id,
        "backend": backend,
        "quality_track": quality_track,
        "baseline_quant": baseline_quant,
        "provenance": expected_prov,
        "alpha": alpha,
        "abba_n_blocks": ABBA_N_BLOCKS,
        "abba_warmup": ABBA_WARMUP,
        "measured_passes_per_candidate_metric": ABBA_TOTAL_MEASURED_PASSES,
        "total_canonical_quants": len(expected_quants),
        "core_basis": core_basis,
        "measured_quants": measured_count,
        "unsupported_quants": len(unsupported_rows),
        "holm_m": len(holm_records),
        "holm_min_achievable_p_adj": min(1.0, len(holm_records) * (2.0 / float(1 << ABBA_N_BLOCKS))),
        "recommended_quant": best_rec,
        "pareto": pareto,
        "rows": [evaluated_rows[q] for q in expected_quants],
        "unsupported_entries": unsupported_rows,
        "model_meta": dict(run_spec.get("model_meta") or {}),
    }


def _tighten_quality_gates(
    base_registry: Mapping[str, _rc.QualityThresholds],
    proposed: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, float]]:
    """Produce QUALITY_GATE_REGISTRY dict without ever raising existing kld_max."""
    out: dict[str, dict[str, float]] = {}
    for track, th in base_registry.items():
        out[track] = {
            "kld_max": float(th.kld_max),
            "ppl_delta_pct_max": float(th.ppl_delta_pct_max),
            "niah_min": float(th.niah_min),
        }
    if proposed:
        for track, raw in proposed.items():
            if not isinstance(raw, Mapping):
                raise ParetoRunnerError("INVALID_QUALITY_GATE", f"proposed gate {track!r} must be an object")
            kld_max = _require_fin_float(raw["kld_max"], f"proposed[{track}].kld_max", min_value=0.0)
            ppl_max = _require_fin_float(raw["ppl_delta_pct_max"], f"proposed[{track}].ppl_delta_pct_max", min_value=0.0)
            niah_min = _require_fin_float(raw["niah_min"], f"proposed[{track}].niah_min", min_value=0.0, max_value=1.0)
            if track in out:
                # Never silently loosen an existing stricter quality gate.
                out[track] = {
                    "kld_max": min(out[track]["kld_max"], kld_max),
                    "ppl_delta_pct_max": min(out[track]["ppl_delta_pct_max"], ppl_max),
                    "niah_min": max(out[track]["niah_min"], niah_min),
                }
            else:
                out[track] = {
                    "kld_max": min(KLD_TIER_A_MAX, kld_max),
                    "ppl_delta_pct_max": ppl_max,
                    "niah_min": niah_min,
                }
    return out


def emit_consumer_patches(
    receipt: Mapping[str, Any],
    *,
    proposed_gates: Mapping[str, Mapping[str, Any]] | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Emit schema-compatible patch dicts for all four downstream consumers."""
    runs = list(receipt.get("runs") or [])
    is_synthetic = bool(receipt.get("synthetic_dry_run", False))
    stamp = as_of or _dt.date.today().isoformat()

    # 1. planner_catalogs.json patch (preserves existing keys, adds q1_0/mxfp4/nvfp4 + row11 specs).
    dtype_ggml_type = dict(_qp.DTYPE_GGML_TYPE)
    kld_prior = dict(_qp.KLD_PRIOR)
    row11_specs: dict[str, dict[str, Any]] = {}
    kld_samples_by_key: dict[str, list[float]] = {}

    for qid in ROW11_CANONICAL_QUANTS:
        spec = QUANT_SPECS[qid]
        row11_specs[qid] = {
            "planner_key": spec.planner_key,
            "ggml_type_id": spec.ggml_type_id,
            "bpw": spec.bpw,
            "container": spec.container,
            "fitq_code": spec.fitq_code,
            "composite": spec.composite,
            "supported_backends": list(spec.supported_backends),
        }
        if spec.ggml_type_id is not None and not spec.composite:
            if spec.ggml_type_id not in _pb.GGML_TYPE_SPEC:
                raise ParetoRunnerError("INVALID_GGML_TYPE", f"missing GGML_TYPE_SPEC for {spec.ggml_type_id}")
            dtype_ggml_type[spec.planner_key] = int(spec.ggml_type_id)

    for run in runs:
        for row in run["rows"]:
            if row["status"] != STATUS_MEASURED:
                continue
            spec = ALL_QUANT_SPECS[row["quant_id"]]
            if spec.ggml_type_id is not None and not spec.composite:
                kld_samples_by_key.setdefault(spec.planner_key, []).append(float(row["kld"]))

    for key, vals in sorted(kld_samples_by_key.items()):
        if vals:
            kld_prior[key] = round(float(statistics.median(vals)), 6)

    # 4. QUALITY_GATE_REGISTRY patch (never loosens existing stricter Tier A kld_max).
    quality_gate_registry = _tighten_quality_gates(_rc.QUALITY_GATE_REGISTRY, proposed_gates)

    planner_catalogs_patch = {
        "quant_planner.dtype_ggml_type": dict(sorted(dtype_ggml_type.items(), key=lambda kv: (kv[1], kv[0]))),
        "quant_planner.kld_prior": dict(sorted(kld_prior.items())),
        "quant_planner.row11_quant_specs": row11_specs,
        "roofline_ceiling.quality_gate_registry": quality_gate_registry,
    }

    # 2. model_recommender.py patch.
    overrides_by_silicon: dict[str, dict[str, Any]] = {}
    for run in runs:
        sid = str(run["silicon_id"])
        mid = str(run["model_id"])
        overrides_by_silicon.setdefault(sid, {})[mid] = {
            "backend": run["backend"],
            "recommended_quant": run["recommended_quant"],
            "pareto_frontier": list(run["pareto"]["frontier_ids"]),
            "holm_m": int(run["holm_m"]),
            "unsupported": [
                {"quant_id": u["quant_id"], "reason": u["reason"]}
                for u in run["unsupported_entries"]
            ],
        }
    model_recommender_patch = {
        "accelerator_classes": list(_mr.ACCELERATOR_CLASSES),
        "quant_tag_patterns": [
            {"pattern": pat, "quant": tag}
            for pat, tag in EMITTER_QUANT_TAG_PATTERNS
        ],
        "quant_overrides_by_silicon": overrides_by_silicon,
    }

    # 3. model_catalog.json patch (schema_version=1).
    existing_cat = _mr.load_catalog_json()
    existing_models = {m["id"]: dict(m) for m in (existing_cat["models"] if existing_cat else ())}
    models_by_id: dict[str, dict[str, Any]] = {}

    # Aggregate per model across silicon runs.
    runs_by_model: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        runs_by_model.setdefault(str(run["model_id"]), []).append(run)

    for mid in sorted(runs_by_model):
        model_runs = runs_by_model[mid]
        base_entry = dict(existing_models.get(mid, {}))
        meta_override = dict(model_runs[0].get("model_meta") or {})
        entry: dict[str, Any] = {
            "id": mid,
            "name": str(base_entry.get("name") or meta_override.get("name") or mid),
            "family": str(base_entry.get("family") or meta_override.get("family") or _MODEL_CATALOG_DEFAULTS["family"]),
            "release_year": int(base_entry.get("release_year") or meta_override.get("release_year") or _MODEL_CATALOG_DEFAULTS["release_year"]),
            "arch": str(base_entry.get("arch") or meta_override.get("arch") or _MODEL_CATALOG_DEFAULTS["arch"]),
            "total_params_b": float(base_entry.get("total_params_b") or meta_override.get("total_params_b") or _MODEL_CATALOG_DEFAULTS["total_params_b"]),
            "active_params_b": float(base_entry.get("active_params_b") or meta_override.get("active_params_b") or _MODEL_CATALOG_DEFAULTS["active_params_b"]),
            "n_layers": int(base_entry.get("n_layers") or meta_override.get("n_layers") or _MODEL_CATALOG_DEFAULTS["n_layers"]),
            "full_attn_frac": float(base_entry.get("full_attn_frac") or meta_override.get("full_attn_frac") or _MODEL_CATALOG_DEFAULTS["full_attn_frac"]),
            "n_kv_heads": int(base_entry.get("n_kv_heads") or meta_override.get("n_kv_heads") or _MODEL_CATALOG_DEFAULTS["n_kv_heads"]),
            "head_dim": int(base_entry.get("head_dim") or meta_override.get("head_dim") or _MODEL_CATALOG_DEFAULTS["head_dim"]),
            "tasks": list(base_entry.get("tasks") or meta_override.get("tasks") or _MODEL_CATALOG_DEFAULTS["tasks"]),
            "base_quality": float(base_entry.get("base_quality") or meta_override.get("base_quality") or _MODEL_CATALOG_DEFAULTS["base_quality"]),
            "hf_hint": str(base_entry.get("hf_hint") or meta_override.get("hf_hint") or _MODEL_CATALOG_DEFAULTS["hf_hint"]),
            "summary": str(base_entry.get("summary") or meta_override.get("summary") or _MODEL_CATALOG_DEFAULTS["summary"]),
            "release_date": str(base_entry.get("release_date") or meta_override.get("release_date") or _MODEL_CATALOG_DEFAULTS["release_date"]),
            "evidence": "estimated" if is_synthetic else "measured",
        }
        if "swa_window" in base_entry:
            entry["swa_window"] = base_entry["swa_window"]
        elif "swa_window" in meta_override:
            entry["swa_window"] = meta_override["swa_window"]

        # Collect measured quants (prefer frontier-ordered canonical sequence).
        quant_info: dict[str, dict[str, Any]] = {}
        expected_decode: dict[str, float] = dict(base_entry.get("expected_decode_tps") or {})
        for accel in _mr.ACCELERATOR_CLASSES:
            expected_decode.setdefault(accel, 0.0)

        for mr_run in model_runs:
            sid = str(mr_run["silicon_id"])
            rec_q = mr_run["recommended_quant"]
            for row in mr_run["rows"]:
                if row["status"] != STATUS_MEASURED:
                    continue
                qid = row["quant_id"]
                if qid not in quant_info:
                    kld_val = float(row["kld"])
                    q_mult = round(max(0.5, min(1.0, 1.0 - min(0.5, kld_val))), 4)
                    quant_info[qid] = {
                        "quant": qid,
                        "size_gib": round(float(row["size_gib"]), 4),
                        "active_gb": round(float(row["active_gb"]), 4),
                        "quality_mult": q_mult,
                        "note": f"row11 {row['kld_tier']} kld={kld_val:.4f}" + (" (synthetic)" if is_synthetic else ""),
                        "hf_hint": None,
                        "peak_vram_mib": float(row["peak_vram_mib"]),
                    }
                if rec_q == qid and sid in _mr.ACCELERATOR_CLASSES:
                    expected_decode[sid] = round(float(row["tg64_tps"]), 3)

        quants_list = []
        min_free_mem_gib: dict[str, float] = {}
        emit_order = tuple(dict.fromkeys((*ROW11_CANONICAL_QUANTS, *CORE_KERNEL_BASIS_QUANTS)))
        for qid in emit_order:
            if qid not in quant_info:
                continue
            qi = quant_info[qid]
            quants_list.append({
                "quant": qi["quant"],
                "size_gib": qi["size_gib"],
                "active_gb": qi["active_gb"],
                "quality_mult": qi["quality_mult"],
                "note": qi["note"],
                "hf_hint": qi["hf_hint"],
            })
            min_free_mem_gib[qid] = round(max(qi["size_gib"] + 2.0, qi["peak_vram_mib"] / 1024.0 + 1.0), 3)

        entry["quants"] = quants_list
        entry["min_free_mem_gib"] = min_free_mem_gib
        entry["expected_decode_tps"] = {k: float(expected_decode[k]) for k in _mr.ACCELERATOR_CLASSES}
        models_by_id[mid] = entry

    model_catalog_patch = {
        "schema_version": 1,
        "as_of": stamp,
        "accelerator_classes": list(_mr.ACCELERATOR_CLASSES),
        "notes": (
            "Row 11 synthetic dry-run patch (not real hardware receipts)"
            if is_synthetic
            else "Row 11 empirical quant Pareto patch generated by quant_pareto_runner.py"
        ),
        "models": [models_by_id[k] for k in sorted(models_by_id)],
    }

    return {
        "planner_catalogs": planner_catalogs_patch,
        "model_recommender": model_recommender_patch,
        "model_catalog": model_catalog_patch,
        "quality_gate_registry": quality_gate_registry,
    }


def run_suite(
    suite_spec: Mapping[str, Any],
    *,
    n_resamples: int = _sb.DEFAULT_BOOT_RESAMPLES,
    seed: int = _sb.DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    require_known_silicon: bool = True,
    proposed_gates: Mapping[str, Mapping[str, Any]] | None = None,
    as_of: str | None = None,
    core_basis: bool = False,
) -> dict[str, Any]:
    """Run all (silicon_id, model_id) matrices in a suite and emit receipt + 4 patches."""
    runs_raw = suite_spec.get("runs")
    if not isinstance(runs_raw, list) or not runs_raw:
        raise ParetoRunnerError("INVALID_SUITE", "suite spec must contain a non-empty 'runs' list")
    is_synthetic = bool(suite_spec.get("synthetic_dry_run", False))
    seen_families: set[str] = set()
    runs_out: list[dict[str, Any]] = []
    for raw_run in runs_raw:
        res = evaluate_silicon_model_run(
            raw_run,
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
            require_known_silicon=require_known_silicon,
            core_basis=core_basis,
        )
        fk = res["family_key"]
        if fk in seen_families:
            raise ParetoRunnerError("DUPLICATE_FAMILY", f"duplicate run for family {fk!r}")
        seen_families.add(fk)
        runs_out.append(res)

    expected_quants = CORE_KERNEL_BASIS_QUANTS if core_basis else ROW11_CANONICAL_QUANTS
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "synthetic_dry_run": is_synthetic,
        "evidence": "synthetic_dry_run" if is_synthetic else "measured",
        "core_basis": core_basis,
        "canonical_quants": list(expected_quants),
        "n_canonical_quants": len(expected_quants),
        "core_kernel_basis_quants": list(CORE_KERNEL_BASIS_QUANTS),
        "scoped_special_quants": dict(SCOPED_SPECIAL_QUANTS),
        "pruned_whole_model_quants": sorted(PRUNED_WHOLE_MODEL_QUANTS),
        "abba_n_blocks": ABBA_N_BLOCKS,
        "abba_warmup": ABBA_WARMUP,
        "measured_passes_per_candidate_metric": ABBA_TOTAL_MEASURED_PASSES,
        "topp_required_items": TOPP_REQUIRED_ITEMS,
        "kld_tier_a_max": KLD_TIER_A_MAX,
        "kld_tier_b_max": KLD_TIER_B_MAX,
        "seed": seed,
        "n_resamples": n_resamples,
        "alpha": alpha,
        "runs": runs_out,
    }
    receipt["emitted_patches"] = emit_consumer_patches(
        receipt,
        proposed_gates=proposed_gates or suite_spec.get("proposed_gates"),
        as_of=as_of,
    )
    return receipt


def _det_wave(base: float, amp: float, phase: int) -> list[float]:
    """Deterministic zero-RNG 24-sample ABBA wave with slight block variation."""
    out: list[float] = []
    for i in range(ABBA_RAW_PER_ARM):
        # Small deterministic ripple avoids degenerate zero-variance diffs.
        delta = amp * (((i * 7 + phase * 3) % 11) - 5) / 5.0
        out.append(round(max(0.05, base + delta), 6))
    return out


def build_synthetic_dry_run_fixture() -> dict[str, Any]:
    """Build a deterministic synthetic Row 11 fixture (Vulkan + CPU) for --dry-run."""
    prov = {
        "base_weights_sha256": "1" * 64,
        "tokenizer_sha256": "2" * 64,
        "wikitext2_sha256": "3" * 64,
        "prompt_set_sha256": "4" * 64,
    }
    # Profile per canonical quant: (size_gib, active_gb, kld, n_agree_of_200, pp_scale, tg_scale, vram_scale)
    profiles: dict[str, tuple[float, float, float, int, float, float, float]] = {
        "Q8_0": (36.80, 3.45, 0.001, 200, 1.00, 1.00, 1.00),
        "Q6_K": (28.60, 2.75, 0.006, 198, 1.06, 1.18, 0.80),
        "Q5_K_M": (24.40, 2.45, 0.012, 196, 1.10, 1.28, 0.70),
        "Q4_K_M": (20.80, 2.25, 0.024, 193, 1.14, 1.38, 0.62),
        "UD-Q4_K_XL": (21.60, 2.30, 0.018, 195, 1.13, 1.35, 0.64),
        "IQ4_NL": (20.20, 2.20, 0.030, 191, 1.11, 1.33, 0.60),
        "IQ4_XS": (18.80, 2.05, 0.027, 192, 1.15, 1.44, 0.56),
        "IQ3_XXS": (15.20, 1.75, 0.058, 182, 1.18, 1.56, 0.48),
        "IQ2_XXS": (10.27, 1.30, 0.118, 165, 1.22, 1.72, 0.36),
        "FITQ2-fq4": (18.40, 2.00, 0.026, 192, 1.02, 1.12, 0.55),
        "FITQ2-fq2": (9.80, 1.22, 0.105, 169, 1.08, 1.32, 0.33),
        "NVFP4": (19.60, 2.15, 0.029, 191, 1.17, 1.41, 0.58),
        "MXFP4": (18.90, 2.08, 0.031, 190, 1.16, 1.43, 0.57),
        "Q1_0": (5.60, 0.85, 0.195, 138, 1.35, 2.10, 0.22),
    }

    def _make_run(silicon_id: str, backend: str, base_pp: float, base_tg: float, base_vram: float) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        base_pp_a = _det_wave(base_pp, base_pp * 0.008, 1)
        base_tg_a = _det_wave(base_tg, base_tg * 0.010, 2)
        base_vram_a = _det_wave(base_vram, base_vram * 0.004, 3)
        for idx, qid in enumerate(ROW11_CANONICAL_QUANTS):
            unsupported_reason = default_unsupported_reason(qid, backend)
            if unsupported_reason is not None:
                rows.append({
                    "quant_id": qid,
                    "status": STATUS_UNSUPPORTED,
                    "reason": unsupported_reason,
                    "provenance": dict(prov),
                })
                continue
            size_gib, active_gb, kld, n_agree, pp_s, tg_s, mem_s = profiles[qid]
            rows.append({
                "quant_id": qid,
                "status": STATUS_MEASURED,
                "size_gib": size_gib,
                "active_gb": active_gb,
                "wikitext2_kld": kld,
                "warmup_passes": ABBA_WARMUP,
                "cold_start": True,
                "topp": {"n_agree": n_agree, "n_items": TOPP_REQUIRED_ITEMS},
                "provenance": dict(prov),
                "abba": {
                    "pp512_tps": {
                        "raw_a": list(base_pp_a),
                        "raw_b": _det_wave(base_pp * pp_s, base_pp * 0.008, idx + 4),
                    },
                    "tg64_tps": {
                        "raw_a": list(base_tg_a),
                        "raw_b": _det_wave(base_tg * tg_s, base_tg * 0.010, idx + 7),
                    },
                    "peak_vram_mib": {
                        "raw_a": list(base_vram_a),
                        "raw_b": _det_wave(base_vram * mem_s, base_vram * 0.004, idx + 11),
                    },
                },
            })
        return {
            "silicon_id": silicon_id,
            "model_id": "qwen4-35b-a3b",
            "backend": backend,
            "quality_track": "default",
            "baseline_quant": BASELINE_QUANT_ID,
            "provenance": dict(prov),
            "rows": rows,
        }

    return {
        "synthetic_dry_run": True,
        "runs": [
            _make_run("apple_agx_m1", "vulkan", 120.0, 20.0, 38912.0),
            _make_run("cpu", "cpu", 18.0, 2.5, 39424.0),
        ],
    }


def build_synthetic_core_basis_fixture() -> dict[str, Any]:
    """Build a deterministic synthetic 7-quant pure distinct-kernel basis fixture."""
    base = build_synthetic_dry_run_fixture()
    run = base["runs"][0]
    prov = dict(run["provenance"])
    keep = set(CORE_KERNEL_BASIS_QUANTS) - {"Q3_K_M"}
    rows = [r for r in run["rows"] if r["quant_id"] in keep]
    base_pp_a = _det_wave(120.0, 120.0 * 0.008, 1)
    base_tg_a = _det_wave(20.0, 20.0 * 0.010, 2)
    base_vram_a = _det_wave(38912.0, 38912.0 * 0.004, 3)
    rows.append({
        "quant_id": "Q3_K_M",
        "status": STATUS_MEASURED,
        "size_gib": 16.50,
        "active_gb": 1.90,
        "wikitext2_kld": 0.050,
        "warmup_passes": ABBA_WARMUP,
        "cold_start": True,
        "topp": {"n_agree": 185, "n_items": TOPP_REQUIRED_ITEMS},
        "provenance": prov,
        "abba": {
            "pp512_tps": {"raw_a": list(base_pp_a), "raw_b": _det_wave(120.0 * 1.17, 120.0 * 0.008, 19)},
            "tg64_tps": {"raw_a": list(base_tg_a), "raw_b": _det_wave(20.0 * 1.50, 20.0 * 0.010, 23)},
            "peak_vram_mib": {"raw_a": list(base_vram_a), "raw_b": _det_wave(38912.0 * 0.51, 38912.0 * 0.004, 29)},
        },
    })
    return {
        "synthetic_dry_run": True,
        "runs": [{
            "silicon_id": "apple_agx_m1",
            "model_id": "qwen35-4b",
            "backend": "vulkan",
            "quality_track": "default",
            "baseline_quant": BASELINE_QUANT_ID,
            "provenance": prov,
            "rows": rows,
        }],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Row 11 empirical quant-selection and per-silicon Pareto runner (pure stdlib).",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dry-run", action="store_true", help="Run deterministic synthetic Row 11 fixture.")
    src.add_argument("--input", type=Path, help="Input Row 11 suite JSON path.")
    parser.add_argument("--core-basis", action="store_true", help="Evaluate the 7 pure distinct-kernel basis quants only.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for receipt JSON.")
    parser.add_argument("--emit-dir", type=Path, default=None, help="Optional directory for 4 consumer patch JSON files.")
    parser.add_argument("--seed", type=int, default=_sb.DEFAULT_SEED, help="Deterministic bootstrap RNG seed.")
    parser.add_argument("--resamples", type=int, default=_sb.DEFAULT_BOOT_RESAMPLES, help="Bootstrap resamples.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Holm-Bonferroni family-wise alpha.")
    parser.add_argument("--json", action="store_true", help="Print full strict receipt JSON to stdout.")
    return parser


def _write_emitted_patches(emit_dir: Path, patches: Mapping[str, Any]) -> None:
    emit_dir.mkdir(parents=True, exist_ok=True)
    mapping = (
        ("planner_catalogs_patch.json", patches["planner_catalogs"]),
        ("model_recommender_patch.json", patches["model_recommender"]),
        ("model_catalog_patch.json", patches["model_catalog"]),
        ("quality_gate_registry_patch.json", patches["quality_gate_registry"]),
    )
    for fname, payload in mapping:
        _pb.atomic_write_json(emit_dir / fname, payload)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        alpha = _require_fin_float(args.alpha, "alpha", positive=True, max_value=1.0)
        resamples = _require_int_val(args.resamples, "resamples", min_value=100, max_value=200_000)
        if args.dry_run:
            spec = build_synthetic_core_basis_fixture() if args.core_basis else build_synthetic_dry_run_fixture()
        else:
            spec = _pb.load_json_spec(args.input, error_cls=ValueError)
        receipt = run_suite(
            spec,
            n_resamples=resamples,
            seed=int(args.seed),
            alpha=alpha,
            core_basis=bool(args.core_basis),
        )
        if args.out is not None:
            _pb.atomic_write_json(args.out, receipt)
        if args.emit_dir is not None:
            _write_emitted_patches(args.emit_dir, receipt["emitted_patches"])
    except (ParetoRunnerError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(_pb.dumps_strict_json(receipt))
    else:
        summary = {
            "schema_version": receipt["schema_version"],
            "synthetic_dry_run": receipt["synthetic_dry_run"],
            "n_canonical_quants": receipt["n_canonical_quants"],
            "runs": [
                {
                    "family_key": r["family_key"],
                    "backend": r["backend"],
                    "measured_quants": r["measured_quants"],
                    "unsupported_quants": r["unsupported_quants"],
                    "holm_m": r["holm_m"],
                    "recommended_quant": r["recommended_quant"],
                    "pareto_frontier": r["pareto"]["frontier_ids"],
                }
                for r in receipt["runs"]
            ],
            "emitted_consumers": sorted(receipt["emitted_patches"].keys()),
        }
        print(_pb.dumps_strict_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
