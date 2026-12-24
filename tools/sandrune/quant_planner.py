#!/usr/bin/env python3
"""
QT-01 automatic mixed-precision quant planner for SandRunes.

Deterministic, fail-closed planner that turns a tensor-level model description
plus a size budget into exact ``llama-quantize --tensor-type <regex>=<dtype>``
flags, a predicted size/bits-per-weight, and a decode roof delta.

Input schema ``sandrune.quant_planner_qt01.v1``::

    {
      "schema": "sandrune.quant_planner_qt01.v1",
      "quality_track": "default",            # key of QUALITY_GATE_REGISTRY
      "device": "m1pro_hk_0x6f",             # roof_device_anchors id, dict, or null
      "model": {...},                        # optional roofline ModelSpec overrides
      "budget": {"max_model_gib": 8.0, "target_bpw": 4.5},   # at least one
      "sensitivity": {"format": "imatrix", "entries": {...}},  # optional
      "tensors": [
        {"name": "blk.0.ffn_down.weight", "shape": [14336, 4096], "dtype": "f16",
         "sensitivity": 0.9}
      ]
    }

Architectural protection rules (a tensor is never planned below its floor):

=====================================  =====  ==========================================
class                                  floor  matching tensor names
=====================================  =====  ==========================================
token_embd                             q6_k   ``token_embd.weight``
output                                 q6_k   ``output.weight``, ``lm_head.weight``
attn_q / attn_k / attn_o               q5_k   ``attn_q|k|o.weight``
attn_v                                 q6_k   ``attn_v.weight``
norm                                   f16    ``*norm.weight`` (never quantized)
router                                 q8_0   ``ffn_gate_inp.weight`` (MoE routing)
ffn                                    iq2_xs ``ffn_gate|up|down|gate_up[_exps][.N].weight``
other                                  q8_0   anything else (conservative default)
=====================================  =====  ==========================================

FFN/MoE expert tensors are the primary compression levers: they carry the
lowest floor and (without a measured table) the lowest architectural prior.

Solver: greedy marginal-distortion-per-byte. Every tensor starts at its floor
(and never above its current dtype, since lost information cannot be restored);
the upgrade step with the best estimated KLD reduction per extra byte that still
fits the budget is applied until nothing fits. Ties break on tensor name, so the
result is a deterministic function of the spec. If even the floor plan exceeds
the budget, or the minimum-KLD plan still exceeds the track's ``kld_max``, the
planner fails closed with a stable error code.

Distortion model (an estimate, not a measurement)::

    kld_est = sum_t (n_t / N) * s_t * KLD_PRIOR[dtype_t]

``KLD_PRIOR`` holds heuristic mean-KLD-vs-f16 priors per dtype (approximate
llama.cpp imatrix-quantize log values for llama-family models) and ``s_t`` is
the relative sensitivity normalised to mean one over the parameter mass, so a
uniform dtype reproduces ``KLD_PRIOR[dtype]`` exactly. Perplexity and NIAH are
never predicted: the receipt's ``quality_gate`` is the real
``evaluate_quality_gate`` verdict and stays FAIL_MISSING_METRIC until those two
metrics are measured on hardware. Pure standard library; no third-party deps.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import heapq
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

import roofline_ceiling as rc  # noqa: E402
from sandrune_common import atomic_write_json  # noqa: E402

QUANT_PLANNER_SCHEMA = "sandrune.quant_planner_qt01.v1"
PLANNER_ID = "qt01_greedy_marginal_kld_per_byte_v1"
GIB = rc.GIB
DEFAULT_DEVICE_ID = "m1pro_hk_0x6f"
ROOF_CFG: dict[str, Any] = {"ctx": 8192, "kv_type": "f16", "w_scale": 1.0}

ERROR_INVALID_SPEC = "INVALID_SPEC"
ERROR_INFEASIBLE_BUDGET = "INFEASIBLE_BUDGET"
ERROR_QUALITY_INFEASIBLE = "QUALITY_TRACK_INFEASIBLE"
ERROR_ROOF = "ROOF_ERROR"

# ggml type name -> type id in roofline_ceiling.GGML_TYPE_SPEC. Bits per weight
# come from the block spec, so tensor byte counts match the GGUF layout exactly.
DTYPE_GGML_TYPE: dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "q8_1": 9,
    "q2_k": 10,
    "q3_k": 11,
    "q4_k": 12,
    "q5_k": 13,
    "q6_k": 14,
    "q8_k": 15,
    "iq2_xxs": 16,
    "iq2_xs": 17,
    "iq3_xxs": 18,
    "iq4_nl": 20,
    "iq3_s": 21,
    "iq2_s": 22,
    "iq4_xs": 23,
}
DTYPE_BPW: dict[str, float] = {
    name: rc.GGML_TYPE_SPEC[tid][1] * 8.0 / rc.GGML_TYPE_SPEC[tid][0]
    for name, tid in DTYPE_GGML_TYPE.items()
}

# Heuristic mean-KLD-vs-f16 priors per dtype (approximate llama.cpp
# imatrix-quantize log values for llama-family 7B-70B models). f16/f32 are the
# reference (zero distortion). The ladder below is strictly decreasing.
KLD_PRIOR: dict[str, float] = {
    "f32": 0.0,
    "f16": 0.0,
    "q8_1": 0.0015,
    "q8_k": 0.0015,
    "q8_0": 0.001,
    "q6_k": 0.006,
    "q5_1": 0.020,
    "q5_0": 0.022,
    "q5_k": 0.012,
    "q4_k": 0.024,
    "iq4_xs": 0.027,
    "iq4_nl": 0.030,
    "q4_1": 0.038,
    "q4_0": 0.040,
    "q3_s": 0.052,
    "q3_k": 0.050,
    "iq3_xxs": 0.055,
    "q2_k": 0.095,
    "iq2_s": 0.078,
    "iq2_xs": 0.085,
    "iq2_xxs": 0.100,
}

# Solver ladder, ascending bits per weight. iq4_nl shares q4_k's 4.5 bpw with a
# higher prior, so it is only ever a transient rung; it is kept because it is a
# valid llama-quantize target and a common source dtype.
CANDIDATE_DTYPES: tuple[str, ...] = (
    "iq2_xs", "iq3_xxs", "q3_k", "iq4_nl", "q4_k", "q5_k", "q6_k", "q8_0", "f16",
)

# Architectural protection floors: a tensor is never planned below these.
CLASS_FLOOR: dict[str, str] = {
    "token_embd": "q6_k",
    "output": "q6_k",
    "attn_q": "q5_k",
    "attn_k": "q5_k",
    "attn_v": "q6_k",
    "attn_o": "q5_k",
    "norm": "f16",
    "router": "q8_0",
    "loop_cond": "iq2_xs",
    "ffn": "iq2_xs",
    "other": "q8_0",
}
# Architectural heuristic sensitivity priors (relative, mean-one normalised).
CLASS_PRIOR: dict[str, float] = {
    "token_embd": 1.0,
    "output": 1.2,
    "attn_q": 0.8,
    "attn_k": 0.8,
    "attn_v": 1.0,
    "attn_o": 0.9,
    "norm": 1.0,
    "router": 1.5,
    "loop_cond": 0.25,
    "ffn": 0.5,
    "other": 1.0,
}

_CLASS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("token_embd", r"(?:^|\.)token_embd\.weight$"),
    ("output", r"(?:^|\.)output\.weight$|(?:^|\.)lm_head\.weight$"),
    ("norm", r"(?:^|\.)[a-z0-9_]*norm\.weight$"),
    ("router", r"(?:^|\.)ffn_gate_inp\.weight$"),
    ("loop_cond", r"(?:^|\.)(?:loop_cond|cond_proj|c_gamma|c_beta|c_gate|exit_gate|adaln_proj|loop_gate|loop_adapter)(?:\.[A-Za-z0-9_]+)*\.weight$"),
    ("attn_q", r"(?:^|\.)attn_q\.weight$"),
    ("attn_k", r"(?:^|\.)attn_k\.weight$"),
    ("attn_v", r"(?:^|\.)attn_v\.weight$"),
    ("attn_o", r"(?:^|\.)attn_o\.weight$"),
    ("ffn", r"(?:^|\.)ffn_(?:gate|up|down|gate_up)(?:_exps)?(?:\.\d+)?\.weight$"),
)
_CLASS_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (cls, re.compile(pat)) for cls, pat in _CLASS_PATTERNS
)
_TENSOR_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_MOE_EXPERT_RE = re.compile(r"(?:^|\.)ffn_(?:gate|up|down|gate_up)(?:_exps|\.\d+)\.weight$")

_SPEC_KEYS = frozenset({"schema", "model", "device", "quality_track", "budget", "sensitivity", "tensors"})
_TENSOR_KEYS = frozenset({"name", "shape", "n_params", "dtype", "sensitivity"})
_BUDGET_KEYS = frozenset({"max_model_gib", "target_bpw"})
_SENSITIVITY_KEYS = frozenset({
    "format", "entries", "per_loop_entries", "loop_k_max", "domain_mix", "windows_per_loop", "seq_len",
})
_MODEL_KEYS = frozenset({
    "id", "name", "arch", "active_params_b", "n_layers", "full_attn_frac", "n_kv_heads",
    "head_dim", "swa_window", "n_embd", "vocab", "act_mb_per_token", "lm_head_gib_estimate",
    "measured_tg_tps", "measured_source",
})


class QuantPlanError(ValueError):
    """Fail-closed planner error carrying a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --- Validation helpers ---------------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_float(value: Any, where: str) -> float:
    if not _is_number(value):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be a JSON number (got {value!r})")
    out = float(value)
    if not math.isfinite(out):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be finite (got {value!r})")
    return out


def _positive_float(value: Any, where: str) -> float:
    out = _finite_float(value, where)
    if not out > 0.0:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be > 0 (got {value!r})")
    return out


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be a positive integer (got {value!r})")
    if value <= 0:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be a positive integer (got {value!r})")
    return value


def _non_negative_float(value: Any, where: str) -> float:
    out = _finite_float(value, where)
    if out < 0.0:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be >= 0 (got {value!r})")
    return out


def _require_dict(value: Any, where: str, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be a JSON object (got {type(value).__name__})")
    unknown = sorted(str(k) for k in value if k not in allowed)
    if unknown:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} has unknown key(s): {', '.join(unknown)}")
    return value


def dtype_nbytes(n_params: int, dtype: str) -> int:
    """Exact GGUF tensor byte count for ``n_params`` elements in ``dtype``."""
    try:
        blk_el, blk_bytes = rc.GGML_TYPE_SPEC[DTYPE_GGML_TYPE[dtype]]
    except KeyError as exc:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"unknown dtype {dtype!r}") from exc
    return ((n_params + blk_el - 1) // blk_el) * blk_bytes


def classify_tensor(name: str) -> str:
    """Map a GGUF tensor name to its protection class."""
    for cls, rx in _CLASS_RES:
        if rx.search(name):
            return cls
    return "other"


def _reject_json_constant(token: str) -> Any:
    raise QuantPlanError(ERROR_INVALID_SPEC, f"non-finite JSON constant {token!r} is not allowed")


def _ceiling_index(current_dtype: str) -> int | None:
    """Highest ladder rung whose bpw does not exceed the current dtype's bpw, or None if below the ladder."""
    cur_bpw = DTYPE_BPW[current_dtype]
    best: int | None = None
    for j, name in enumerate(CANDIDATE_DTYPES):
        if DTYPE_BPW[name] <= cur_bpw:
            best = j
    return best


def _effective_dtype(tensor: "TensorInput", idx: int) -> str:
    return tensor.pinned_dtype if tensor.pinned_dtype is not None else CANDIDATE_DTYPES[idx]


def _dtype_sort_key(dtype: str) -> tuple[int, float, str]:
    rank = CANDIDATE_DTYPES.index(dtype) if dtype in CANDIDATE_DTYPES else -1
    return (rank, DTYPE_BPW[dtype], dtype)


# --- Parsed input --------------------------------------------------------------------

@dataclass(frozen=True)
class TensorInput:
    name: str
    tensor_class: str
    shape: tuple[int, ...]
    n_params: int
    current_dtype: str
    lo_idx: int
    hi_idx: int
    floor: str
    raw_sensitivity: float
    sensitivity: float
    weight: float
    pinned_dtype: str | None = None

    @property
    def compressible(self) -> bool:
        return self.tensor_class != "norm"


@dataclass(frozen=True)
class Budget:
    max_model_gib: float | None
    target_bpw: float | None
    budget_bytes: float

    @property
    def budget_gib(self) -> float:
        return self.budget_bytes / GIB


@dataclass(frozen=True)
class ParsedSpec:
    tensors: tuple[TensorInput, ...]
    budget: Budget
    quality_track: str
    device: Any
    model: dict[str, Any] | None
    sensitivity_source: str


def _parse_tensor(raw: Any, idx: int) -> tuple[str, str, int, tuple[int, ...], Any]:
    """Validate one tensor entry -> (name, current dtype, n_params, shape, inline sensitivity)."""
    where = f"tensors[{idx}]"
    if not isinstance(raw, dict):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be a JSON object (got {type(raw).__name__})")
    unknown = sorted(str(k) for k in raw if k not in _TENSOR_KEYS)
    if unknown:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} has unknown key(s): {', '.join(unknown)}")
    name = raw.get("name")
    if not isinstance(name, str) or not _TENSOR_NAME_RE.match(name):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where}.name must match {_TENSOR_NAME_RE.pattern!r} (got {name!r})")
    shape_raw = raw.get("shape")
    n_params_raw = raw.get("n_params")
    shape: tuple[int, ...] = ()
    n_params = 0
    if shape_raw is not None:
        if not isinstance(shape_raw, list) or not shape_raw:
            raise QuantPlanError(ERROR_INVALID_SPEC, f"{where}.shape must be a non-empty list of positive integers")
        shape = tuple(_positive_int(d, f"{where}.shape[{k}]") for k, d in enumerate(shape_raw))
        n_params = math.prod(shape)
    if n_params_raw is not None:
        explicit = _positive_int(n_params_raw, f"{where}.n_params")
        if n_params and explicit != n_params:
            raise QuantPlanError(
                ERROR_INVALID_SPEC,
                f"{where}.n_params ({explicit}) disagrees with prod(shape) ({n_params})",
            )
        n_params = explicit
    if n_params <= 0:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} needs a shape or n_params")
    dtype = raw.get("dtype")
    if not isinstance(dtype, str) or dtype not in DTYPE_GGML_TYPE:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            f"{where}.dtype must be one of {', '.join(sorted(DTYPE_GGML_TYPE))} (got {dtype!r})",
        )
    return name, dtype, n_params, shape, raw.get("sensitivity")


def build_multiloop_calibration_schedule(
    *,
    k_max: int = 4,
    total_windows: int = 576,
    seq_len: int = 1024,
    general_ratio: float = 1.0 / 3.0,
    chat_ratio: float = 1.0 / 3.0,
    on_policy_ratio: float = 1.0 / 3.0,
) -> dict[str, Any]:
    """Build a balanced multi-loop GPTQ/imatrix calibration schedule (Dory 2.0 recipe)."""
    valid_k = _positive_int(k_max, "k_max")
    valid_total = _positive_int(total_windows, "total_windows")
    valid_seq = _positive_int(seq_len, "seq_len")
    if valid_total < valid_k or valid_total % valid_k != 0:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            f"total_windows ({valid_total}) must be a positive multiple of k_max ({valid_k})",
        )
    r_gen = _non_negative_float(general_ratio, "general_ratio")
    r_chat = _non_negative_float(chat_ratio, "chat_ratio")
    r_onp = _non_negative_float(on_policy_ratio, "on_policy_ratio")
    r_sum = r_gen + r_chat + r_onp
    if abs(r_sum - 1.0) > 1e-6:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            f"domain ratios must sum to 1.0 (got {r_sum:.8f})",
        )
    w_per_loop = valid_total // valid_k
    gen_per_loop = int(round(w_per_loop * r_gen))
    chat_per_loop = int(round(w_per_loop * r_chat))
    onp_per_loop = w_per_loop - gen_per_loop - chat_per_loop
    if onp_per_loop < 0:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            f"domain rounding produced negative on_policy_replies windows for w_per_loop={w_per_loop}",
        )
    loops = [
        {
            "k": k,
            "windows": w_per_loop,
            "general_text": gen_per_loop,
            "chat": chat_per_loop,
            "on_policy_replies": onp_per_loop,
            "tokens": w_per_loop * valid_seq,
        }
        for k in range(1, valid_k + 1)
    ]
    return {
        "schema": "sandrune.multiloop_calib_schedule.v1",
        "k_max": valid_k,
        "total_windows": valid_total,
        "windows_per_loop": w_per_loop,
        "seq_len": valid_seq,
        "total_tokens": valid_total * valid_seq,
        "domain_mix": {
            "general_text": round(r_gen, 6),
            "chat": round(r_chat, 6),
            "on_policy_replies": round(r_onp, 6),
        },
        "loops": loops,
    }


def _parse_sensitivity_table(
    raw: Any,
    known_names: frozenset[str],
) -> dict[str, float]:
    block = _require_dict(raw, "sensitivity", _SENSITIVITY_KEYS)
    fmt = block.get("format")
    if fmt not in ("imatrix", "kld"):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"sensitivity.format must be 'imatrix' or 'kld' (got {fmt!r})")
    per_loop_raw = block.get("per_loop_entries")
    entries = block.get("entries")
    if per_loop_raw is not None and entries is not None:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            "sensitivity must specify either 'entries' or 'per_loop_entries', not both",
        )
    if per_loop_raw is not None:
        if not isinstance(per_loop_raw, dict) or not per_loop_raw:
            raise QuantPlanError(ERROR_INVALID_SPEC, "sensitivity.per_loop_entries must be a non-empty object")
        loop_k_raw = block.get("loop_k_max")
        expected_k = _positive_int(loop_k_raw, "sensitivity.loop_k_max") if loop_k_raw is not None else len(per_loop_raw)
        expected_keys = [str(k) for k in range(1, expected_k + 1)]
        if sorted(per_loop_raw.keys()) != sorted(expected_keys):
            raise QuantPlanError(
                ERROR_INVALID_SPEC,
                f"sensitivity.per_loop_entries must cover exactly loops 1..{expected_k} (got {sorted(per_loop_raw.keys())})",
            )
        ref_names: frozenset[str] | None = None
        sums: dict[str, float] = {}
        for lk in expected_keys:
            lmap = per_loop_raw[lk]
            if not isinstance(lmap, dict) or not lmap:
                raise QuantPlanError(
                    ERROR_INVALID_SPEC,
                    f"sensitivity.per_loop_entries[{lk!r}] must be a non-empty object",
                )
            cur_names = frozenset(lmap.keys())
            if ref_names is None:
                ref_names = cur_names
            elif cur_names != ref_names:
                raise QuantPlanError(
                    ERROR_INVALID_SPEC,
                    f"sensitivity.per_loop_entries[{lk!r}] must cover the exact same tensors across every loop",
                )
            for name, value in lmap.items():
                where = f"sensitivity.per_loop_entries[{lk!r}][{name!r}]"
                if not isinstance(name, str) or name not in known_names:
                    raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} names a tensor that is not in the spec")
                sums[name] = sums.get(name, 0.0) + _non_negative_float(value, where)
        return {name: total / float(expected_k) for name, total in sums.items()}
    out: dict[str, float] = {}
    if isinstance(entries, dict):
        for name, value in entries.items():
            where = f"sensitivity.entries[{name!r}]"
            if not isinstance(name, str) or name not in known_names:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} names a tensor that is not in the spec")
            out[name] = _non_negative_float(value, where)
    elif isinstance(entries, list):
        for k, entry in enumerate(entries):
            where = f"sensitivity.entries[{k}]"
            if not isinstance(entry, dict) or set(entry) != {"name", "counts"}:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} must be an object with exactly 'name' and 'counts'")
            name = entry["name"]
            if not isinstance(name, str) or name not in known_names:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"{where}.name is not a tensor in the spec")
            counts = entry["counts"]
            if not isinstance(counts, list) or not counts:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"{where}.counts must be a non-empty list of numbers")
            total = 0.0
            for c_idx, count in enumerate(counts):
                total += _non_negative_float(count, f"{where}.counts[{c_idx}]")
            if name in out:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"{where} duplicates tensor {name!r}")
            out[name] = total / len(counts)
    else:
        raise QuantPlanError(ERROR_INVALID_SPEC, "sensitivity.entries must be an object or a list")
    return out


def _parse_budget(spec: dict[str, Any], max_model_gib: Any, target_bpw: Any) -> tuple[float | None, float | None]:
    block = spec.get("budget")
    if block is None:
        block = {}
    block = _require_dict(block, "budget", _BUDGET_KEYS)
    spec_gib = block.get("max_model_gib")
    spec_bpw = block.get("target_bpw")
    gib = max_model_gib if max_model_gib is not None else spec_gib
    bpw = target_bpw if target_bpw is not None else spec_bpw
    if gib is None and bpw is None:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            "no size budget: set budget.max_model_gib or budget.target_bpw (or --max-gib / --target-bpw)",
        )
    out_gib = _positive_float(gib, "max_model_gib") if gib is not None else None
    out_bpw = _positive_float(bpw, "target_bpw") if bpw is not None else None
    return out_gib, out_bpw


def parse_spec(
    spec: Any,
    *,
    max_model_gib: float | None = None,
    target_bpw: float | None = None,
    quality_track: str | None = None,
    device: Any = None,
) -> ParsedSpec:
    """Validate a spec object into a ParsedSpec, raising QuantPlanError on any defect."""
    if not isinstance(spec, dict):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"spec must be a JSON object (got {type(spec).__name__})")
    unknown = sorted(str(k) for k in spec if k not in _SPEC_KEYS)
    if unknown:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"spec has unknown key(s): {', '.join(unknown)}")
    if spec.get("schema") != QUANT_PLANNER_SCHEMA:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            f"spec.schema must be {QUANT_PLANNER_SCHEMA!r} (got {spec.get('schema')!r})",
        )
    raw_tensors = spec.get("tensors")
    if not isinstance(raw_tensors, list) or not raw_tensors:
        raise QuantPlanError(ERROR_INVALID_SPEC, "spec.tensors must be a non-empty list")

    track = quality_track if quality_track is not None else spec.get("quality_track", "default")
    if not isinstance(track, str) or track not in rc.QUALITY_GATE_REGISTRY:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            f"unknown quality_track {track!r} (registered: {', '.join(sorted(rc.QUALITY_GATE_REGISTRY))})",
        )
    model = spec.get("model")
    if model is not None:
        model = _require_dict(model, "model", _MODEL_KEYS)
    dev = device if device is not None else spec.get("device", DEFAULT_DEVICE_ID)
    if dev is not None and not isinstance(dev, (str, dict)):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"spec.device must be an anchor id, an anchor object, or null (got {dev!r})")

    parsed = [_parse_tensor(raw, i) for i, raw in enumerate(raw_tensors)]
    names = [p[0] for p in parsed]
    duplicates = sorted(n for n, c in Counter(names).items() if c > 1)
    if duplicates:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"duplicate tensor name(s): {', '.join(duplicates[:10])}")
    known = frozenset(names)

    table: dict[str, float] = {}
    sens_source = "architectural_priors"
    if spec.get("sensitivity") is not None:
        table = _parse_sensitivity_table(spec["sensitivity"], known)
        sens_source = f"table:{spec['sensitivity'].get('format')}"

    tensors: list[TensorInput] = []
    for name, current_dtype, n_params, shape, inline in parsed:
        cls = classify_tensor(name)
        floor = CLASS_FLOOR[cls]
        lo = CANDIDATE_DTYPES.index(floor)
        hi = _ceiling_index(current_dtype)
        pinned_dtype: str | None = None
        if hi is None:
            # Source dtype sits below the lowest ladder rung (e.g. iq2_xxs); never promote it.
            lo = 0
            hi = 0
            pinned_dtype = current_dtype
        else:
            lo = min(lo, hi)
        if inline is not None:
            if name in table:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"tensor {name!r} sets sensitivity both inline and in the table")
            table[name] = _non_negative_float(inline, f"tensor {name!r} sensitivity")
        tensors.append(TensorInput(
            name=name, tensor_class=cls, shape=shape, n_params=n_params, current_dtype=current_dtype,
            lo_idx=lo, hi_idx=hi, floor=floor, raw_sensitivity=0.0, sensitivity=0.0, weight=0.0,
            pinned_dtype=pinned_dtype,
        ))

    compressible = [t for t in tensors if t.compressible]
    if not compressible:
        raise QuantPlanError(ERROR_INVALID_SPEC, "spec must include at least one compressible tensor")
    if table:
        missing = sorted(t.name for t in compressible if t.name not in table)
        if missing:
            raise QuantPlanError(
                ERROR_INVALID_SPEC,
                f"sensitivity table must cover every compressible tensor; missing: {', '.join(missing[:10])}",
            )
    raw_sens = {t.name: table.get(t.name, CLASS_PRIOR[t.tensor_class]) for t in compressible}
    mass = sum(t.n_params for t in compressible)
    if mass <= 0:
        raise QuantPlanError(ERROR_INVALID_SPEC, "spec must include at least one compressible tensor")
    mean = sum(t.n_params * raw_sens[t.name] for t in compressible) / mass
    if not mean > 0.0:
        raise QuantPlanError(ERROR_INVALID_SPEC, "sensitivity weights must not all be zero")

    weighted: list[TensorInput] = []
    for t in tensors:
        if t.compressible:
            sens = raw_sens[t.name] / mean
            weighted.append(replace(t, raw_sensitivity=raw_sens[t.name], sensitivity=sens, weight=(t.n_params / mass) * sens))
        else:
            weighted.append(t)

    gib, bpw = _parse_budget(spec, max_model_gib, target_bpw)
    total_params = sum(t.n_params for t in tensors)
    limits = []
    if gib is not None:
        limits.append(gib * GIB)
    if bpw is not None:
        limits.append(bpw * total_params / 8.0)
    budget = Budget(max_model_gib=gib, target_bpw=bpw, budget_bytes=min(limits))
    return ParsedSpec(
        tensors=tuple(weighted), budget=budget, quality_track=track, device=dev, model=model,
        sensitivity_source=sens_source,
    )


def load_spec(path: Path | str) -> dict[str, Any]:
    """Read a spec JSON file, failing closed on I/O or decode errors."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except FileNotFoundError as exc:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"spec file not found: {p}") from exc
    except OSError as exc:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"cannot read spec {p}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"spec {p} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise QuantPlanError(ERROR_INVALID_SPEC, f"spec {p} must contain a JSON object")
    return raw


# --- Solver --------------------------------------------------------------------------

def _step_key(gain: float, cost: int) -> float:
    return -gain / cost if cost > 0 else -math.inf


def solve(tensors: tuple[TensorInput, ...], budget_bytes: float) -> tuple[list[int], int]:
    """Greedy marginal-KLD-per-byte solver; returns ladder indices and the upgrade count.

    Every tensor starts at ``lo_idx``. The affordable step with the best KLD
    reduction per extra byte is applied (ties break on tensor name) until no
    step fits. A step that does not fit is never retried because the total only
    grows. Raises INFEASIBLE_BUDGET when even the floor plan exceeds the budget.
    """
    cur = [t.lo_idx for t in tensors]
    total = sum(dtype_nbytes(t.n_params, _effective_dtype(t, cur[i])) for i, t in enumerate(tensors))
    if total > budget_bytes:
        floor_gib = total / GIB
        budget_gib = budget_bytes / GIB
        raise QuantPlanError(
            ERROR_INFEASIBLE_BUDGET,
            f"budget {budget_gib:.6f} GiB is infeasible: the minimum-floor plan needs {floor_gib:.6f} GiB "
            f"(over by {floor_gib - budget_gib:.6f} GiB). Protection floors: "
            + ", ".join(f"{cls}>={dt}" for cls, dt in sorted(CLASS_FLOOR.items()))
            + ". Raise the budget; protection floors are architectural and not budget-negotiable.",
        )

    heap: list[tuple[float, str, int, int]] = []

    def push(i: int) -> None:
        t = tensors[i]
        j = cur[i]
        if t.pinned_dtype is not None or j >= t.hi_idx:
            return
        cost = dtype_nbytes(t.n_params, CANDIDATE_DTYPES[j + 1]) - dtype_nbytes(t.n_params, CANDIDATE_DTYPES[j])
        gain = t.weight * (KLD_PRIOR[CANDIDATE_DTYPES[j]] - KLD_PRIOR[CANDIDATE_DTYPES[j + 1]])
        if gain <= 0.0:
            return
        heapq.heappush(heap, (_step_key(gain, cost), t.name, i, j))

    for i in range(len(tensors)):
        push(i)
    steps = 0
    while heap:
        _, _, i, j = heapq.heappop(heap)
        if cur[i] != j:
            continue
        t = tensors[i]
        cost = dtype_nbytes(t.n_params, CANDIDATE_DTYPES[j + 1]) - dtype_nbytes(t.n_params, CANDIDATE_DTYPES[j])
        if total + cost > budget_bytes:
            continue
        total += cost
        cur[i] = j + 1
        steps += 1
        push(i)
    return cur, steps


def _plan_bytes_and_kld(tensors: tuple[TensorInput, ...], indices: list[int], *, use_current: bool = False) -> tuple[int, float]:
    total = 0
    kld = 0.0
    for t, j in zip(tensors, indices):
        dt = t.current_dtype if use_current else _effective_dtype(t, j)
        total += dtype_nbytes(t.n_params, dt)
        if t.compressible:
            kld += t.weight * KLD_PRIOR[dt]
    return total, kld


def _uniform_candidate(tensors: tuple[TensorInput, ...], dtype: str) -> list[int]:
    idx = CANDIDATE_DTYPES.index(dtype)
    return [min(max(idx, t.lo_idx), t.hi_idx) for t in tensors]


def best_uniform_plan(tensors: tuple[TensorInput, ...], budget_bytes: float) -> dict[str, Any]:
    """The highest-bpw uniform dtype whose plan (floors respected) fits the budget."""
    chosen: dict[str, Any] | None = None
    for dtype in CANDIDATE_DTYPES:
        indices = _uniform_candidate(tensors, dtype)
        total, kld = _plan_bytes_and_kld(tensors, indices)
        if chosen is None or total <= budget_bytes:
            chosen = {"dtype": dtype, "total_bytes": total, "estimated_kld": kld, "fits_budget": total <= budget_bytes}
    assert chosen is not None
    chosen["total_gib"] = chosen["total_bytes"] / GIB
    chosen["effective_bpw"] = chosen["total_bytes"] * 8.0 / sum(t.n_params for t in tensors)
    return chosen


# --- llama-quantize flag emission ------------------------------------------------------

def _template(name: str) -> str:
    return re.sub(r"\d+", r"\\d+", re.escape(name))


def _tokenize_template(tmpl: str) -> tuple[str, ...]:
    """Split a regex template into atomic units so prefix/suffix never split escapes."""
    tokens: list[str] = []
    i = 0
    n = len(tmpl)
    while i < n:
        if tmpl[i] == "\\":
            if tmpl.startswith(r"\d+", i):
                tokens.append(r"\d+")
                i += 3
            elif i + 1 < n:
                tokens.append(tmpl[i:i + 2])
                i += 2
            else:
                tokens.append(tmpl[i])
                i += 1
        else:
            tokens.append(tmpl[i])
            i += 1
    return tuple(tokens)


def _common_prefix(items: list[tuple[str, ...]]) -> tuple[str, ...]:
    prefix = list(items[0])
    for item in items[1:]:
        limit = min(len(prefix), len(item))
        k = 0
        while k < limit and prefix[k] == item[k]:
            k += 1
        del prefix[k:]
        if not prefix:
            break
    return tuple(prefix)


def _common_suffix(items: list[tuple[str, ...]], limit: int) -> tuple[str, ...]:
    suffix: list[str] = []
    k = 0
    while k < limit:
        tok = items[0][len(items[0]) - 1 - k]
        if any(it[len(it) - 1 - k] != tok for it in items[1:]):
            break
        suffix.append(tok)
        k += 1
    suffix.reverse()
    return tuple(suffix)


def _merge_regex(group: list[str]) -> str | None:
    """Merge templates into one regex core, or None when they share no usable prefix/suffix."""
    if len(group) == 1:
        core = group[0]
        try:
            re.compile("^" + core + "$")
        except re.error as exc:
            raise QuantPlanError(ERROR_INVALID_SPEC, f"invalid regex template {core!r}: {exc}") from exc
        return core
    tokenized = [_tokenize_template(g) for g in group]
    prefix = _common_prefix(tokenized)
    suffix = _common_suffix(tokenized, min(len(t) for t in tokenized) - len(prefix))
    middles = ["".join(t[len(prefix):len(t) - len(suffix)]) for t in tokenized]
    if not prefix or not suffix or any(not m for m in middles):
        return None
    core = "".join(prefix) + "(?:" + "|".join(middles) + ")" + "".join(suffix)
    try:
        re.compile("^" + core + "$")
    except re.error:
        return None
    return core


def _coalesce_templates(templates: list[str]) -> list[tuple[str, list[str]]]:
    """Group sorted templates by a non-empty common prefix/suffix into merged regex cores."""
    groups: list[list[str]] = []
    for tmpl in sorted(templates):
        if groups and _merge_regex(groups[-1] + [tmpl]) is not None:
            groups[-1].append(tmpl)
        else:
            groups.append([tmpl])
    return [(_merge_regex(group) or group[0], group) for group in groups]


def _flag_entry(core: str, dtype: str, members: list[int], tensors: tuple[TensorInput, ...]) -> dict[str, Any]:
    pattern = "^" + core + "$"
    try:
        re.compile(pattern)
    except re.error as exc:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"invalid emitted regex {pattern!r}: {exc}") from exc
    names = sorted(tensors[i].name for i in members)
    return {
        "regex": pattern,
        "dtype": dtype,
        "flag": pattern + "=" + dtype,
        "classes": sorted({tensors[i].tensor_class for i in members}),
        "tensors": names,
        "n_params": sum(tensors[i].n_params for i in members),
        "bytes": sum(dtype_nbytes(tensors[i].n_params, dtype) for i in members),
    }


def build_tensor_types(tensors: tuple[TensorInput, ...], indices: list[int]) -> list[dict[str, Any]]:
    """Coalesce the planned dtypes into anchored, non-overlapping ``--tensor-type`` regexes.

    A tensor name generalises to a template by replacing digit runs with ``\\d+``
    (layer and expert indices). A template becomes one regex only when every
    tensor sharing it has the same dtype; otherwise each name gets its own exact
    regex. Templates that share a prefix and suffix are merged into an
    alternation so whole tensor classes collapse into one flag.
    """
    by_dtype: dict[str, list[int]] = {}
    for i, j in enumerate(indices):
        by_dtype.setdefault(_effective_dtype(tensors[i], j), []).append(i)
    template_counts = Counter(_template(t.name) for t in tensors)
    flags: list[dict[str, Any]] = []
    for dtype in sorted(by_dtype, key=_dtype_sort_key):
        idxs = sorted(by_dtype[dtype], key=lambda i: tensors[i].name)
        groups: dict[str, list[int]] = {}
        for i in idxs:
            groups.setdefault(_template(tensors[i].name), []).append(i)
        full: list[tuple[str, list[int]]] = []
        for tmpl in sorted(groups):
            members = groups[tmpl]
            if len(members) == template_counts[tmpl]:
                full.append((tmpl, members))
            else:
                for i in members:
                    flags.append(_flag_entry(re.escape(tensors[i].name), dtype, [i], tensors))
        for core, tmpls in _coalesce_templates([tmpl for tmpl, _ in full]):
            members = [i for tmpl, group in full if tmpl in tmpls for i in group]
            flags.append(_flag_entry(core, dtype, members, tensors))
    return flags


def build_quantize_argv(flags: list[dict[str, Any]], tensors: tuple[TensorInput, ...], indices: list[int]) -> list[str]:
    """Exact ``llama-quantize`` argv; ``<input.gguf>``/``<output.gguf>`` are placeholders.

    The positional base type is the dtype holding the most parameters. The
    token-embedding and output types are repeated through their explicit flags so
    the plan holds regardless of whether llama-quantize applies the generic
    ``--tensor-type`` overrides before or after its built-in special cases.
    """
    argv = ["llama-quantize"]
    for cls, option in (("token_embd", "--token-embedding-type"), ("output", "--output-tensor-type")):
        dtypes = sorted({_effective_dtype(t, j) for t, j in zip(tensors, indices) if t.tensor_class == cls})
        if len(dtypes) == 1:
            argv += [option, dtypes[0]]
    for flag in flags:
        argv += ["--tensor-type", flag["flag"]]
    dominant: dict[str, int] = {}
    for t, j in zip(tensors, indices):
        dtype = _effective_dtype(t, j)
        dominant[dtype] = dominant.get(dtype, 0) + t.n_params
    base_dtype = max(
        dominant,
        key=lambda d: (
            dominant[d],
            -(CANDIDATE_DTYPES.index(d) if d in CANDIDATE_DTYPES else -1),
            -DTYPE_BPW[d],
        ),
    )
    argv += ["<input.gguf>", "<output.gguf>", base_dtype]
    return argv


# --- Decode roof -----------------------------------------------------------------------

_LAYER_RE = re.compile(r"^blk\.(\d+)\.")


def _model_geometry(tensors: tuple[TensorInput, ...]) -> dict[str, Any]:
    layers = {int(m.group(1)) for t in tensors if (m := _LAYER_RE.match(t.name))}
    n_embd = vocab = None
    for t in tensors:
        if t.tensor_class in ("token_embd", "output") and len(t.shape) == 2:
            n_embd, vocab = t.shape
            break
    moe = any(t.tensor_class == "router" or _MOE_EXPERT_RE.search(t.name) for t in tensors)
    return {"n_layers": len(layers) or None, "n_embd": n_embd, "vocab": vocab, "moe": moe}


def build_model_spec(
    parsed: ParsedSpec,
    indices: list[int],
) -> rc.ModelSpec:
    """Derive the roofline ModelSpec from tensor geometry plus optional ``model`` overrides.

    ``total_params_b`` and ``quant_gib`` always come from the planned tensors.
    A dense model's ``active_params_b`` equals its total; an MoE spec must supply
    ``model.active_params_b`` because per-token expert routing is not recoverable
    from tensor shapes alone. Geometry the spec does not provide defaults to a
    single KV head of dim 64 and full attention, so supply ``n_kv_heads``,
    ``head_dim`` and ``full_attn_frac`` for an exact KV roof.
    """
    tensors = parsed.tensors
    overrides = dict(parsed.model or {})
    geo = _model_geometry(tensors)
    total_params = sum(t.n_params for t in tensors)
    output_bytes = sum(
        dtype_nbytes(t.n_params, _effective_dtype(t, j))
        for t, j in zip(tensors, indices) if t.tensor_class == "output"
    )
    active_raw = overrides.pop("active_params_b", None)
    if active_raw is None:
        if geo["moe"]:
            raise QuantPlanError(
                ERROR_INVALID_SPEC,
                "model.active_params_b is required for MoE specs to estimate the decode roof (or set device: null)",
            )
        active = total_params / 1e9
    else:
        active = _positive_float(active_raw, "model.active_params_b")
    n_embd_raw = overrides.pop("n_embd", None)
    n_embd = _positive_int(n_embd_raw, "model.n_embd") if n_embd_raw is not None else geo["n_embd"]
    vocab_raw = overrides.pop("vocab", None)
    vocab = _positive_int(vocab_raw, "model.vocab") if vocab_raw is not None else geo["vocab"]
    if n_embd is None or vocab is None:
        raise QuantPlanError(
            ERROR_INVALID_SPEC,
            "model.n_embd and model.vocab are required when the spec has no 2-D token_embd/output tensor",
        )
    lm_head_gib_raw = overrides.pop("lm_head_gib_estimate", None)
    lm_head_gib = (
        _non_negative_float(lm_head_gib_raw, "model.lm_head_gib_estimate")
        if lm_head_gib_raw is not None
        else output_bytes / GIB
    )
    n_layers_raw = overrides.pop("n_layers", None)
    n_layers = (
        _positive_int(n_layers_raw, "model.n_layers")
        if n_layers_raw is not None
        else (geo["n_layers"] if geo["n_layers"] is not None else 1)
    )
    full_attn_frac_raw = overrides.pop("full_attn_frac", None)
    full_attn_frac = (
        _positive_float(full_attn_frac_raw, "model.full_attn_frac")
        if full_attn_frac_raw is not None
        else 1.0
    )
    n_kv_heads_raw = overrides.pop("n_kv_heads", None)
    n_kv_heads = _positive_int(n_kv_heads_raw, "model.n_kv_heads") if n_kv_heads_raw is not None else 1
    head_dim_raw = overrides.pop("head_dim", None)
    head_dim = _positive_int(head_dim_raw, "model.head_dim") if head_dim_raw is not None else 64
    swa_window_raw = overrides.pop("swa_window", None)
    swa_window = _positive_int(swa_window_raw, "model.swa_window") if swa_window_raw is not None else None
    act_mb_raw = overrides.pop("act_mb_per_token", None)
    act_mb_per_token = _non_negative_float(act_mb_raw, "model.act_mb_per_token") if act_mb_raw is not None else 0.0
    measured_tg_raw = overrides.pop("measured_tg_tps", None)
    measured_tg_tps = (
        _non_negative_float(measured_tg_raw, "model.measured_tg_tps")
        if measured_tg_raw is not None
        else None
    )
    raw: dict[str, Any] = {
        "id": overrides.pop("id", None) or "quant_plan",
        "name": overrides.pop("name", None) or "quant_plan",
        "arch": overrides.pop("arch", None) or "unknown",
        "total_params_b": total_params / 1e9,
        "active_params_b": active,
        "quant_gib": sum(dtype_nbytes(t.n_params, _effective_dtype(t, j)) for t, j in zip(tensors, indices)) / GIB,
        "n_layers": n_layers,
        "full_attn_frac": full_attn_frac,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "swa_window": swa_window,
        "n_embd": n_embd,
        "vocab": vocab,
        "act_mb_per_token": act_mb_per_token,
        "lm_head_gib_estimate": lm_head_gib,
        "measured_tg_tps": measured_tg_tps,
        "measured_source": overrides.pop("measured_source", None) or "",
    }
    try:
        return rc.parse_model_spec(raw)
    except rc.RoofModelError as exc:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"invalid model block: {exc}") from exc


def estimate_decode_roof(
    device: Any,
    model: rc.ModelSpec,
    *,
    baseline_bytes: int,
    plan_bytes: int,
    plan_kld: float,
) -> dict[str, Any]:
    """Coupled W/K/A decode roof for the source and planned sizes on one device anchor."""
    try:
        if isinstance(device, dict):
            anchor = rc.parse_device_anchor(device)
        else:
            anchor = rc.load_device_anchors(required_ids=(str(device),))[str(device)]
        base = rc.evaluate_roof(anchor, replace(model, quant_gib=baseline_bytes / GIB), ROOF_CFG, track="lossless")
        plan_track = "kld_gated" if plan_kld > 0.0 else "lossless"
        plan = rc.evaluate_roof(anchor, replace(model, quant_gib=plan_bytes / GIB), ROOF_CFG, track=plan_track)
    except rc.RoofModelError as exc:
        raise QuantPlanError(ERROR_ROOF, f"decode roof unavailable: {exc}") from exc
    base_tps = float(base["coupled_roof_tps"])
    plan_tps = float(plan["coupled_roof_tps"])
    return {
        "device": anchor.id,
        "device_label": anchor.label,
        "bw_gbs": anchor.bw_gbs,
        "ctx": int(base["ctx"]),
        "kv_type": str(base["kv_type"]),
        "plan_track": plan_track,
        "baseline_w_gb": base["w_gb"],
        "plan_w_gb": plan["w_gb"],
        "baseline_decode_tps": base["coupled_roof_tps"],
        "plan_decode_tps": plan["coupled_roof_tps"],
        "delta_tps": round(plan_tps - base_tps, 3),
        "speedup": round(plan_tps / base_tps, 4) if base_tps > 0 else None,
        "memory_bound": bool(plan["memory_bound"]),
    }


# --- Planner entry point --------------------------------------------------------------

def _class_summary(tensors: tuple[TensorInput, ...], indices: list[int]) -> list[dict[str, Any]]:
    by_class: dict[str, list[int]] = {}
    for i, t in enumerate(tensors):
        by_class.setdefault(t.tensor_class, []).append(i)
    out = []
    for cls in sorted(by_class):
        members = by_class[cls]
        dtypes = sorted({_effective_dtype(tensors[i], indices[i]) for i in members}, key=_dtype_sort_key)
        out.append({
            "class": cls,
            "floor": CLASS_FLOOR[cls],
            "dtypes": dtypes,
            "tensors": len(members),
            "n_params": sum(tensors[i].n_params for i in members),
            "plan_bytes": sum(dtype_nbytes(tensors[i].n_params, _effective_dtype(tensors[i], indices[i])) for i in members),
        })
    return out


def plan_quant(
    spec: Any,
    *,
    max_model_gib: float | None = None,
    target_bpw: float | None = None,
    quality_track: str | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Plan a mixed-precision quantization and return the JSON receipt.

    Raises QuantPlanError with code INVALID_SPEC, INFEASIBLE_BUDGET,
    QUALITY_TRACK_INFEASIBLE or ROOF_ERROR; never returns a partial plan.
    """
    parsed = parse_spec(
        spec, max_model_gib=max_model_gib, target_bpw=target_bpw, quality_track=quality_track, device=device,
    )
    tensors = parsed.tensors
    indices, steps = solve(tensors, parsed.budget.budget_bytes)
    plan_bytes, plan_kld = _plan_bytes_and_kld(tensors, indices)
    base_bytes, base_kld = _plan_bytes_and_kld(tensors, indices, use_current=True)
    total_params = sum(t.n_params for t in tensors)

    thresholds = rc.QUALITY_GATE_REGISTRY[parsed.quality_track]
    if not plan_kld <= thresholds.kld_max:  # NaN fails closed
        raise QuantPlanError(
            ERROR_QUALITY_INFEASIBLE,
            f"quality track {parsed.quality_track!r} needs estimated KLD <= {thresholds.kld_max} but the "
            f"minimum-KLD plan within {parsed.budget.budget_gib:.6f} GiB estimates {plan_kld:.6f}. "
            "Raise the budget or choose a track with a higher kld_max.",
        )

    flags = build_tensor_types(tensors, indices)
    uniform = best_uniform_plan(tensors, parsed.budget.budget_bytes)
    pareto = bool(plan_kld < uniform["estimated_kld"] and plan_bytes <= int(uniform["total_bytes"]))

    roof: dict[str, Any] | None = None
    model_info: dict[str, Any] | None = None
    if parsed.device is not None:
        model = build_model_spec(parsed, indices)
        roof = estimate_decode_roof(
            parsed.device, model, baseline_bytes=base_bytes, plan_bytes=plan_bytes, plan_kld=plan_kld,
        )
        model_info = {
            "id": model.id, "name": model.name, "arch": model.arch,
            "total_params_b": model.total_params_b, "active_params_b": model.active_params_b,
            "n_layers": model.n_layers, "n_embd": model.n_embd, "vocab": model.vocab,
            "n_kv_heads": model.n_kv_heads, "head_dim": model.head_dim, "full_attn_frac": model.full_attn_frac,
        }

    tensor_rows = []
    for t, j in zip(tensors, indices):
        dtype = _effective_dtype(t, j)
        tensor_rows.append({
            "name": t.name,
            "class": t.tensor_class,
            "n_params": t.n_params,
            "floor": t.floor,
            "from": t.current_dtype,
            "to": dtype,
            "source_below_floor": bool(DTYPE_BPW[t.current_dtype] < DTYPE_BPW[t.floor] and t.compressible),
            "sensitivity": round(t.raw_sensitivity, 6),
            "bytes_before": dtype_nbytes(t.n_params, t.current_dtype),
            "bytes_after": dtype_nbytes(t.n_params, dtype),
            "estimated_kld": round(t.weight * KLD_PRIOR[dtype], 8),
        })

    argv = build_quantize_argv(flags, tensors, indices)
    return {
        "schema": QUANT_PLANNER_SCHEMA,
        "kind": "quant_plan_receipt",
        "planner": PLANNER_ID,
        "quality_track": parsed.quality_track,
        "sensitivity_source": parsed.sensitivity_source,
        "model": model_info,
        "budget": {
            "max_model_gib": parsed.budget.max_model_gib,
            "target_bpw": parsed.budget.target_bpw,
            "budget_bytes": int(parsed.budget.budget_bytes),
            "budget_gib": round(parsed.budget.budget_gib, 6),
        },
        "plan": {
            "total_bytes": plan_bytes,
            "total_gib": round(plan_bytes / GIB, 6),
            "effective_bpw": round(plan_bytes * 8.0 / total_params, 4),
            "estimated_kld": round(plan_kld, 6),
            "within_budget": bool(plan_bytes <= parsed.budget.budget_bytes),
            "compression_ratio": round(base_bytes / plan_bytes, 4) if plan_bytes > 0 else None,
            "baseline": {
                "total_bytes": base_bytes,
                "total_gib": round(base_bytes / GIB, 6),
                "effective_bpw": round(base_bytes * 8.0 / total_params, 4),
                "estimated_kld": round(base_kld, 6),
            },
        },
        "quality_gate": {
            "kld_gate": {
                "verdict": "PASS",
                "kld_max": thresholds.kld_max,
                "estimated_kld": round(plan_kld, 6),
            },
            "registry": rc.evaluate_quality_gate(parsed.quality_track, kld=plan_kld, ppl_delta_pct=None, niah=None),
            "note": "kld_gate is a modelled estimate; ppl_delta_pct and niah must be measured before shipping",
        },
        "pareto": {
            "uniform_baseline": uniform,
            "dominates_uniform": pareto,
            "kld_reduction_vs_uniform_pct": (
                round(100.0 * (uniform["estimated_kld"] - plan_kld) / uniform["estimated_kld"], 3)
                if uniform["estimated_kld"] > 0 else None
            ),
        },
        "classes": _class_summary(tensors, indices),
        "tensor_types": flags,
        "quantize_argv": argv,
        "quantize_command": shlex.join(argv),
        "roof": roof,
        "tensors": tensor_rows,
        "solver": {
            "method": "greedy_marginal_kld_per_byte",
            "deterministic": True,
            "upgrade_steps": steps,
            "ladder": list(CANDIDATE_DTYPES),
        },
    }


def format_plan(receipt: dict[str, Any]) -> str:
    """Human-readable plan summary with the exact llama-quantize command."""
    plan = receipt["plan"]
    base = plan["baseline"]
    uniform = receipt["pareto"]["uniform_baseline"]
    gate = receipt["quality_gate"]["kld_gate"]
    lines = [
        f"QT-01 quant plan ({receipt['planner']}, {receipt['solver']['upgrade_steps']} upgrades, "
        f"quality track {receipt['quality_track']}, sensitivity {receipt['sensitivity_source']})",
        f"budget {receipt['budget']['budget_gib']:.4f} GiB -> plan {plan['total_gib']:.4f} GiB, "
        f"{plan['effective_bpw']:.3f} bpw, est KLD {plan['estimated_kld']:.5f} "
        f"(kld gate <= {gate['kld_max']}: {gate['verdict']}; ppl/niah unmeasured)",
        f"baseline {base['total_gib']:.4f} GiB ({base['effective_bpw']:.3f} bpw) -> {plan['compression_ratio']:.2f}x smaller",
        f"uniform {uniform['dtype']} baseline: {uniform['total_gib']:.4f} GiB, est KLD {uniform['estimated_kld']:.5f} "
        f"(fits budget: {uniform['fits_budget']}); mixed plan dominates: {receipt['pareto']['dominates_uniform']}",
    ]
    roof = receipt.get("roof")
    if roof:
        lines.append(
            f"decode roof on {roof['device_label']}: {roof['baseline_decode_tps']:.2f} -> {roof['plan_decode_tps']:.2f} t/s "
            f"({roof['delta_tps']:+.2f}, {roof['speedup']:.2f}x) at ctx {roof['ctx']}, {roof['kv_type']} KV"
        )
    lines.append("per class:")
    for cls in receipt["classes"]:
        lines.append(
            f"  {cls['class']:<10} floor {cls['floor']:<6} -> {', '.join(cls['dtypes']):<24} "
            f"{cls['tensors']:>4} tensors {cls['plan_bytes'] / GIB:.4f} GiB"
        )
    lines.append("llama-quantize command:")
    lines.append("  " + receipt["quantize_command"])
    return "\n".join(lines)


_FEED_MOE_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps(?:\.\d+)?\.weight$")


def apply_feed_layer_sensitivities(
    tensors: Sequence[TensorInput | Mapping[str, Any]],
    layer_routers: Mapping[int, Sequence[Sequence[float]]],
    *,
    top_k: int = 2,
    samples_per_expert: int = 4,
) -> list[TensorInput | dict[str, Any]]:
    """Assign normalized corpus-free FEED router-boundary sensitivities to MoE FFN tensors."""
    if not layer_routers:
        return [t if isinstance(t, TensorInput) else dict(t) for t in tensors]
    import feed_moe_calibrator  # noqa: E402

    raw_sens: dict[int, float] = {}
    for il, router_w in sorted(layer_routers.items()):
        cal = feed_moe_calibrator.generate_feed_calibration(
            router_w,
            top_k=top_k,
            samples_per_expert=samples_per_expert,
        )
        raw_sens[int(il)] = float(cal["feed_sensitivity"])
    mean_sens = sum(raw_sens.values()) / float(len(raw_sens)) if raw_sens else 1.0
    norm_factor = mean_sens if mean_sens > 0.0 else 1.0
    norm_sens = {il: val / norm_factor for il, val in raw_sens.items()}

    out: list[TensorInput | dict[str, Any]] = []
    for t in tensors:
        name = t.name if isinstance(t, TensorInput) else str(t.get("name") or "")
        m = _FEED_MOE_TENSOR_RE.match(name)
        if m is not None and int(m.group(1)) in norm_sens:
            s_val = round(norm_sens[int(m.group(1))], 6)
            if isinstance(t, TensorInput):
                out.append(replace(t, raw_sensitivity=s_val, sensitivity=s_val))
            else:
                updated = dict(t)
                updated["sensitivity"] = s_val
                out.append(updated)
        else:
            out.append(t if isinstance(t, TensorInput) else dict(t))
    return out


def spec_from_gguf(
    path: Path | str,
    *,
    quality_track: str = "default",
    model: dict[str, Any] | None = None,
    device: Any = DEFAULT_DEVICE_ID,
) -> dict[str, Any]:
    """Build a planner spec from a GGUF header without loading weights."""
    p = Path(path)
    meta, gguf_tensors = rc.read_gguf_header_and_tensors(p)
    if not gguf_tensors:
        raise QuantPlanError(ERROR_INVALID_SPEC, f"{p}: no GGUF tensor descriptors readable")
    names_by_type = {tid: name for name, tid in DTYPE_GGML_TYPE.items()}
    tensors = []
    for t in gguf_tensors:
        tid = int(t["type"])
        if tid not in names_by_type:
            raise QuantPlanError(
                ERROR_INVALID_SPEC, f"{p}: tensor {t['name']!r} uses unsupported ggml type {tid}",
            )
        tensors.append({
            "name": str(t["name"]),
            "shape": [int(d) for d in t["dims"]],
            "dtype": names_by_type[tid],
        })
    model_block = dict(model or {})
    model_block.setdefault("arch", str(meta.get("general.architecture") or "unknown"))
    return {
        "schema": QUANT_PLANNER_SCHEMA,
        "quality_track": quality_track,
        "device": device,
        "model": model_block,
        "tensors": tensors,
    }


def _error_payload(exc: QuantPlanError) -> dict[str, Any]:
    return {
        "schema": QUANT_PLANNER_SCHEMA,
        "kind": "quant_plan_error",
        "ok": False,
        "error": {"code": exc.code, "message": exc.message},
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python3 -m tools.sandrune.quant_planner --spec spec.json --max-gib 8 [--json]``."""
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.quant_planner",
        description="QT-01 automatic mixed-precision quant planner (fail-closed).",
    )
    parser.add_argument("--spec", required=True, help="path to a sandrune.quant_planner_qt01.v1 JSON spec")
    parser.add_argument("--max-gib", type=float, default=None, help="max_model_gib budget (overrides spec.budget)")
    parser.add_argument("--target-bpw", type=float, default=None, help="target bits-per-weight budget (overrides spec.budget)")
    parser.add_argument("--quality-track", default=None, help="QUALITY_GATE_REGISTRY track (overrides spec)")
    parser.add_argument("--device", default=None, help="roof_device_anchors id (overrides spec.device)")
    parser.add_argument("--multiloop-calib-k", type=int, default=None, help="include balanced multi-loop calibration schedule for k=1..K")
    parser.add_argument("--calib-windows", type=int, default=576, help="total calibration windows for --multiloop-calib-k (default: 576)")
    parser.add_argument("--calib-seq-len", type=int, default=1024, help="window sequence length for --multiloop-calib-k (default: 1024)")
    parser.add_argument("--json", action="store_true", help="print the JSON receipt instead of the summary")
    parser.add_argument("--out", default=None, help="also write the JSON receipt to this path (atomic)")
    args = parser.parse_args(argv)
    try:
        receipt = plan_quant(
            load_spec(args.spec),
            max_model_gib=args.max_gib,
            target_bpw=args.target_bpw,
            quality_track=args.quality_track,
            device=args.device,
        )
        if args.multiloop_calib_k is not None:
            receipt["calibration_schedule"] = build_multiloop_calibration_schedule(
                k_max=args.multiloop_calib_k,
                total_windows=args.calib_windows,
                seq_len=args.calib_seq_len,
            )
        output_json = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) if args.json else None
        if args.out:
            try:
                atomic_write_json(Path(args.out), receipt)
            except (OSError, ValueError) as exc:
                raise QuantPlanError(ERROR_INVALID_SPEC, f"cannot write receipt {args.out}: {exc}") from exc
    except QuantPlanError as exc:
        if args.json:
            print(json.dumps(_error_payload(exc), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"ERROR [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1
    except ValueError as exc:
        err = QuantPlanError(ERROR_INVALID_SPEC, f"cannot serialize receipt: {exc}")
        if args.json:
            print(json.dumps(_error_payload(err), indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"ERROR [{err.code}]: {err.message}", file=sys.stderr)
        return 1
    if args.json:
        assert output_json is not None
        print(output_json)
    else:
        print(format_plan(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
