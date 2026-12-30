#!/usr/bin/env python3
"""QT-01 automatic mixed-precision quant planner for SandRunes.

Deterministic, fail-closed planner that turns a tensor-level model description
plus a size budget into exact ``llama-quantize --tensor-type <regex>=<dtype>``
flags, a predicted size/bits-per-weight, and a decode roof delta.
Pure standard library; no third-party deps.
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

try:
    from . import planner_base as _pb
except ImportError:
    import planner_base as _pb  # type: ignore[no-redef]
import roofline_ceiling as rc  # noqa: E402

atomic_write_json = _pb.atomic_write_json

QUANT_PLANNER_SCHEMA = "sandrune.quant_planner_qt01.v1"
SLIMQ_ADVISORY_SCHEMA = "sandrune.slimq_tied_embd_advisory.v1"
SLIMQ_LARGE_VOCAB_THRESHOLD = 200_000
PLANNER_ID = "qt01_greedy_marginal_kld_per_byte_v1"
GIB = rc.GIB
DEFAULT_DEVICE_ID = "m1pro_hk_0x6f"
ROOF_CFG: dict[str, Any] = {"ctx": 8192, "kv_type": "f16", "w_scale": 1.0}

ERROR_INVALID_SPEC = "INVALID_SPEC"
ERROR_INFEASIBLE_BUDGET = "INFEASIBLE_BUDGET"
ERROR_QUALITY_INFEASIBLE = "QUALITY_TRACK_INFEASIBLE"
ERROR_ROOF = "ROOF_ERROR"

DTYPE_GGML_TYPE: dict[str, int] = dict(_pb.load_planner_catalog("quant_planner.dtype_ggml_type"))
DTYPE_BPW: dict[str, float] = {
    name: _pb.GGML_TYPE_SPEC[tid][1] * 8.0 / _pb.GGML_TYPE_SPEC[tid][0]
    for name, tid in DTYPE_GGML_TYPE.items()
}
KLD_PRIOR: dict[str, float] = dict(_pb.load_planner_catalog("quant_planner.kld_prior"))

CANDIDATE_DTYPES: tuple[str, ...] = (
    "iq2_xs", "iq3_xxs", "q3_k", "iq4_nl", "q4_k", "q5_k", "q6_k", "q8_0", "f16",
)

CLASS_FLOOR: dict[str, str] = dict(_pb.load_planner_catalog("quant_planner.class_floor"))
CLASS_PRIOR: dict[str, float] = dict(_pb.load_planner_catalog("quant_planner.class_prior"))
_CLASS_PATTERNS: tuple[tuple[str, str], ...] = tuple(
    (cls, pat) for cls, pat in _pb.load_planner_catalog("quant_planner.class_patterns")
)
_CLASS_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (cls, re.compile(pat)) for cls, pat in _CLASS_PATTERNS
)
_TENSOR_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_MOE_EXPERT_RE = re.compile(r"(?:^|\.)ffn_(?:gate|up|down|gate_up)(?:_exps|\.\d+)\.weight$")
_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_FEED_MOE_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps(?:\.\d+)?\.weight$")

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


def _inv(message: str) -> QuantPlanError:
    return QuantPlanError(ERROR_INVALID_SPEC, message)


def _finite_float(value: Any, where: str, *, min_value: float | None = None, positive: bool = False) -> float:
    try:
        return _pb.require_finite_float(
            value, where, min_value=min_value, positive=positive, error_cls=ValueError,
        )
    except (ValueError, OverflowError) as exc:
        raise _inv(f"{where} must be a valid finite number (got {value!r}): {exc}") from exc


def _positive_float(value: Any, where: str) -> float:
    return _finite_float(value, where, positive=True)


def _non_negative_float(value: Any, where: str) -> float:
    return _finite_float(value, where, min_value=0.0)


def _positive_int(value: Any, where: str) -> int:
    try:
        return _pb.require_int(value, where, min_value=1, error_cls=ValueError)
    except ValueError as exc:
        raise _inv(f"{where} must be a positive integer (got {value!r})") from exc


def _require_dict(value: Any, where: str, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _inv(f"{where} must be a JSON object (got {type(value).__name__})")
    unknown = sorted(str(k) for k in value if k not in allowed)
    if unknown:
        raise _inv(f"{where} has unknown key(s): {', '.join(unknown)}")
    return value


def _reject_json_constant(token: str) -> Any:
    raise _inv(f"non-finite JSON constant {token!r} is not allowed")


def dtype_nbytes(n_params: int, dtype: str) -> int:
    """Exact GGUF tensor byte count for ``n_params`` elements in ``dtype``."""
    try:
        blk_el, blk_bytes = _pb.GGML_TYPE_SPEC[DTYPE_GGML_TYPE[dtype]]
    except KeyError as exc:
        raise _inv(f"unknown dtype {dtype!r}") from exc
    return ((n_params + blk_el - 1) // blk_el) * blk_bytes


def classify_tensor(name: str) -> str:
    """Map a GGUF tensor name to its protection class."""
    for cls, rx in _CLASS_RES:
        if rx.search(name):
            return cls
    return "other"


def _ceiling_index(current_dtype: str) -> int | None:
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
    where = f"tensors[{idx}]"
    _require_dict(raw, where, _TENSOR_KEYS)
    name = raw.get("name")
    if not isinstance(name, str) or not _TENSOR_NAME_RE.match(name):
        raise _inv(f"{where}.name must match {_TENSOR_NAME_RE.pattern!r} (got {name!r})")
    shape_raw = raw.get("shape")
    n_params_raw = raw.get("n_params")
    shape: tuple[int, ...] = ()
    n_params = 0
    if shape_raw is not None:
        if not isinstance(shape_raw, list) or not shape_raw:
            raise _inv(f"{where}.shape must be a non-empty list of positive integers")
        shape = tuple(_positive_int(d, f"{where}.shape[{k}]") for k, d in enumerate(shape_raw))
        n_params = math.prod(shape)
    if n_params_raw is not None:
        explicit = _positive_int(n_params_raw, f"{where}.n_params")
        if n_params and explicit != n_params:
            raise _inv(f"{where}.n_params ({explicit}) disagrees with prod(shape) ({n_params})")
        n_params = explicit
    if n_params <= 0:
        raise _inv(f"{where} needs a shape or n_params")
    dtype = raw.get("dtype")
    if not isinstance(dtype, str) or dtype not in DTYPE_GGML_TYPE:
        raise _inv(f"{where}.dtype must be one of {', '.join(sorted(DTYPE_GGML_TYPE))} (got {dtype!r})")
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
        raise _inv(f"total_windows ({valid_total}) must be a positive multiple of k_max ({valid_k})")
    r_gen = _non_negative_float(general_ratio, "general_ratio")
    r_chat = _non_negative_float(chat_ratio, "chat_ratio")
    r_onp = _non_negative_float(on_policy_ratio, "on_policy_ratio")
    r_sum = r_gen + r_chat + r_onp
    if abs(r_sum - 1.0) > 1e-6:
        raise _inv(f"domain ratios must sum to 1.0 (got {r_sum:.8f})")
    w_per_loop = valid_total // valid_k
    gen_per_loop = int(round(w_per_loop * r_gen))
    chat_per_loop = int(round(w_per_loop * r_chat))
    onp_per_loop = w_per_loop - gen_per_loop - chat_per_loop
    if onp_per_loop < 0:
        raise _inv(f"domain rounding produced negative on_policy_replies windows for w_per_loop={w_per_loop}")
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
        "domain_mix": {"general_text": round(r_gen, 6), "chat": round(r_chat, 6), "on_policy_replies": round(r_onp, 6)},
        "loops": loops,
    }


def _parse_sensitivity_table(raw: Any, known_names: frozenset[str]) -> dict[str, float]:
    block = _require_dict(raw, "sensitivity", _SENSITIVITY_KEYS)
    fmt = block.get("format")
    if fmt not in ("imatrix", "kld"):
        raise _inv(f"sensitivity.format must be 'imatrix' or 'kld' (got {fmt!r})")
    per_loop_raw = block.get("per_loop_entries")
    entries = block.get("entries")
    if per_loop_raw is not None and entries is not None:
        raise _inv("sensitivity must specify either 'entries' or 'per_loop_entries', not both")
    if per_loop_raw is not None:
        if not isinstance(per_loop_raw, dict) or not per_loop_raw:
            raise _inv("sensitivity.per_loop_entries must be a non-empty object")
        loop_k_raw = block.get("loop_k_max")
        expected_k = _positive_int(loop_k_raw, "sensitivity.loop_k_max") if loop_k_raw is not None else len(per_loop_raw)
        expected_keys = [str(k) for k in range(1, expected_k + 1)]
        if sorted(per_loop_raw.keys()) != sorted(expected_keys):
            raise _inv(
                f"sensitivity.per_loop_entries must cover exactly loops 1..{expected_k} (got {sorted(per_loop_raw.keys())})"
            )
        ref_names: frozenset[str] | None = None
        sums: dict[str, float] = {}
        for lk in expected_keys:
            lmap = per_loop_raw[lk]
            if not isinstance(lmap, dict) or not lmap:
                raise _inv(f"sensitivity.per_loop_entries[{lk!r}] must be a non-empty object")
            cur_names = frozenset(lmap.keys())
            if ref_names is None:
                ref_names = cur_names
            elif cur_names != ref_names:
                raise _inv(f"sensitivity.per_loop_entries[{lk!r}] must cover the exact same tensors across every loop")
            for name, value in lmap.items():
                where = f"sensitivity.per_loop_entries[{lk!r}][{name!r}]"
                if not isinstance(name, str) or name not in known_names:
                    raise _inv(f"{where} names a tensor that is not in the spec")
                sums[name] = sums.get(name, 0.0) + _non_negative_float(value, where)
        return {name: total / float(expected_k) for name, total in sums.items()}
    out: dict[str, float] = {}
    if isinstance(entries, dict):
        for name, value in entries.items():
            where = f"sensitivity.entries[{name!r}]"
            if not isinstance(name, str) or name not in known_names:
                raise _inv(f"{where} names a tensor that is not in the spec")
            out[name] = _non_negative_float(value, where)
    elif isinstance(entries, list):
        for k, entry in enumerate(entries):
            where = f"sensitivity.entries[{k}]"
            if not isinstance(entry, dict) or set(entry) != {"name", "counts"}:
                raise _inv(f"{where} must be an object with exactly 'name' and 'counts'")
            name = entry["name"]
            if not isinstance(name, str) or name not in known_names:
                raise _inv(f"{where}.name is not a tensor in the spec")
            counts = entry["counts"]
            if not isinstance(counts, list) or not counts:
                raise _inv(f"{where}.counts must be a non-empty list of numbers")
            total = sum(_non_negative_float(c, f"{where}.counts[{ci}]") for ci, c in enumerate(counts))
            if name in out:
                raise _inv(f"{where} duplicates tensor {name!r}")
            out[name] = total / len(counts)
    else:
        raise _inv("sensitivity.entries must be an object or a list")
    return out


def _parse_budget(spec: dict[str, Any], max_model_gib: Any, target_bpw: Any) -> tuple[float | None, float | None]:
    block = _require_dict(spec.get("budget") if spec.get("budget") is not None else {}, "budget", _BUDGET_KEYS)
    gib = max_model_gib if max_model_gib is not None else block.get("max_model_gib")
    bpw = target_bpw if target_bpw is not None else block.get("target_bpw")
    if gib is None and bpw is None:
        raise _inv("no size budget: set budget.max_model_gib or budget.target_bpw (or --max-gib / --target-bpw)")
    return (
        _positive_float(gib, "max_model_gib") if gib is not None else None,
        _positive_float(bpw, "target_bpw") if bpw is not None else None,
    )


def parse_spec(
    spec: Any,
    *,
    max_model_gib: float | None = None,
    target_bpw: float | None = None,
    quality_track: str | None = None,
    device: Any = None,
) -> ParsedSpec:
    """Validate a spec object into a ParsedSpec, raising QuantPlanError on any defect."""
    _require_dict(spec, "spec", _SPEC_KEYS)
    if spec.get("schema") != QUANT_PLANNER_SCHEMA:
        raise _inv(f"spec.schema must be {QUANT_PLANNER_SCHEMA!r} (got {spec.get('schema')!r})")
    raw_tensors = spec.get("tensors")
    if not isinstance(raw_tensors, list) or not raw_tensors:
        raise _inv("spec.tensors must be a non-empty list")
    track = quality_track if quality_track is not None else spec.get("quality_track", "default")
    if not isinstance(track, str) or track not in rc.QUALITY_GATE_REGISTRY:
        raise _inv(f"unknown quality_track {track!r} (registered: {', '.join(sorted(rc.QUALITY_GATE_REGISTRY))})")
    model = _require_dict(spec["model"], "model", _MODEL_KEYS) if spec.get("model") is not None else None
    dev = device if device is not None else spec.get("device", DEFAULT_DEVICE_ID)
    if dev is not None and not isinstance(dev, (str, dict)):
        raise _inv(f"spec.device must be an anchor id, an anchor object, or null (got {dev!r})")

    parsed = [_parse_tensor(raw, i) for i, raw in enumerate(raw_tensors)]
    names = [p[0] for p in parsed]
    duplicates = sorted(n for n, c in Counter(names).items() if c > 1)
    if duplicates:
        raise _inv(f"duplicate tensor name(s): {', '.join(duplicates[:10])}")
    table: dict[str, float] = {}
    sens_source = "architectural_priors"
    if spec.get("sensitivity") is not None:
        table = _parse_sensitivity_table(spec["sensitivity"], frozenset(names))
        sens_source = f"table:{spec['sensitivity'].get('format')}"

    tensors: list[TensorInput] = []
    for name, current_dtype, n_params, shape, inline in parsed:
        cls = classify_tensor(name)
        floor = CLASS_FLOOR[cls]
        lo = CANDIDATE_DTYPES.index(floor)
        hi = _ceiling_index(current_dtype)
        pinned_dtype: str | None = None
        if hi is None:
            lo = hi = 0
            pinned_dtype = current_dtype
        else:
            lo = min(lo, hi)
        if inline is not None:
            if name in table:
                raise _inv(f"tensor {name!r} sets sensitivity both inline and in the table")
            table[name] = _non_negative_float(inline, f"tensor {name!r} sensitivity")
        tensors.append(TensorInput(
            name=name, tensor_class=cls, shape=shape, n_params=n_params, current_dtype=current_dtype,
            lo_idx=lo, hi_idx=hi, floor=floor, raw_sensitivity=0.0, sensitivity=0.0, weight=0.0,
            pinned_dtype=pinned_dtype,
        ))

    compressible = [t for t in tensors if t.compressible]
    if not compressible:
        raise _inv("spec must include at least one compressible tensor")
    if table:
        missing = sorted(t.name for t in compressible if t.name not in table)
        if missing:
            raise _inv(f"sensitivity table must cover every compressible tensor; missing: {', '.join(missing[:10])}")
    raw_sens = {t.name: table.get(t.name, CLASS_PRIOR[t.tensor_class]) for t in compressible}
    mass = sum(t.n_params for t in compressible)
    mean = sum(t.n_params * raw_sens[t.name] for t in compressible) / mass if mass > 0 else 0.0
    if not mean > 0.0:
        raise _inv("sensitivity weights must not all be zero")

    weighted = tuple(
        replace(t, raw_sensitivity=raw_sens[t.name], sensitivity=raw_sens[t.name] / mean,
                weight=(t.n_params / mass) * (raw_sens[t.name] / mean))
        if t.compressible else t
        for t in tensors
    )
    gib, bpw = _parse_budget(spec, max_model_gib, target_bpw)
    total_params = sum(t.n_params for t in weighted)
    limits = ([gib * GIB] if gib is not None else []) + ([bpw * total_params / 8.0] if bpw is not None else [])
    return ParsedSpec(
        tensors=weighted, budget=Budget(max_model_gib=gib, target_bpw=bpw, budget_bytes=min(limits)),
        quality_track=track, device=dev, model=model, sensitivity_source=sens_source,
    )


def load_spec(path: Path | str) -> dict[str, Any]:
    """Read a spec JSON file, failing closed on I/O or decode errors."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except FileNotFoundError as exc:
        raise _inv(f"spec file not found: {p}") from exc
    except OSError as exc:
        raise _inv(f"cannot read spec {p}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise _inv(f"spec {p} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise _inv(f"spec {p} must contain a JSON object")
    return raw


def _step_key(gain: float, cost: int) -> float:
    return -gain / cost if cost > 0 else -math.inf


def solve(tensors: tuple[TensorInput, ...], budget_bytes: float) -> tuple[list[int], int]:
    """Greedy marginal-KLD-per-byte solver; returns ladder indices and upgrade count."""
    cur = [t.lo_idx for t in tensors]
    total = sum(dtype_nbytes(t.n_params, _effective_dtype(t, cur[i])) for i, t in enumerate(tensors))
    if total > budget_bytes:
        floor_gib = total / GIB
        budget_gib = budget_bytes / GIB
        floors = ", ".join(f"{cls}>={dt}" for cls, dt in sorted(CLASS_FLOOR.items()))
        raise QuantPlanError(
            ERROR_INFEASIBLE_BUDGET,
            f"budget {budget_gib:.6f} GiB is infeasible: the minimum-floor plan needs {floor_gib:.6f} GiB "
            f"(over by {floor_gib - budget_gib:.6f} GiB). Protection floors: {floors}. "
            "Raise the budget; protection floors are architectural and not budget-negotiable.",
        )

    heap: list[tuple[float, str, int, int]] = []

    def push(i: int) -> None:
        t = tensors[i]
        j = cur[i]
        if t.pinned_dtype is not None or j >= t.hi_idx:
            return
        cost = dtype_nbytes(t.n_params, CANDIDATE_DTYPES[j + 1]) - dtype_nbytes(t.n_params, CANDIDATE_DTYPES[j])
        gain = t.weight * (KLD_PRIOR[CANDIDATE_DTYPES[j]] - KLD_PRIOR[CANDIDATE_DTYPES[j + 1]])
        if gain > 0.0:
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


def _plan_bytes_and_kld(
    tensors: tuple[TensorInput, ...], indices: list[int], *, use_current: bool = False
) -> tuple[int, float]:
    total = 0
    kld = 0.0
    for t, j in zip(tensors, indices):
        dt = t.current_dtype if use_current else _effective_dtype(t, j)
        total += dtype_nbytes(t.n_params, dt)
        if t.compressible:
            kld += t.weight * KLD_PRIOR[dt]
    return total, kld


def best_uniform_plan(tensors: tuple[TensorInput, ...], budget_bytes: float) -> dict[str, Any]:
    """The highest-bpw uniform dtype whose plan (floors respected) fits the budget."""
    chosen: dict[str, Any] | None = None
    for dtype in CANDIDATE_DTYPES:
        didx = CANDIDATE_DTYPES.index(dtype)
        indices = [min(max(didx, t.lo_idx), t.hi_idx) for t in tensors]
        total, kld = _plan_bytes_and_kld(tensors, indices)
        if chosen is None or total <= budget_bytes:
            chosen = {"dtype": dtype, "total_bytes": total, "estimated_kld": kld, "fits_budget": total <= budget_bytes}
    assert chosen is not None
    chosen["total_gib"] = chosen["total_bytes"] / GIB
    chosen["effective_bpw"] = chosen["total_bytes"] * 8.0 / sum(t.n_params for t in tensors)
    return chosen


def _template(name: str) -> str:
    return re.sub(r"\d+", r"\\d+", re.escape(name))


def _tokenize_template(tmpl: str) -> tuple[str, ...]:
    tokens: list[str] = []
    i, n = 0, len(tmpl)
    while i < n:
        if tmpl[i] == "\\" and tmpl.startswith(r"\d+", i):
            tokens.append(r"\d+")
            i += 3
        elif tmpl[i] == "\\" and i + 1 < n:
            tokens.append(tmpl[i:i + 2])
            i += 2
        else:
            tokens.append(tmpl[i])
            i += 1
    return tuple(tokens)


def _common_prefix(items: list[tuple[str, ...]]) -> tuple[str, ...]:
    prefix = list(items[0])
    for item in items[1:]:
        k = 0
        limit = min(len(prefix), len(item))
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
        tok = items[0][-1 - k]
        if any(it[-1 - k] != tok for it in items[1:]):
            break
        suffix.append(tok)
        k += 1
    suffix.reverse()
    return tuple(suffix)


def _merge_regex(group: list[str]) -> str | None:
    if len(group) == 1:
        core = group[0]
        try:
            re.compile("^" + core + "$")
        except re.error as exc:
            raise _inv(f"invalid regex template {core!r}: {exc}") from exc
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
        raise _inv(f"invalid emitted regex {pattern!r}: {exc}") from exc
    return {
        "regex": pattern,
        "dtype": dtype,
        "flag": pattern + "=" + dtype,
        "classes": sorted({tensors[i].tensor_class for i in members}),
        "tensors": sorted(tensors[i].name for i in members),
        "n_params": sum(tensors[i].n_params for i in members),
        "bytes": sum(dtype_nbytes(tensors[i].n_params, dtype) for i in members),
    }


def build_tensor_types(tensors: tuple[TensorInput, ...], indices: list[int]) -> list[dict[str, Any]]:
    """Coalesce planned dtypes into anchored, non-overlapping ``--tensor-type`` regexes."""
    by_dtype: dict[str, list[int]] = {}
    for i, j in enumerate(indices):
        by_dtype.setdefault(_effective_dtype(tensors[i], j), []).append(i)
    template_counts = Counter(_template(t.name) for t in tensors)
    flags: list[dict[str, Any]] = []
    for dtype in sorted(by_dtype, key=_dtype_sort_key):
        groups: dict[str, list[int]] = {}
        for i in sorted(by_dtype[dtype], key=lambda i: tensors[i].name):
            groups.setdefault(_template(tensors[i].name), []).append(i)
        full: list[tuple[str, list[int]]] = []
        for tmpl in sorted(groups):
            members = groups[tmpl]
            if len(members) == template_counts[tmpl]:
                full.append((tmpl, members))
            else:
                flags.extend(_flag_entry(re.escape(tensors[i].name), dtype, [i], tensors) for i in members)
        for core, tmpls in _coalesce_templates([tmpl for tmpl, _ in full]):
            members = [i for tmpl, group in full if tmpl in tmpls for i in group]
            flags.append(_flag_entry(core, dtype, members, tensors))
    return flags


def build_quantize_argv(flags: list[dict[str, Any]], tensors: tuple[TensorInput, ...], indices: list[int]) -> list[str]:
    """Exact ``llama-quantize`` argv; ``<input.gguf>``/``<output.gguf>`` are placeholders."""
    argv = ["llama-quantize"]
    for cls, option in (("token_embd", "--token-embedding-type"), ("output", "--output-tensor-type")):
        dtypes = sorted({_effective_dtype(t, j) for t, j in zip(tensors, indices) if t.tensor_class == cls})
        if len(dtypes) == 1:
            argv += [option, dtypes[0]]
    for flag in flags:
        argv += ["--tensor-type", flag["flag"]]
    dominant: dict[str, int] = {}
    for t, j in zip(tensors, indices):
        dt = _effective_dtype(t, j)
        dominant[dt] = dominant.get(dt, 0) + t.n_params
    base_dtype = max(
        dominant,
        key=lambda d: (dominant[d], -(CANDIDATE_DTYPES.index(d) if d in CANDIDATE_DTYPES else -1), -DTYPE_BPW[d]),
    )
    argv += ["<input.gguf>", "<output.gguf>", base_dtype]
    return argv


def _model_geometry(tensors: tuple[TensorInput, ...]) -> dict[str, Any]:
    layers = {int(m.group(1)) for t in tensors if (m := _LAYER_RE.match(t.name))}
    n_embd = vocab = None
    for t in tensors:
        if t.tensor_class in ("token_embd", "output") and len(t.shape) == 2:
            n_embd, vocab = t.shape
            break
    moe = any(t.tensor_class == "router" or _MOE_EXPERT_RE.search(t.name) for t in tensors)
    return {"n_layers": len(layers) or None, "n_embd": n_embd, "vocab": vocab, "moe": moe}


def build_model_spec(parsed: ParsedSpec, indices: list[int]) -> rc.ModelSpec:
    """Derive the roofline ModelSpec from tensor geometry plus optional ``model`` overrides."""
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
            raise _inv("model.active_params_b is required for MoE specs to estimate the decode roof (or set device: null)")
        active = total_params / 1e9
    else:
        active = _positive_float(active_raw, "model.active_params_b")

    def _opt(key: str, validator: Any, default: Any) -> Any:
        val = overrides.pop(key, None)
        return validator(val, f"model.{key}") if val is not None else default

    n_embd = _opt("n_embd", _positive_int, geo["n_embd"])
    vocab = _opt("vocab", _positive_int, geo["vocab"])
    if n_embd is None or vocab is None:
        raise _inv("model.n_embd and model.vocab are required when the spec has no 2-D token_embd/output tensor")

    raw: dict[str, Any] = {
        "id": overrides.pop("id", None) or "quant_plan",
        "name": overrides.pop("name", None) or "quant_plan",
        "arch": overrides.pop("arch", None) or "unknown",
        "total_params_b": total_params / 1e9,
        "active_params_b": active,
        "quant_gib": sum(dtype_nbytes(t.n_params, _effective_dtype(t, j)) for t, j in zip(tensors, indices)) / GIB,
        "n_layers": _opt("n_layers", _positive_int, geo["n_layers"] if geo["n_layers"] is not None else 1),
        "full_attn_frac": _opt("full_attn_frac", _positive_float, 1.0),
        "n_kv_heads": _opt("n_kv_heads", _positive_int, 1),
        "head_dim": _opt("head_dim", _positive_int, 64),
        "swa_window": _opt("swa_window", _positive_int, None),
        "n_embd": n_embd,
        "vocab": vocab,
        "act_mb_per_token": _opt("act_mb_per_token", _non_negative_float, 0.0),
        "lm_head_gib_estimate": _opt("lm_head_gib_estimate", _non_negative_float, output_bytes / GIB),
        "measured_tg_tps": _opt("measured_tg_tps", _non_negative_float, None),
        "measured_source": overrides.pop("measured_source", None) or "",
    }
    try:
        return rc.parse_model_spec(raw)
    except rc.RoofModelError as exc:
        raise _inv(f"invalid model block: {exc}") from exc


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
        anchor = (
            rc.parse_device_anchor(device)
            if isinstance(device, dict)
            else rc.load_device_anchors(required_ids=(str(device),))[str(device)]
        )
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


def _class_summary(tensors: tuple[TensorInput, ...], indices: list[int]) -> list[dict[str, Any]]:
    by_class: dict[str, list[int]] = {}
    for i, t in enumerate(tensors):
        by_class.setdefault(t.tensor_class, []).append(i)
    return [
        {
            "class": cls,
            "floor": CLASS_FLOOR[cls],
            "dtypes": sorted({_effective_dtype(tensors[i], indices[i]) for i in by_class[cls]}, key=_dtype_sort_key),
            "tensors": len(by_class[cls]),
            "n_params": sum(tensors[i].n_params for i in by_class[cls]),
            "plan_bytes": sum(
                dtype_nbytes(tensors[i].n_params, _effective_dtype(tensors[i], indices[i])) for i in by_class[cls]
            ),
        }
        for cls in sorted(by_class)
    ]


def advise_slimq_tied_embedding(
    *,
    vocab_size: int,
    n_embd: int,
    total_model_bytes: int | None = None,
    tied_embeddings: bool = True,
    current_dtype: str = "q6_k",
    target_dtype: str = "q4_k",
    bw_gbs: float | None = None,
    vocab_threshold: int = SLIMQ_LARGE_VOCAB_THRESHOLD,
) -> dict[str, Any]:
    """SLIM-Q (arxiv:2612.46551) large-vocab tied-embedding Q6_K -> Q4_K advisor.

    Quantifies exact GiB, percent GGUF, and per-token lm_head bandwidth savings
    for large-vocabulary models (vocab_size >= 200000, e.g. Qwen3.5/Qwen4 248K,
    Gemma 4 262K, SelfForge) while keeping input/output embeddings tied.
    """
    v_size = _positive_int(vocab_size, "vocab_size")
    embd = _positive_int(n_embd, "n_embd")
    v_thresh = _positive_int(vocab_threshold, "vocab_threshold")
    if not isinstance(tied_embeddings, bool):
        raise _inv(f"tied_embeddings must be a boolean (got {tied_embeddings!r})")
    if not isinstance(current_dtype, str) or current_dtype not in DTYPE_GGML_TYPE:
        raise _inv(f"current_dtype must be a known dtype (got {current_dtype!r})")
    if not isinstance(target_dtype, str) or target_dtype not in DTYPE_GGML_TYPE:
        raise _inv(f"target_dtype must be a known dtype (got {target_dtype!r})")

    cur_qk, _ = _pb.GGML_TYPE_SPEC[DTYPE_GGML_TYPE[current_dtype]]
    tgt_qk, _ = _pb.GGML_TYPE_SPEC[DTYPE_GGML_TYPE[target_dtype]]
    row_block_aligned = (embd % cur_qk == 0) and (embd % tgt_qk == 0)

    embd_params = embd * v_size
    current_bytes = dtype_nbytes(embd_params, current_dtype)
    target_bytes = dtype_nbytes(embd_params, target_dtype)

    tot_bytes: int | None = None
    if total_model_bytes is not None:
        tot_bytes = _positive_int(total_model_bytes, "total_model_bytes")
        if tot_bytes < current_bytes:
            raise _inv(
                f"total_model_bytes ({tot_bytes}) cannot be smaller than current embedding bytes ({current_bytes})"
            )

    bw: float | None = None
    if bw_gbs is not None:
        bw = _positive_float(bw_gbs, "bw_gbs")

    saved_bytes = max(0, current_bytes - target_bytes)
    saved_gib = saved_bytes / GIB
    embd_reduction_pct = (100.0 * saved_bytes / current_bytes) if current_bytes > 0 else 0.0
    gguf_reduction_pct = (100.0 * saved_bytes / tot_bytes) if tot_bytes is not None else None

    if not tied_embeddings:
        recommended = False
        reason = "untied_embeddings"
    elif v_size < v_thresh:
        recommended = False
        reason = "below_vocab_threshold"
    elif target_bytes >= current_bytes:
        recommended = False
        reason = "no_byte_savings"
    else:
        recommended = True
        reason = f"slimq_large_vocab_tied_{current_dtype}_to_{target_dtype}"

    bw_impact: dict[str, Any] = {
        "lm_head_read_mb_before": round(current_bytes / 1e6, 4),
        "lm_head_read_mb_after": round(target_bytes / 1e6, 4),
        "lm_head_read_saved_mb_per_tok": round(saved_bytes / 1e6, 4),
        "bw_gbs": bw,
        "lm_head_ms_before": round((current_bytes / 1e9) / bw * 1000.0, 4) if bw is not None else None,
        "lm_head_ms_after": round((target_bytes / 1e9) / bw * 1000.0, 4) if bw is not None else None,
        "lm_head_ms_saved_per_tok": round((saved_bytes / 1e9) / bw * 1000.0, 4) if bw is not None else None,
    }

    return {
        "schema": SLIMQ_ADVISORY_SCHEMA,
        "paper_ref": "arxiv:2612.46551",
        "recommended": recommended,
        "reason": reason,
        "vocab_size": v_size,
        "vocab_threshold": v_thresh,
        "n_embd": embd,
        "embd_params": embd_params,
        "tied_embeddings": tied_embeddings,
        "keep_tied": True,
        "untie_embeddings": False,
        "row_block_aligned": row_block_aligned,
        "current_dtype": current_dtype,
        "target_dtype": target_dtype,
        "current_bytes": current_bytes,
        "target_bytes": target_bytes,
        "saved_bytes": saved_bytes,
        "current_gib": round(current_bytes / GIB, 6),
        "target_gib": round(target_bytes / GIB, 6),
        "saved_gib": round(saved_gib, 6),
        "embd_reduction_pct": round(embd_reduction_pct, 4),
        "total_model_bytes": tot_bytes,
        "gguf_reduction_pct": round(gguf_reduction_pct, 4) if gguf_reduction_pct is not None else None,
        "bandwidth_impact": bw_impact,
        "quantize_flags": ["--token-embedding-type", target_dtype] if recommended else [],
    }


def _maybe_slimq_advisory(
    tensors: tuple[TensorInput, ...],
    indices: list[int],
    plan_bytes: int,
    roof: dict[str, Any] | None,
) -> dict[str, Any] | None:
    has_output = any(t.tensor_class == "output" for t in tensors)
    if has_output:
        return None
    for t, j in zip(tensors, indices):
        if t.tensor_class == "token_embd" and len(t.shape) == 2:
            n_embd, vocab = t.shape
            if vocab >= SLIMQ_LARGE_VOCAB_THRESHOLD:
                cur_dt = _effective_dtype(t, j)
                bw = float(roof["bw_gbs"]) if roof is not None and roof.get("bw_gbs") else None
                return advise_slimq_tied_embedding(
                    vocab_size=vocab,
                    n_embd=n_embd,
                    total_model_bytes=plan_bytes,
                    tied_embeddings=True,
                    current_dtype=cur_dt,
                    target_dtype="q4_k",
                    bw_gbs=bw,
                )
    return None


def plan_quant(
    spec: Any,
    *,
    max_model_gib: float | None = None,
    target_bpw: float | None = None,
    quality_track: str | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Plan a mixed-precision quantization and return the JSON receipt."""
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
            k: getattr(model, k)
            for k in (
                "id", "name", "arch", "total_params_b", "active_params_b",
                "n_layers", "n_embd", "vocab", "n_kv_heads", "head_dim", "full_attn_frac",
            )
        }

    tensor_rows = [
        {
            "name": t.name,
            "class": t.tensor_class,
            "n_params": t.n_params,
            "floor": t.floor,
            "from": t.current_dtype,
            "to": (dt := _effective_dtype(t, j)),
            "source_below_floor": bool(DTYPE_BPW[t.current_dtype] < DTYPE_BPW[t.floor] and t.compressible),
            "sensitivity": round(t.raw_sensitivity, 6),
            "bytes_before": dtype_nbytes(t.n_params, t.current_dtype),
            "bytes_after": dtype_nbytes(t.n_params, dt),
            "estimated_kld": round(t.weight * KLD_PRIOR[dt], 8),
        }
        for t, j in zip(tensors, indices)
    ]
    argv = build_quantize_argv(flags, tensors, indices)
    slimq_advisory = _maybe_slimq_advisory(tensors, indices, plan_bytes, roof)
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
            "kld_gate": {"verdict": "PASS", "kld_max": thresholds.kld_max, "estimated_kld": round(plan_kld, 6)},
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
        "slimq_advisory": slimq_advisory,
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
    plan, base = receipt["plan"], receipt["plan"]["baseline"]
    uniform, gate = receipt["pareto"]["uniform_baseline"], receipt["quality_gate"]["kld_gate"]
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
    slimq = receipt.get("slimq_advisory")
    if slimq and slimq.get("recommended"):
        gguf_pct = f" ({slimq['gguf_reduction_pct']:.2f}% GGUF)" if slimq.get("gguf_reduction_pct") is not None else ""
        lines.append(
            f"SLIM-Q tied-embd advisory (vocab {slimq['vocab_size']}): "
            f"{slimq['current_dtype']} -> {slimq['target_dtype']} saves {slimq['saved_gib']:.4f} GiB{gguf_pct} "
            f"and {slimq['bandwidth_impact']['lm_head_read_saved_mb_per_tok']:.2f} MB/tok (keep tied)"
        )
    lines.append("per class:")
    lines.extend(
        f"  {c['class']:<10} floor {c['floor']:<6} -> {', '.join(c['dtypes']):<24} "
        f"{c['tensors']:>4} tensors {c['plan_bytes'] / GIB:.4f} GiB"
        for c in receipt["classes"]
    )
    lines.extend(["llama-quantize command:", "  " + receipt["quantize_command"]])
    return "\n".join(lines)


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

    raw_sens = {
        int(il): float(feed_moe_calibrator.generate_feed_calibration(
            router_w, top_k=top_k, samples_per_expert=samples_per_expert,
        )["feed_sensitivity"])
        for il, router_w in sorted(layer_routers.items())
    }
    mean_sens = sum(raw_sens.values()) / float(len(raw_sens)) if raw_sens else 1.0
    norm_sens = {il: val / (mean_sens if mean_sens > 0.0 else 1.0) for il, val in raw_sens.items()}
    out: list[TensorInput | dict[str, Any]] = []
    for t in tensors:
        name = t.name if isinstance(t, TensorInput) else str(t.get("name") or "")
        m = _FEED_MOE_TENSOR_RE.match(name)
        if m is not None and int(m.group(1)) in norm_sens:
            s_val = round(norm_sens[int(m.group(1))], 6)
            out.append(replace(t, raw_sensitivity=s_val, sensitivity=s_val) if isinstance(t, TensorInput) else {**t, "sensitivity": s_val})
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
        raise _inv(f"{p}: no GGUF tensor descriptors readable")
    names_by_type = {tid: name for name, tid in DTYPE_GGML_TYPE.items()}
    tensors = []
    for t in gguf_tensors:
        tid = int(t["type"])
        if tid not in names_by_type:
            raise _inv(f"{p}: tensor {t['name']!r} uses unsupported ggml type {tid}")
        tensors.append({"name": str(t["name"]), "shape": [int(d) for d in t["dims"]], "dtype": names_by_type[tid]})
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
            load_spec(args.spec), max_model_gib=args.max_gib, target_bpw=args.target_bpw,
            quality_track=args.quality_track, device=args.device,
        )
        if args.multiloop_calib_k is not None:
            receipt["calibration_schedule"] = build_multiloop_calibration_schedule(
                k_max=args.multiloop_calib_k, total_windows=args.calib_windows, seq_len=args.calib_seq_len,
            )
        output_json = _pb.dumps_strict_json(receipt, indent=2, sort_keys=True, ensure_ascii=True) if args.json else None
        if args.out:
            try:
                atomic_write_json(Path(args.out), receipt)
            except (OSError, ValueError) as exc:
                raise _inv(f"cannot write receipt {args.out}: {exc}") from exc
    except (QuantPlanError, ValueError) as exc:
        err = exc if isinstance(exc, QuantPlanError) else _inv(f"cannot serialize receipt: {exc}")
        if args.json:
            print(_pb.dumps_strict_json(_error_payload(err), indent=2, sort_keys=True, ensure_ascii=True))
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
