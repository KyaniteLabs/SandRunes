"""Dao-AILab / CuTe Cross-Stage Producer/Consumer Coordinate Agreement Verifier."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields as dc_fields, is_dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

from .cert_checker import FORBIDDEN_FORGERY_KEYS
from .event_verifier import SourceLocation, VALID_VERDICTS, VerifierDiscrepancyError

CROSS_STAGE_SCHEMA_V1 = "sandrune.cross_stage_cert.v1"
CROSS_STAGE_CLASSES = frozenset({"q1_0_planes", "copy_to_quant_fa", "soa_repack_gemm", "cute_linear"})
VALID_STAGES = frozenset({"producer", "consumer"})
VALID_STAGE_OPS = {"producer": "store", "consumer": "load"}
_HEX64 = frozenset("0123456789abcdef")

def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)

def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)

def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))

def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)

def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()

def _to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and not is_dataclass(obj):
        return obj.to_dict()
    if is_dataclass(obj):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dc_fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj

def _scan_forbidden_and_nonfinite(obj: Any, path: str = "") -> list[tuple[str, str]]:
    """Reject any forgery/bypass keys or non-finite floats at any nesting depth."""
    findings: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and k.lower() in FORBIDDEN_FORGERY_KEYS:
                findings.append(("ERR_AXIOM_FORGERY", f"Forbidden key {k!r} at {cur}"))
            findings.extend(_scan_forbidden_and_nonfinite(v, cur))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            findings.extend(_scan_forbidden_and_nonfinite(item, f"{path}[{idx}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        findings.append(("ERR_NON_FINITE", f"Non-finite float {obj!r} at {path or 'root'}"))
    return findings

def _req_int_list(val: Any, name: str, length: int | None = None) -> list[int]:
    if not isinstance(val, list) or (length is not None and len(val) != length) or not all(_is_strict_int(x) for x in val):
        raise ValueError(f"{name} must be {'a ' + str(length) + '-element list' if length is not None else 'a list'} of strict ints")
    return val

@dataclass(frozen=True)
class LayoutDescriptor:
    layout_id: str
    shape: tuple[int, ...]
    stride_bytes: tuple[int, ...]
    axis_order: tuple[int, ...]
    base_offset: int
    field_specs: dict[str, tuple[int, int]]
    element_stride_bytes: int

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not isinstance(self.layout_id, str) or not self.layout_id.strip():
            errs.append("layout_id must be a non-empty string")
        if not isinstance(self.shape, tuple) or not self.shape:
            return errs + ["shape must be a non-empty tuple"]
        if not all(_is_strict_int(d) and int(d) > 0 for d in self.shape):
            return errs + ["shape dimensions must all be strict positive ints"]
        rank = len(self.shape)
        if not isinstance(self.stride_bytes, tuple) or len(self.stride_bytes) != rank:
            return errs + [f"stride_bytes length must equal rank {rank}"]
        if not all(_is_strict_int(s) and int(s) >= 0 for s in self.stride_bytes):
            errs.append("stride_bytes entries must be strict non-negative ints")
        if not isinstance(self.axis_order, tuple) or len(self.axis_order) != rank:
            errs.append(f"axis_order length must equal rank {rank}")
        elif not all(_is_strict_int(a) for a in self.axis_order) or sorted(self.axis_order) != list(range(rank)):
            errs.append(f"axis_order {self.axis_order!r} must be a permutation of 0..{rank - 1}")
        if not _is_strict_int(self.base_offset) or self.base_offset < 0:
            errs.append("base_offset must be a strict non-negative int")
        if not _is_strict_int(self.element_stride_bytes) or self.element_stride_bytes <= 0:
            return errs + ["element_stride_bytes must be a strict positive int"]
        if not isinstance(self.field_specs, dict) or not self.field_specs:
            return errs + ["field_specs must be a non-empty dict"]
        spans: list[tuple[int, int, str]] = []
        for fname, spec in self.field_specs.items():
            if not isinstance(fname, str) or not fname:
                errs.append("field name must be a non-empty string")
            elif not isinstance(spec, tuple) or len(spec) != 2 or not (_is_strict_int(spec[0]) and spec[0] >= 0 and _is_strict_int(spec[1]) and spec[1] > 0):
                errs.append(f"field_specs[{fname!r}] must contain valid strict ints")
            else:
                if spec[0] + spec[1] > self.element_stride_bytes:
                    errs.append(f"field {fname!r} span [{spec[0]}, {spec[0] + spec[1]}) exceeds element_stride_bytes={self.element_stride_bytes}")
                spans.append((spec[0], spec[0] + spec[1], fname))
        spans.sort()
        for (_, a_hi, a_name), (b_lo, _, b_name) in zip(spans, spans[1:]):
            if a_hi > b_lo:
                errs.append(f"Overlapping intra-record fields {a_name!r} and {b_name!r}")
        return errs

    def coord_to_byte_span(self, logical_coord: tuple[int, ...], field_name: str) -> tuple[int, int]:
        if len(logical_coord) != len(self.shape):
            raise ValueError(f"Coordinate rank {len(logical_coord)} != shape rank {len(self.shape)}")
        total = self.base_offset
        for axis, (c_val, dim, st) in enumerate(zip(logical_coord, self.shape, self.stride_bytes)):
            if not _is_strict_int(c_val) or c_val < 0 or c_val >= dim:
                raise ValueError(f"Coordinate axis {axis} value {c_val!r} out of range [0, {dim})")
            total += c_val * st
        if field_name not in self.field_specs:
            raise ValueError(f"Unknown field {field_name!r} for layout {self.layout_id!r}")
        rel_off, width = self.field_specs[field_name]
        return total + rel_off, width

    def max_byte_extent(self) -> int:
        if not self.shape or not self.field_specs:
            return 0
        return self.base_offset + sum((d - 1) * st for d, st in zip(self.shape, self.stride_bytes)) + max(rel + w for rel, w in self.field_specs.values())

    def to_dict(self) -> dict[str, Any]:
        d = _to_jsonable(self)
        d["field_specs"] = {k: d["field_specs"][k] for k in sorted(d["field_specs"])}
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LayoutDescriptor":
        if not isinstance(data, dict):
            raise ValueError("LayoutDescriptor must be a dict")
        shape, strides, axes = tuple(_req_int_list(data.get("shape"), "shape")), tuple(_req_int_list(data.get("stride_bytes"), "stride_bytes")), tuple(_req_int_list(data.get("axis_order"), "axis_order"))
        base_raw, elem_raw, fields_raw = data.get("base_offset"), data.get("element_stride_bytes"), data.get("field_specs")
        if not (_is_strict_int(base_raw) and _is_strict_int(elem_raw)) or not isinstance(fields_raw, dict):
            raise ValueError("Invalid LayoutDescriptor base_offset/element_stride_bytes/field_specs")
        fspecs = {str(k): (int(p[0]), int(p[1])) for k, v in fields_raw.items() for p in (_req_int_list(v, f"field_specs[{k!r}]", 2),)}
        return cls(str(data["layout_id"]), shape, strides, axes, base_raw, fspecs, elem_raw)

@dataclass(frozen=True)
class StageAccessEvent:
    stage: str
    kernel_name: str
    workgroup_id: tuple[int, int, int]
    subgroup_id: int
    lane_id: int
    binding: int
    logical_coord: tuple[int, ...]
    field_name: str
    byte_offset: int
    access_bytes: int
    source_loc: SourceLocation
    op: str
    predicate: bool = True
    unknown_op: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageAccessEvent":
        if not isinstance(data, dict):
            raise ValueError("StageAccessEvent must be a dict")
        wg = _req_int_list(data.get("workgroup_id"), "workgroup_id", 3)
        coord = tuple(_req_int_list(data.get("logical_coord"), "logical_coord"))
        for key in ("subgroup_id", "lane_id", "binding", "byte_offset", "access_bytes"):
            if not _is_strict_int(data.get(key)):
                raise ValueError(f"{key} must be a strict int")
        pred_raw, sl_raw = data.get("predicate", True), data.get("source_loc")
        if not _is_strict_bool(pred_raw) or not isinstance(sl_raw, dict) or not _is_strict_int(sl_raw.get("line")):
            raise ValueError("Invalid StageAccessEvent predicate or source_loc")
        for sl_opt in ("col", "spv_id"):
            if sl_opt in sl_raw and not _is_strict_int(sl_raw.get(sl_opt)):
                raise ValueError(f"source_loc.{sl_opt} must be a strict int")
        return cls(
            str(data["stage"]), str(data["kernel_name"]), (wg[0], wg[1], wg[2]),
            int(data["subgroup_id"]), int(data["lane_id"]), int(data["binding"]),
            coord, str(data["field_name"]), int(data["byte_offset"]), int(data["access_bytes"]),
            SourceLocation.from_dict(sl_raw), str(data["op"]), pred_raw, data.get("unknown_op"),
        )

@dataclass
class CrossStageContract:
    contract_id: str
    pipeline_class: str
    producer_kernel: str
    consumer_kernel: str
    producer_spv_sha256: str | None
    consumer_spv_sha256: str | None
    producer_layout: LayoutDescriptor
    consumer_layout: LayoutDescriptor
    buffer_byte_size: int
    producer_events: list[StageAccessEvent]
    consumer_events: list[StageAccessEvent]
    require_full_coverage: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CrossStageContract":
        if not isinstance(data, dict):
            raise ValueError("CrossStageContract must be a dict")
        bad = _scan_forbidden_and_nonfinite(data)
        if bad:
            raise ValueError(f"Contract rejected ({bad[0][0]}): {bad[0][1]}")
        for req in ("contract_id", "pipeline_class", "producer_kernel", "consumer_kernel", "producer_layout", "consumer_layout", "buffer_byte_size", "producer_events", "consumer_events"):
            if req not in data:
                raise ValueError(f"Missing required CrossStageContract field {req!r}")
        req_cov, meta = data.get("require_full_coverage", False), data.get("metadata", {})
        if not (_is_strict_int(data["buffer_byte_size"]) and _is_strict_bool(req_cov) and isinstance(meta, dict) and isinstance(data["producer_events"], list) and isinstance(data["consumer_events"], list)):
            raise ValueError("Invalid CrossStageContract field types")
        return cls(
            str(data["contract_id"]), str(data["pipeline_class"]), str(data["producer_kernel"]), str(data["consumer_kernel"]),
            data.get("producer_spv_sha256"), data.get("consumer_spv_sha256"),
            LayoutDescriptor.from_dict(data["producer_layout"]), LayoutDescriptor.from_dict(data["consumer_layout"]),
            int(data["buffer_byte_size"]), [StageAccessEvent.from_dict(e) for e in data["producer_events"]],
            [StageAccessEvent.from_dict(e) for e in data["consumer_events"]], req_cov, dict(meta),
        )

@dataclass(frozen=True)
class CrossStageIssue:
    code: str
    verdict_impact: str
    stage: str
    kernel_name: str
    workgroup_id: tuple[int, int, int]
    subgroup_id: int
    lane_id: int
    logical_coord: tuple[int, ...]
    field_name: str
    producer_byte_offset: int | None
    consumer_byte_offset: int | None
    access_bytes: int
    source_location: SourceLocation
    message: str

    def canonical_key(self) -> tuple[Any, ...]:
        sl = self.source_location
        return (
            self.code, self.verdict_impact, self.stage, self.kernel_name, self.workgroup_id,
            self.subgroup_id, self.lane_id, self.logical_coord, self.field_name,
            self.producer_byte_offset, self.consumer_byte_offset, self.access_bytes,
            (sl.file, sl.line, sl.col, sl.spv_id),
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

@dataclass(frozen=True)
class CrossStageVerificationResult:
    verdict: str
    issues: tuple[CrossStageIssue, ...]
    checker: str
    holds_par_eq: bool
    issues_with_eq: bool
    checked_producer_events: int
    checked_consumer_events: int

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

def _contract_loc(contract: CrossStageContract) -> SourceLocation:
    return SourceLocation(file=f"{contract.producer_kernel}->{contract.consumer_kernel}", line=1, col=1, spv_id=0)

def _compute_verdict(issues: list[CrossStageIssue]) -> str:
    return "failed" if any(i.verdict_impact == "failed" for i in issues) else ("unsupported" if any(i.verdict_impact == "unsupported" for i in issues) else "proved")

def _mk_issue(code: str, stage: str, kernel: str, loc: SourceLocation, message: str, *, impact: str = "failed", prod_off: int | None = None, cons_off: int | None = None, access_bytes: int = 0) -> CrossStageIssue:
    return CrossStageIssue(code, impact, stage, kernel, (0, 0, 0), 0, 0, (), "", prod_off, cons_off, access_bytes, loc, message)

def _ev_issue(ev: StageAccessEvent, code: str, stage: str, message: str, *, impact: str = "failed", prod_off: int | None = None, cons_off: int | None = None, access_bytes: int | None = None) -> CrossStageIssue:
    return CrossStageIssue(code, impact, stage, ev.kernel_name, ev.workgroup_id, ev.subgroup_id, ev.lane_id, ev.logical_coord, ev.field_name, prod_off, cons_off, ev.access_bytes if access_bytes is None else access_bytes, ev.source_loc, message)

def _validate_raw_contract_object(contract: CrossStageContract, issues: list[CrossStageIssue]) -> bool:
    loc, ok = _contract_loc(contract), True
    raw_scan = (
        _scan_forbidden_and_nonfinite(contract.metadata, "metadata")
        + _scan_forbidden_and_nonfinite(contract.producer_layout.field_specs, "producer_layout.field_specs")
        + _scan_forbidden_and_nonfinite(contract.consumer_layout.field_specs, "consumer_layout.field_specs")
        + [x for i, ev in enumerate(contract.producer_events) for x in _scan_forbidden_and_nonfinite(ev.logical_coord, f"producer_events[{i}].logical_coord")]
        + [x for i, ev in enumerate(contract.consumer_events) for x in _scan_forbidden_and_nonfinite(ev.logical_coord, f"consumer_events[{i}].logical_coord")]
    )
    for code, msg in raw_scan:
        issues.append(_mk_issue(code, "contract", contract.contract_id, loc, msg))
        ok = False
    if not _is_strict_int(contract.buffer_byte_size) or contract.buffer_byte_size <= 0:
        issues.append(_mk_issue("ERR_CROSS_STAGE_SCHEMA", "contract", contract.contract_id, loc, f"Invalid buffer_byte_size: {contract.buffer_byte_size!r}"))
        ok = False
    if not _is_strict_bool(contract.require_full_coverage):
        issues.append(_mk_issue("ERR_CROSS_STAGE_SCHEMA", "contract", contract.contract_id, loc, "require_full_coverage must be a strict bool"))
        ok = False
    for sha_label, sha_val in (("producer_spv_sha256", contract.producer_spv_sha256), ("consumer_spv_sha256", contract.consumer_spv_sha256)):
        if sha_val is not None and (not isinstance(sha_val, str) or len(sha_val) != 64 or any(c not in _HEX64 for c in sha_val)):
            issues.append(_mk_issue("ERR_CROSS_STAGE_SCHEMA", "contract", contract.contract_id, loc, f"Invalid {sha_label}: {sha_val!r}"))
            ok = False
    return ok

def _validate_event_fields(ev: StageAccessEvent, expected_stage: str, issues: list[CrossStageIssue]) -> bool:
    bad: list[str] = []
    if ev.stage != expected_stage or ev.stage not in VALID_STAGES:
        bad.append(f"event stage {ev.stage!r} != expected {expected_stage!r}")
    if ev.op != VALID_STAGE_OPS[expected_stage]:
        bad.append(f"event op {ev.op!r} != expected {VALID_STAGE_OPS[expected_stage]!r}")
    if not _is_strict_bool(ev.predicate):
        bad.append("predicate must be strict bool")
    if not (isinstance(ev.workgroup_id, tuple) and len(ev.workgroup_id) == 3 and all(_is_strict_int(v) and v >= 0 for v in ev.workgroup_id)):
        bad.append("workgroup_id must be 3 non-negative strict ints")
    for name, val, min_v in (("subgroup_id", ev.subgroup_id, 0), ("lane_id", ev.lane_id, 0), ("binding", ev.binding, 0), ("byte_offset", ev.byte_offset, 0), ("access_bytes", ev.access_bytes, 1), ("source_loc.line", ev.source_loc.line, 0), ("source_loc.col", ev.source_loc.col, 0), ("source_loc.spv_id", ev.source_loc.spv_id, 0)):
        if not _is_strict_int(val) or int(val) < min_v:
            bad.append(f"{name}={val!r} invalid (expected strict int >= {min_v})")
    if not isinstance(ev.logical_coord, tuple) or not all(_is_strict_int(c) for c in ev.logical_coord):
        bad.append("logical_coord must be tuple of strict ints")
    if not isinstance(ev.field_name, str) or not ev.field_name:
        bad.append("field_name must be a non-empty string")
    if not bad:
        return True
    safe_wg = ev.workgroup_id if (isinstance(ev.workgroup_id, tuple) and len(ev.workgroup_id) == 3 and all(_is_strict_int(x) for x in ev.workgroup_id)) else (0, 0, 0)
    safe_off = int(ev.byte_offset) if _is_strict_int(ev.byte_offset) else 0
    safe_coord = tuple(int(c) for c in ev.logical_coord) if (isinstance(ev.logical_coord, tuple) and all(_is_strict_int(c) for c in ev.logical_coord)) else ()
    issues.append(CrossStageIssue("ERR_CROSS_STAGE_SCHEMA", "failed", expected_stage, str(ev.kernel_name), safe_wg, int(ev.subgroup_id) if _is_strict_int(ev.subgroup_id) else 0, int(ev.lane_id) if _is_strict_int(ev.lane_id) else 0, safe_coord, str(ev.field_name), safe_off if expected_stage == "producer" else None, safe_off if expected_stage == "consumer" else None, int(ev.access_bytes) if _is_strict_int(ev.access_bytes) else 0, ev.source_loc, "; ".join(bad)))
    return False

def _compare_layouts_cute(prod: LayoutDescriptor, cons: LayoutDescriptor, kpair: str, loc: SourceLocation, issues: list[CrossStageIssue]) -> tuple[bool, bool]:
    p_errs, c_errs = prod.validate(), cons.validate()
    if p_errs:
        issues.append(_mk_issue("ERR_CROSS_STAGE_LAYOUT_INVALID", "producer", kpair, loc, "Producer layout invalid: " + "; ".join(p_errs), prod_off=prod.base_offset if _is_strict_int(prod.base_offset) else None))
    if c_errs:
        issues.append(_mk_issue("ERR_CROSS_STAGE_LAYOUT_INVALID", "consumer", kpair, loc, "Consumer layout invalid: " + "; ".join(c_errs), cons_off=cons.base_offset if _is_strict_int(cons.base_offset) else None))
    if p_errs or c_errs:
        return (not p_errs, not c_errs)
    for attr, code, label in (("shape", "ERR_CROSS_STAGE_SHAPE_MISMATCH", "Shape"), ("axis_order", "ERR_CROSS_STAGE_TRANSPOSE_MISMATCH", "Axis-order (transpose)"), ("stride_bytes", "ERR_CROSS_STAGE_STRIDE_MISMATCH", "Stride"), ("base_offset", "ERR_CROSS_STAGE_OFFSET_MISMATCH", "Base offset")):
        pv, cv = getattr(prod, attr), getattr(cons, attr)
        if pv != cv:
            issues.append(_mk_issue(code, "contract", kpair, loc, f"{label} mismatch: producer={pv} != consumer={cv}", prod_off=prod.base_offset, cons_off=cons.base_offset))
    if prod.element_stride_bytes != cons.element_stride_bytes or prod.field_specs != cons.field_specs:
        issues.append(_mk_issue("ERR_CROSS_STAGE_FIELD_MISMATCH", "contract", kpair, loc, f"Record field/element-stride mismatch: producer=({prod.element_stride_bytes}B, {sorted(prod.field_specs.items())}) vs consumer=({cons.element_stride_bytes}B, {sorted(cons.field_specs.items())})", prod_off=prod.base_offset, cons_off=cons.base_offset, access_bytes=max(prod.element_stride_bytes, cons.element_stride_bytes)))
    return (True, True)

def _check_single_event_bounds_and_layout(ev: StageAccessEvent, stage: str, layout: LayoutDescriptor, layout_valid: bool, buf_size: int, issues: list[CrossStageIssue]) -> None:
    p_off, c_off = (ev.byte_offset, None) if stage == "producer" else (None, ev.byte_offset)
    if _is_strict_int(buf_size) and buf_size > 0 and (ev.byte_offset + ev.access_bytes > buf_size):
        issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_OOB", stage, f"{stage} access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) exceeds buffer_byte_size={buf_size}", prod_off=p_off, cons_off=c_off))
    if not layout_valid:
        return
    try:
        exp_off, exp_w = layout.coord_to_byte_span(ev.logical_coord, ev.field_name)
    except ValueError as exc:
        issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_LAYOUT_EVENT_DRIFT", stage, f"{stage} coordinate/field invalid for layout {layout.layout_id!r}: {exc}", prod_off=p_off, cons_off=c_off))
    else:
        if (ev.byte_offset, ev.access_bytes) != (exp_off, exp_w):
            issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_LAYOUT_EVENT_DRIFT", stage, f"{stage} event span ({ev.byte_offset}, {ev.access_bytes}B) != layout map ({exp_off}, {exp_w}B)", prod_off=p_off, cons_off=c_off))

def _verify_prelude(contract: CrossStageContract, checker: str, issues: list[CrossStageIssue]) -> tuple[bool, bool, CrossStageVerificationResult | None]:
    loc = _contract_loc(contract)
    _validate_raw_contract_object(contract, issues)
    if contract.pipeline_class not in CROSS_STAGE_CLASSES:
        issues.append(_mk_issue("ERR_CROSS_STAGE_UNSUPPORTED_CLASS", "contract", contract.contract_id, loc, f"Unsupported cross-stage pipeline_class {contract.pipeline_class!r}", impact="unsupported"))
        issues.sort(key=lambda i: i.canonical_key())
        return False, False, CrossStageVerificationResult("unsupported", tuple(issues), checker, False, False, 0, 0)
    p_valid, c_valid = _compare_layouts_cute(contract.producer_layout, contract.consumer_layout, f"{contract.producer_kernel}->{contract.consumer_kernel}", loc, issues)
    if _is_strict_int(contract.buffer_byte_size) and contract.buffer_byte_size > 0:
        for stage, valid, layout, kernel in (("producer", p_valid, contract.producer_layout, contract.producer_kernel), ("consumer", c_valid, contract.consumer_layout, contract.consumer_kernel)):
            if valid and (ext := layout.max_byte_extent()) > contract.buffer_byte_size:
                issues.append(_mk_issue("ERR_CROSS_STAGE_OOB", stage, kernel, loc, f"{stage.title()} layout extent {ext} > buffer_byte_size {contract.buffer_byte_size}", prod_off=ext if stage == "producer" else None, cons_off=ext if stage == "consumer" else None))
    return p_valid, c_valid, None

def _iter_valid_stage_events(events: list[StageAccessEvent], stage: str, layout: LayoutDescriptor, layout_valid: bool, buf_size: int, issues: list[CrossStageIssue], unknown_coords: set[tuple[tuple[int, ...], str]]) -> tuple[int, list[StageAccessEvent]]:
    checked, active = 0, []
    for ev in events:
        if not _validate_event_fields(ev, stage, issues) or not ev.predicate:
            continue
        checked += 1
        if ev.unknown_op is not None:
            unknown_coords.add((ev.logical_coord, ev.field_name))
            issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_UNKNOWN_OP", stage, f"Unsupported {stage} op {ev.unknown_op!r}", impact="unsupported", prod_off=ev.byte_offset if stage == "producer" else None, cons_off=ev.byte_offset if stage == "consumer" else None))
            continue
        _check_single_event_bounds_and_layout(ev, stage, layout, layout_valid, buf_size, issues)
        active.append(ev)
    return checked, active

def _check_consumer_agreement(ev: StageAccessEvent, prod_off: int, prod_w: int, off_mismatch: bool, issues: list[CrossStageIssue]) -> None:
    if off_mismatch:
        issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_BYTE_OFFSET_MISMATCH", "consumer", f"Cross-stage byte offset mismatch for coord={ev.logical_coord} field={ev.field_name!r}: producer={prod_off} != consumer={ev.byte_offset}", prod_off=prod_off, cons_off=ev.byte_offset))
    if ev.access_bytes != prod_w:
        issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_ACCESS_WIDTH_MISMATCH", "consumer", f"Cross-stage access width mismatch for coord={ev.logical_coord} field={ev.field_name!r}: producer={prod_w}B != consumer={ev.access_bytes}B", prod_off=prod_off, cons_off=ev.byte_offset))

def _emit_unconsumed(contract: CrossStageContract, produced: list[tuple[tuple[tuple[int, ...], str], StageAccessEvent, int, int]], consumed: set[tuple[tuple[int, ...], str]], unknown_coords: set[tuple[tuple[int, ...], str]], issues: list[CrossStageIssue]) -> None:
    if _is_strict_bool(contract.require_full_coverage) and contract.require_full_coverage:
        for ckey, prod_ev, prod_off, prod_w in produced:
            if ckey not in consumed and ckey not in unknown_coords:
                issues.append(_ev_issue(prod_ev, "ERR_CROSS_STAGE_UNCONSUMED_WRITE", "producer", f"Producer write coord={prod_ev.logical_coord} field={prod_ev.field_name!r} never consumed", prod_off=prod_off, access_bytes=prod_w))

def verify_cross_stage_fast(contract: CrossStageContract) -> CrossStageVerificationResult:
    """Fast path: coordinate-map join + producer byte-interval overlap check."""
    issues: list[CrossStageIssue] = []
    p_valid, c_valid, early = _verify_prelude(contract, "verify_cross_stage_fast", issues)
    if early is not None:
        return early
    unknown_coords: set[tuple[tuple[int, ...], str]] = set()
    checked_p, p_active = _iter_valid_stage_events(contract.producer_events, "producer", contract.producer_layout, p_valid, contract.buffer_byte_size, issues, unknown_coords)
    prod_by_coord: dict[tuple[tuple[int, ...], str], StageAccessEvent] = {}
    prod_intervals: list[tuple[int, int]] = []
    for ev in p_active:
        ckey, lo, hi = (ev.logical_coord, ev.field_name), ev.byte_offset, ev.byte_offset + ev.access_bytes
        if ckey in prod_by_coord or any(hi > o_lo and o_hi > lo for o_lo, o_hi in prod_intervals):
            issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_PRODUCER_CONFLICT", "producer", f"Conflicting producer write for coord={ev.logical_coord} field={ev.field_name!r} at [{lo}, {hi})", prod_off=ev.byte_offset))
        else:
            prod_by_coord[ckey] = ev
            prod_intervals.append((lo, hi))
    checked_c, c_active = _iter_valid_stage_events(contract.consumer_events, "consumer", contract.consumer_layout, c_valid, contract.buffer_byte_size, issues, unknown_coords)
    consumed: set[tuple[tuple[int, ...], str]] = set()
    for ev in c_active:
        ckey = (ev.logical_coord, ev.field_name)
        prod_ev = prod_by_coord.get(ckey)
        if prod_ev is None:
            if ckey not in unknown_coords:
                issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_UNPRODUCED_READ", "consumer", f"Consumer read has no matching producer store for coord={ev.logical_coord} field={ev.field_name!r}", cons_off=ev.byte_offset))
            continue
        consumed.add(ckey)
        _check_consumer_agreement(ev, prod_ev.byte_offset, prod_ev.access_bytes, ev.byte_offset != prod_ev.byte_offset, issues)
    _emit_unconsumed(contract, [(k, ev, ev.byte_offset, ev.access_bytes) for k, ev in prod_by_coord.items()], consumed, unknown_coords, issues)
    issues.sort(key=lambda i: i.canonical_key())
    return CrossStageVerificationResult(_compute_verdict(issues), tuple(issues), "verify_cross_stage_fast", False, False, checked_p, checked_c)

def verify_cross_stage_reference(contract: CrossStageContract) -> CrossStageVerificationResult:
    """Independent reference path: per-byte ownership simulation across [0, buffer_byte_size)."""
    issues: list[CrossStageIssue] = []
    p_valid, c_valid, early = _verify_prelude(contract, "verify_cross_stage_reference", issues)
    if early is not None:
        return early
    unknown_coords: set[tuple[tuple[int, ...], str]] = set()
    checked_p, p_active = _iter_valid_stage_events(contract.producer_events, "producer", contract.producer_layout, p_valid, contract.buffer_byte_size, issues, unknown_coords)
    byte_prov: dict[int, tuple[tuple[int, ...], str, int, StageAccessEvent]] = {}
    written_coords: set[tuple[tuple[int, ...], str]] = set()
    for ev in p_active:
        ckey = (ev.logical_coord, ev.field_name)
        if ckey in written_coords or any(b in byte_prov for b in range(ev.byte_offset, ev.byte_offset + ev.access_bytes)):
            issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_PRODUCER_CONFLICT", "producer", f"Conflicting producer write for coord={ev.logical_coord} field={ev.field_name!r} at [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes})", prod_off=ev.byte_offset))
        else:
            written_coords.add(ckey)
            for rel_b in range(ev.access_bytes):
                byte_prov[ev.byte_offset + rel_b] = (ev.logical_coord, ev.field_name, rel_b, ev)
    coord_bounds: dict[tuple[tuple[int, ...], str], tuple[int, int, StageAccessEvent]] = {}
    for addr, (b_coord, b_field, _rel_b, b_ev) in byte_prov.items():
        ckey = (b_coord, b_field)
        lo, hi, ref_ev = coord_bounds.get(ckey, (addr, addr + 1, b_ev))
        coord_bounds[ckey] = (min(lo, addr), max(hi, addr + 1), ref_ev)
    checked_c, c_active = _iter_valid_stage_events(contract.consumer_events, "consumer", contract.consumer_layout, c_valid, contract.buffer_byte_size, issues, unknown_coords)
    consumed: set[tuple[tuple[int, ...], str]] = set()
    for ev in c_active:
        ckey = (ev.logical_coord, ev.field_name)
        if ckey not in coord_bounds:
            if ckey not in unknown_coords:
                issues.append(_ev_issue(ev, "ERR_CROSS_STAGE_UNPRODUCED_READ", "consumer", f"Consumer read has no matching producer store for coord={ev.logical_coord} field={ev.field_name!r}", cons_off=ev.byte_offset))
            continue
        consumed.add(ckey)
        prod_lo, prod_hi, _ = coord_bounds[ckey]
        off_bad = ev.byte_offset != prod_lo or any((slot := byte_prov.get(ev.byte_offset + rb)) is None or slot[:3] != (ev.logical_coord, ev.field_name, rb) for rb in range(ev.access_bytes))
        _check_consumer_agreement(ev, prod_lo, prod_hi - prod_lo, off_bad, issues)
    _emit_unconsumed(contract, [(k, ev, lo, hi - lo) for k, (lo, hi, ev) in coord_bounds.items()], consumed, unknown_coords, issues)
    issues.sort(key=lambda i: i.canonical_key())
    return CrossStageVerificationResult(_compute_verdict(issues), tuple(issues), "verify_cross_stage_reference", False, False, checked_p, checked_c)

def verify_cross_stage(contract: CrossStageContract) -> CrossStageVerificationResult:
    """Dual-path cross-stage verification enforcing 100% agreement between fast and reference checkers."""
    fast_res, ref_res = verify_cross_stage_fast(contract), verify_cross_stage_reference(contract)
    fast_keys, ref_keys = [i.canonical_key() for i in fast_res.issues], [i.canonical_key() for i in ref_res.issues]
    if fast_res.verdict != ref_res.verdict or fast_keys != ref_keys:
        raise VerifierDiscrepancyError(f"Cross-stage dual-path discrepancy: fast={fast_res.verdict} ({len(fast_keys)} issues) vs ref={ref_res.verdict} ({len(ref_keys)} issues)")
    if fast_res.verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict: {fast_res.verdict!r}")
    return CrossStageVerificationResult(fast_res.verdict, fast_res.issues, "dual(verify_cross_stage_fast,verify_cross_stage_reference)", True, True, fast_res.checked_producer_events, fast_res.checked_consumer_events)

def build_cross_stage_certificate(contract: CrossStageContract, result: CrossStageVerificationResult | None = None) -> dict[str, Any]:
    res = verify_cross_stage(contract) if result is None else result
    if res.verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid cross-stage verdict {res.verdict!r}")
    try:
        contract_sha: str | None = _sha256_canonical(contract.to_dict())
    except (TypeError, ValueError):
        contract_sha = None
    body: dict[str, Any] = {
        "schema": CROSS_STAGE_SCHEMA_V1, "contract_id": contract.contract_id, "pipeline_class": contract.pipeline_class,
        "producer_kernel": contract.producer_kernel, "consumer_kernel": contract.consumer_kernel,
        "producer_spv_sha256": contract.producer_spv_sha256, "consumer_spv_sha256": contract.consumer_spv_sha256,
        "verdict": res.verdict, "holds_par_eq": bool(res.holds_par_eq), "issues_with_eq": bool(res.issues_with_eq),
        "checker": res.checker, "checked_producer_events": int(res.checked_producer_events),
        "checked_consumer_events": int(res.checked_consumer_events), "contract_sha256": contract_sha,
        "issues_count": len(res.issues), "issues": [i.to_dict() for i in res.issues],
    }
    body["cert_sha256"] = _sha256_canonical(body)
    return body

def verify_cross_stage_certificate(cert: Any) -> bool:
    if not isinstance(cert, dict) or _scan_forbidden_and_nonfinite(cert):
        return False
    if cert.get("schema") != CROSS_STAGE_SCHEMA_V1 or cert.get("verdict") not in VALID_VERDICTS:
        return False
    expected_sha = cert.get("cert_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    try:
        actual_sha = _sha256_canonical({k: v for k, v in cert.items() if k != "cert_sha256"})
    except (TypeError, ValueError):
        return False
    issues = cert.get("issues", [])
    if actual_sha != expected_sha or not isinstance(issues, list) or len(issues) != cert.get("issues_count"):
        return False
    has_fail = any(isinstance(i, dict) and i.get("verdict_impact") == "failed" for i in issues)
    has_unsup = any(isinstance(i, dict) and i.get("verdict_impact") == "unsupported" for i in issues)
    return cert.get("verdict") == ("failed" if has_fail else ("unsupported" if has_unsup else "proved"))

def _build_paired_contract(
    *, contract_id: str, pipeline_class: str, prod_kernel: str, cons_kernel: str,
    prod_sha: str, cons_sha: str, layout_id: str, shape: tuple[int, ...], stride_bytes: tuple[int, ...],
    field_specs: dict[str, tuple[int, int]], elem_stride: int, buf_size: int,
    prod_meta: Callable[[tuple[int, ...]], tuple[tuple[int, int, int], int, int]],
    cons_meta: Callable[[tuple[int, ...]], tuple[tuple[int, int, int], int, int]],
    prod_loc: SourceLocation, cons_loc: SourceLocation, metadata: dict[str, Any],
) -> CrossStageContract:
    axes = tuple(range(len(shape)))
    pl, cl = LayoutDescriptor(layout_id, shape, stride_bytes, axes, 0, field_specs, elem_stride), LayoutDescriptor(layout_id, shape, stride_bytes, axes, 0, dict(field_specs), elem_stride)
    pevs, cevs = [], []
    for coord in itertools.product(*(range(d) for d in shape)):
        (pwg, pln, pbd), (cwg, cln, cbd) = prod_meta(coord), cons_meta(coord)
        for fname in field_specs:
            off, width = pl.coord_to_byte_span(coord, fname)
            pevs.append(StageAccessEvent("producer", prod_kernel, pwg, 0, pln, pbd, coord, fname, off, width, prod_loc, "store"))
            cevs.append(StageAccessEvent("consumer", cons_kernel, cwg, 0, cln, cbd, coord, fname, off, width, cons_loc, "load"))
    return CrossStageContract(contract_id, pipeline_class, prod_kernel, cons_kernel, prod_sha, cons_sha, pl, cl, buf_size, pevs, cevs, True, metadata)

_Q1_PLANE_CONFIGS: dict[int, tuple[int, dict[str, tuple[int, int]], int, int]] = {
    8: (144, {"plane_lo_0": (0, 16), "plane_hi_0": (16, 16), "plane_lo_1": (32, 16), "plane_hi_1": (48, 16), "plane_lo_2": (64, 16), "plane_hi_2": (80, 16), "plane_lo_3": (96, 16), "plane_hi_3": (112, 16), "meta": (128, 16)}, 177, 62),
    6: (112, {"plane_hi_0": (0, 16), "plane_hi_1": (16, 16), "plane_hi_2": (32, 16), "plane_hi_3": (48, 16), "plane_p23_0": (64, 16), "plane_p23_1": (80, 16), "meta": (96, 16)}, 196, 57),
    4: (80, {"plane_hi_0": (0, 16), "plane_hi_1": (16, 16), "plane_hi_2": (32, 16), "plane_hi_3": (48, 16), "meta": (64, 16)}, 205, 54),
}
_FA_QUANT_TABLE: dict[str, tuple[int, dict[str, tuple[int, int]], int]] = {
    "q4_0": (18, {"d": (0, 2), "qs": (2, 16)}, 57), "q4_1": (20, {"d": (0, 2), "m": (2, 2), "qs": (4, 16)}, 88),
    "q5_0": (22, {"d": (0, 2), "qh": (2, 4), "qs": (6, 16)}, 125), "q5_1": (24, {"d": (0, 2), "m": (2, 2), "qh": (4, 4), "qs": (8, 16)}, 159),
    "q8_0": (34, {"d": (0, 2), "qs": (2, 32)}, 200), "iq4_nl": (18, {"d": (0, 2), "qs": (2, 16)}, 371),
}
_SOA_SPECS: dict[str, tuple[int, int, str, str, int, str, int]] = {
    "q1_0_sb8": (144, 8, "qs", "d", 16, "ggml_vk_q1_0_pack_sb8", 2843), "q4_0_sb8": (144, 8, "qs", "d", 16, "ggml_vk_q4_0_pack_sb8", 2939),
    "iq4_nl_sb8": (144, 8, "qs", "d", 16, "ggml_vk_q4_0_pack_sb8", 2994), "q8_0_sb8": (272, 8, "qs", "d", 32, "ggml_vk_q8_0_pack_sb8", 2867),
    "iq4_xs_sb2": (272, 2, "qs", "meta", 128, "ggml_vk_iq4_xs_pack_sb2", 2891), "q6_k_sb8": (1680, 8, "body", "d", 208, "ggml_vk_q6_k_pack_sb8", 2915),
    "mxfp4_sb16": (272, 16, "qs", "e", 16, "ggml_vk_mxfp4_pack_sb16", 2963),
}

def build_q1_0_planes_contract(num_planes: int = 8, n_cols: int = 2, n_blocks: int = 4, consumer_kind: str = "mul_mat_vec_q1_0_pc") -> CrossStageContract:
    if num_planes not in _Q1_PLANE_CONFIGS:
        raise ValueError(f"Unsupported NUM_PLANES={num_planes}; expected 4, 6, or 8")
    if consumer_kind not in ("mul_mat_vec_q1_0_pc", "mul_mm_q1_0_pc"):
        raise ValueError(f"Unsupported Q1_0 consumer_kind={consumer_kind!r}")
    blk_bytes, fields, prod_line, mv_line = _Q1_PLANE_CONFIGS[num_planes]
    return _build_paired_contract(
        contract_id=f"quantize_q1_0_planes->{consumer_kind}:B{num_planes}", pipeline_class="q1_0_planes",
        prod_kernel="quantize_q1_0_planes", cons_kernel=consumer_kind, prod_sha="1" * 64, cons_sha="2" * 64,
        layout_id=f"q1_0_planes_B{num_planes}", shape=(n_cols, n_blocks), stride_bytes=(n_blocks * blk_bytes, blk_bytes),
        field_specs=fields, elem_stride=blk_bytes, buf_size=n_cols * n_blocks * blk_bytes,
        prod_meta=lambda c: ((c[0] * n_blocks + c[1], 0, 0), 0, 1), cons_meta=lambda c: ((c[0], 0, 0), (c[1] % 4) * 8, 1),
        prod_loc=SourceLocation("quantize_q1_0_planes.comp", prod_line, 21, 100),
        cons_loc=SourceLocation(f"{consumer_kind}.comp", mv_line if consumer_kind == "mul_mat_vec_q1_0_pc" else 165, 13, 200),
        metadata={"num_planes": num_planes},
    )

def build_copy_to_quant_fa_contract(quant_type: str = "q4_0", n_heads: int = 2, n_rows: int = 4, head_dim: int = 128) -> CrossStageContract:
    if head_dim % 32 != 0:
        raise ValueError("head_dim must be a multiple of 32")
    if quant_type not in _FA_QUANT_TABLE:
        raise ValueError(f"Unsupported FA KV quant_type={quant_type!r}")
    n_blks, (blk_bytes, fields, prod_line) = head_dim // 32, _FA_QUANT_TABLE[quant_type]
    return _build_paired_contract(
        contract_id=f"copy_to_quant->flash_attn:{quant_type}", pipeline_class="copy_to_quant_fa",
        prod_kernel="copy_to_quant", cons_kernel="flash_attn", prod_sha="3" * 64, cons_sha="4" * 64,
        layout_id=f"kv_aos_{quant_type}", shape=(n_heads, n_rows, n_blks),
        stride_bytes=(n_rows * n_blks * blk_bytes, n_blks * blk_bytes, blk_bytes),
        field_specs=fields, elem_stride=blk_bytes, buf_size=n_heads * n_rows * n_blks * blk_bytes,
        prod_meta=lambda c: ((c[1], c[0], 0), c[2] % 32, 2), cons_meta=lambda c: ((c[1], c[0], 0), c[2] % 32, 1),
        prod_loc=SourceLocation("copy_to_quant.comp", prod_line, 9, 300),
        cons_loc=SourceLocation("flash_attn_dequant.glsl", 58, 12, 400), metadata={"quant_type": quant_type},
    )

def build_soa_repack_gemm_contract(soa_layout: str = "q4_0_sb8", n_rows: int = 4, n_sb_per_row: int = 2) -> CrossStageContract:
    if soa_layout not in _SOA_SPECS:
        raise ValueError(f"Unsupported soa_layout={soa_layout!r}")
    sb_bytes, n_sub, pfx, apfx, pw, pack_fn, pack_line = _SOA_SPECS[soa_layout]
    aw, abase = (sb_bytes - n_sub * pw) // n_sub, n_sub * pw
    fields = {k: v for b in range(n_sub) for k, v in ((f"{pfx}_{b}", (b * pw, pw)), (f"{apfx}_{b}", (abase + b * aw, aw)))}
    return _build_paired_contract(
        contract_id=f"{pack_fn}->mul_mm:{soa_layout}", pipeline_class="soa_repack_gemm",
        prod_kernel=pack_fn, cons_kernel=f"mul_mm_{soa_layout}", prod_sha="5" * 64, cons_sha="6" * 64,
        layout_id=soa_layout, shape=(n_rows, n_sb_per_row), stride_bytes=(n_sb_per_row * sb_bytes, sb_bytes),
        field_specs=fields, elem_stride=sb_bytes, buf_size=n_rows * n_sb_per_row * sb_bytes,
        prod_meta=lambda c: ((c[0], c[1], 0), c[1] % 32, 0), cons_meta=lambda c: ((c[0], 0, 0), c[1] % 32, 0),
        prod_loc=SourceLocation("ggml-vulkan.cpp", pack_line, 5, 500),
        cons_loc=SourceLocation("mul_mm.comp", 149, 1, 600), metadata={"soa_layout": soa_layout},
    )

def _run_builtin_self_test() -> dict[str, Any]:
    c_valid = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    r_valid = verify_cross_stage(c_valid)
    cert_ok = verify_cross_stage_certificate(build_cross_stage_certificate(c_valid, r_valid))
    c_bad = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    cl = c_bad.consumer_layout
    c_bad.consumer_layout = LayoutDescriptor(cl.layout_id, cl.shape, (cl.stride_bytes[0], 112), cl.axis_order, 0, cl.field_specs, 144)
    r_bad = verify_cross_stage(c_bad)
    c_unsup = build_soa_repack_gemm_contract("q4_0_sb8", n_rows=1, n_sb_per_row=1)
    c_unsup.pipeline_class = "unknown_stage_v9"
    r_unsup = verify_cross_stage(c_unsup)
    return {
        "ok": r_valid.verdict == "proved" and cert_ok and r_bad.verdict == "failed" and r_unsup.verdict == "unsupported",
        "valid_verdict": r_valid.verdict, "cert_ok": cert_ok, "corrupt_verdict": r_bad.verdict, "unsupported_verdict": r_unsup.verdict,
    }

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tools.sandrune.verify_spirv.cross_stage", description="Sandrune Dao-AILab Cross-Stage Producer/Consumer Coordinate Verifier")
    ap.add_argument("contract_json", nargs="?", help="Path to CrossStageContract JSON file")
    ap.add_argument("--json", action="store_true", help="Emit sandrune.cross_stage_cert.v1 JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in cross-stage self-test")
    args = ap.parse_args(argv)
    if args.self_test:
        res = _run_builtin_self_test()
        print(json.dumps(res, indent=2) if args.json else f"cross_stage self-test: {'PASS' if res['ok'] else 'FAIL'} ({res})")
        return 0 if res["ok"] else 1
    if not args.contract_json:
        ap.print_help(sys.stderr)
        return 2
    try:
        contract = CrossStageContract.from_dict(json.loads(Path(args.contract_json).read_text(encoding="utf-8")))
        cert = build_cross_stage_certificate(contract, verify_cross_stage(contract))
    except Exception as exc:
        print(json.dumps({"schema": CROSS_STAGE_SCHEMA_V1, "verdict": "failed", "error": str(exc)}, indent=2)) if args.json else sys.stderr.write(f"Error: {exc}\n")
        return 1
    if args.json:
        print(json.dumps(cert, indent=2))
    else:
        print(f"[{cert['verdict'].upper()}] {cert['contract_id']} ({cert['pipeline_class']}) | prod={cert['checked_producer_events']} cons={cert['checked_consumer_events']} issues={cert['issues_count']} | cert={cert['cert_sha256'][:16]}")
    return 0 if cert["verdict"] == "proved" else (1 if cert["verdict"] == "failed" else 2)

if __name__ == "__main__":
    raise SystemExit(main())
