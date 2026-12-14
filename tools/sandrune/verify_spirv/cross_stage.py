"""
Dao-AILab / CuTe Cross-Stage Producer/Consumer Coordinate Agreement Verifier.

Pure-stdlib, dual-path verifier checking storage layout and logical-to-byte
coordinate consistency across Sandrune Vulkan producer/consumer kernel stages:
  1. `q1_0_planes`     : quantize_q1_0_planes.comp -> mul_mat_vec_q1_0_pc.comp / mul_mm_q1_0_pc.comp
  2. `copy_to_quant_fa`: copy_to_quant.comp -> flash_attn.comp / flash_attn_dequant.glsl
  3. `soa_repack_gemm` : ggml_vk_*_pack_sb* -> SB8 / SB2 / SB16 GEMM/matvec consumers
  4. `cute_linear`     : generic CuTe tuple (shape, stride_bytes, axis_order) producer/consumer pairs

Zero external dependencies (no Z3, numpy, or GPU calls). Fails closed on
stride, transpose/axis-order, base-offset, field-layout, alignment, OOB,
unproduced-read, bool-as-int, non-finite float, or forgery-key violations.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

from .cert_checker import FORBIDDEN_FORGERY_KEYS
from .event_verifier import SourceLocation, VALID_VERDICTS, VerifierDiscrepancyError

CROSS_STAGE_SCHEMA_V1 = "sandrune.cross_stage_cert.v1"

CROSS_STAGE_CLASSES = frozenset(
    {
        "q1_0_planes",
        "copy_to_quant_fa",
        "soa_repack_gemm",
        "cute_linear",
    }
)
VALID_STAGES = frozenset({"producer", "consumer"})
VALID_STAGE_OPS = {"producer": "store", "consumer": "load"}


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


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


@dataclass(frozen=True)
class LayoutDescriptor:
    """CuTe-style multi-dimensional coordinate -> structured record byte map."""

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
        if not isinstance(self.shape, tuple) or len(self.shape) == 0:
            errs.append("shape must be a non-empty tuple")
            return errs
        if not all(_is_strict_int(d) and int(d) > 0 for d in self.shape):
            errs.append("shape dimensions must all be strict positive ints")
            return errs
        rank = len(self.shape)
        if not isinstance(self.stride_bytes, tuple) or len(self.stride_bytes) != rank:
            errs.append(f"stride_bytes length must equal rank {rank}")
            return errs
        if not all(_is_strict_int(s) and int(s) >= 0 for s in self.stride_bytes):
            errs.append("stride_bytes entries must be strict non-negative ints")
        if not isinstance(self.axis_order, tuple) or len(self.axis_order) != rank:
            errs.append(f"axis_order length must equal rank {rank}")
        elif not all(_is_strict_int(a) for a in self.axis_order) or sorted(self.axis_order) != list(range(rank)):
            errs.append(f"axis_order {self.axis_order!r} must be a permutation of 0..{rank - 1}")
        if not _is_strict_int(self.base_offset) or self.base_offset < 0:
            errs.append("base_offset must be a strict non-negative int")
        if not _is_strict_int(self.element_stride_bytes) or self.element_stride_bytes <= 0:
            errs.append("element_stride_bytes must be a strict positive int")
            return errs
        if not isinstance(self.field_specs, dict) or not self.field_specs:
            errs.append("field_specs must be a non-empty dict")
            return errs
        spans: list[tuple[int, int, str]] = []
        for fname, spec in self.field_specs.items():
            if not isinstance(fname, str) or not fname:
                errs.append("field name must be a non-empty string")
                continue
            if not isinstance(spec, tuple) or len(spec) != 2:
                errs.append(f"field_specs[{fname!r}] must be (rel_off, width)")
                continue
            rel_off, width = spec
            if not (_is_strict_int(rel_off) and rel_off >= 0 and _is_strict_int(width) and width > 0):
                errs.append(f"field_specs[{fname!r}] must contain valid strict ints")
                continue
            if rel_off + width > self.element_stride_bytes:
                errs.append(
                    f"field {fname!r} span [{rel_off}, {rel_off + width}) exceeds "
                    f"element_stride_bytes={self.element_stride_bytes}"
                )
            spans.append((rel_off, rel_off + width, fname))
        spans.sort()
        for idx in range(len(spans) - 1):
            a_lo, a_hi, a_name = spans[idx]
            b_lo, _, b_name = spans[idx + 1]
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
        tail = max(rel + w for rel, w in self.field_specs.values())
        last_coord_off = sum((d - 1) * st for d, st in zip(self.shape, self.stride_bytes))
        return self.base_offset + last_coord_off + tail

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "shape": list(self.shape),
            "stride_bytes": list(self.stride_bytes),
            "axis_order": list(self.axis_order),
            "base_offset": int(self.base_offset),
            "field_specs": {
                k: [int(v[0]), int(v[1])]
                for k, v in sorted(self.field_specs.items())
            },
            "element_stride_bytes": int(self.element_stride_bytes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LayoutDescriptor":
        if not isinstance(data, dict):
            raise ValueError("LayoutDescriptor must be a dict")
        shape_raw = data.get("shape")
        stride_raw = data.get("stride_bytes")
        axis_raw = data.get("axis_order")
        fields_raw = data.get("field_specs")
        base_raw = data.get("base_offset")
        elem_raw = data.get("element_stride_bytes")
        if not isinstance(shape_raw, list) or not all(_is_strict_int(x) for x in shape_raw):
            raise ValueError("shape must be a list of strict ints")
        if not isinstance(stride_raw, list) or not all(_is_strict_int(x) for x in stride_raw):
            raise ValueError("stride_bytes must be a list of strict ints")
        if not isinstance(axis_raw, list) or not all(_is_strict_int(x) for x in axis_raw):
            raise ValueError("axis_order must be a list of strict ints")
        if not _is_strict_int(base_raw) or not _is_strict_int(elem_raw):
            raise ValueError("base_offset and element_stride_bytes must be strict ints")
        if not isinstance(fields_raw, dict):
            raise ValueError("field_specs must be a dict")
        field_specs: dict[str, tuple[int, int]] = {}
        for k, v in fields_raw.items():
            if not isinstance(v, list) or len(v) != 2 or not (_is_strict_int(v[0]) and _is_strict_int(v[1])):
                raise ValueError(f"field_specs[{k!r}] must be [int, int]")
            field_specs[str(k)] = (int(v[0]), int(v[1]))
        return cls(
            layout_id=str(data["layout_id"]),
            shape=tuple(shape_raw),
            stride_bytes=tuple(stride_raw),
            axis_order=tuple(axis_raw),
            base_offset=base_raw,
            field_specs=field_specs,
            element_stride_bytes=elem_raw,
        )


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
        return {
            "stage": self.stage,
            "kernel_name": self.kernel_name,
            "workgroup_id": list(self.workgroup_id),
            "subgroup_id": int(self.subgroup_id),
            "lane_id": int(self.lane_id),
            "binding": int(self.binding),
            "logical_coord": list(self.logical_coord),
            "field_name": self.field_name,
            "byte_offset": int(self.byte_offset),
            "access_bytes": int(self.access_bytes),
            "source_loc": self.source_loc.to_dict(),
            "op": self.op,
            "predicate": bool(self.predicate),
            "unknown_op": self.unknown_op,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageAccessEvent":
        if not isinstance(data, dict):
            raise ValueError("StageAccessEvent must be a dict")
        wg_raw = data.get("workgroup_id")
        coord_raw = data.get("logical_coord")
        if not isinstance(wg_raw, list) or len(wg_raw) != 3 or not all(_is_strict_int(x) for x in wg_raw):
            raise ValueError("workgroup_id must be a 3-element list of strict ints")
        if not isinstance(coord_raw, list) or not all(_is_strict_int(x) for x in coord_raw):
            raise ValueError("logical_coord must be a list of strict ints")
        for key in ("subgroup_id", "lane_id", "binding", "byte_offset", "access_bytes"):
            if not _is_strict_int(data.get(key)):
                raise ValueError(f"{key} must be a strict int")
        pred_raw = data.get("predicate", True)
        if not _is_strict_bool(pred_raw):
            raise ValueError("predicate must be a strict bool")
        sl_raw = data.get("source_loc")
        if not isinstance(sl_raw, dict):
            raise ValueError("source_loc must be a dict")
        for sl_k in ("line",):
            if not _is_strict_int(sl_raw.get(sl_k)):
                raise ValueError(f"source_loc.{sl_k} must be a strict int")
        for sl_opt in ("col", "spv_id"):
            if sl_opt in sl_raw and not _is_strict_int(sl_raw.get(sl_opt)):
                raise ValueError(f"source_loc.{sl_opt} must be a strict int")
        return cls(
            stage=str(data["stage"]),
            kernel_name=str(data["kernel_name"]),
            workgroup_id=(wg_raw[0], wg_raw[1], wg_raw[2]),
            subgroup_id=int(data["subgroup_id"]),
            lane_id=int(data["lane_id"]),
            binding=int(data["binding"]),
            logical_coord=tuple(coord_raw),
            field_name=str(data["field_name"]),
            byte_offset=int(data["byte_offset"]),
            access_bytes=int(data["access_bytes"]),
            source_loc=SourceLocation.from_dict(sl_raw),
            op=str(data["op"]),
            predicate=pred_raw,
            unknown_op=data.get("unknown_op"),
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
        return {
            "contract_id": self.contract_id,
            "pipeline_class": self.pipeline_class,
            "producer_kernel": self.producer_kernel,
            "consumer_kernel": self.consumer_kernel,
            "producer_spv_sha256": self.producer_spv_sha256,
            "consumer_spv_sha256": self.consumer_spv_sha256,
            "producer_layout": self.producer_layout.to_dict(),
            "consumer_layout": self.consumer_layout.to_dict(),
            "buffer_byte_size": int(self.buffer_byte_size),
            "producer_events": [ev.to_dict() for ev in self.producer_events],
            "consumer_events": [ev.to_dict() for ev in self.consumer_events],
            "require_full_coverage": bool(self.require_full_coverage),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CrossStageContract":
        if not isinstance(data, dict):
            raise ValueError("CrossStageContract must be a dict")
        bad = _scan_forbidden_and_nonfinite(data)
        if bad:
            raise ValueError(f"Contract rejected ({bad[0][0]}): {bad[0][1]}")
        for req in (
            "contract_id",
            "pipeline_class",
            "producer_kernel",
            "consumer_kernel",
            "producer_layout",
            "consumer_layout",
            "buffer_byte_size",
            "producer_events",
            "consumer_events",
        ):
            if req not in data:
                raise ValueError(f"Missing required CrossStageContract field {req!r}")
        if not _is_strict_int(data["buffer_byte_size"]):
            raise ValueError("buffer_byte_size must be a strict int")
        req_cov = data.get("require_full_coverage", False)
        if not _is_strict_bool(req_cov):
            raise ValueError("require_full_coverage must be a strict bool")
        meta = data.get("metadata", {})
        if not isinstance(meta, dict):
            raise ValueError("metadata must be a dict")
        p_evs = data["producer_events"]
        c_evs = data["consumer_events"]
        if not isinstance(p_evs, list) or not isinstance(c_evs, list):
            raise ValueError("producer_events and consumer_events must be lists")
        return cls(
            contract_id=str(data["contract_id"]),
            pipeline_class=str(data["pipeline_class"]),
            producer_kernel=str(data["producer_kernel"]),
            consumer_kernel=str(data["consumer_kernel"]),
            producer_spv_sha256=data.get("producer_spv_sha256"),
            consumer_spv_sha256=data.get("consumer_spv_sha256"),
            producer_layout=LayoutDescriptor.from_dict(data["producer_layout"]),
            consumer_layout=LayoutDescriptor.from_dict(data["consumer_layout"]),
            buffer_byte_size=int(data["buffer_byte_size"]),
            producer_events=[StageAccessEvent.from_dict(ev) for ev in p_evs],
            consumer_events=[StageAccessEvent.from_dict(ev) for ev in c_evs],
            require_full_coverage=req_cov,
            metadata=dict(meta),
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
        return (
            self.code,
            self.verdict_impact,
            self.stage,
            self.kernel_name,
            self.workgroup_id,
            self.subgroup_id,
            self.lane_id,
            self.logical_coord,
            self.field_name,
            self.producer_byte_offset,
            self.consumer_byte_offset,
            self.access_bytes,
            (
                self.source_location.file,
                self.source_location.line,
                self.source_location.col,
                self.source_location.spv_id,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "verdict_impact": self.verdict_impact,
            "stage": self.stage,
            "kernel_name": self.kernel_name,
            "workgroup_id": list(self.workgroup_id),
            "subgroup_id": int(self.subgroup_id),
            "lane_id": int(self.lane_id),
            "logical_coord": list(self.logical_coord),
            "field_name": self.field_name,
            "producer_byte_offset": None if self.producer_byte_offset is None else int(self.producer_byte_offset),
            "consumer_byte_offset": None if self.consumer_byte_offset is None else int(self.consumer_byte_offset),
            "access_bytes": int(self.access_bytes),
            "source_location": self.source_location.to_dict(),
            "message": self.message,
        }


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
        return {
            "verdict": self.verdict,
            "issues": [iss.to_dict() for iss in self.issues],
            "checker": self.checker,
            "holds_par_eq": bool(self.holds_par_eq),
            "issues_with_eq": bool(self.issues_with_eq),
            "checked_producer_events": int(self.checked_producer_events),
            "checked_consumer_events": int(self.checked_consumer_events),
        }


def _contract_loc(contract: CrossStageContract) -> SourceLocation:
    return SourceLocation(file=f"{contract.producer_kernel}->{contract.consumer_kernel}", line=1, col=1, spv_id=0)


def _compute_verdict(issues: list[CrossStageIssue]) -> str:
    if any(i.verdict_impact == "failed" for i in issues):
        return "failed"
    if any(i.verdict_impact == "unsupported" for i in issues):
        return "unsupported"
    return "proved"


def _validate_raw_contract_object(contract: CrossStageContract, issues: list[CrossStageIssue]) -> bool:
    loc = _contract_loc(contract)
    ok = True
    raw_scan: list[tuple[str, str]] = []
    raw_scan.extend(_scan_forbidden_and_nonfinite(contract.metadata, "metadata"))
    raw_scan.extend(_scan_forbidden_and_nonfinite(contract.producer_layout.field_specs, "producer_layout.field_specs"))
    raw_scan.extend(_scan_forbidden_and_nonfinite(contract.consumer_layout.field_specs, "consumer_layout.field_specs"))
    for idx, ev in enumerate(contract.producer_events):
        raw_scan.extend(_scan_forbidden_and_nonfinite(ev.logical_coord, f"producer_events[{idx}].logical_coord"))
    for idx, ev in enumerate(contract.consumer_events):
        raw_scan.extend(_scan_forbidden_and_nonfinite(ev.logical_coord, f"consumer_events[{idx}].logical_coord"))
    for code, msg in raw_scan:
        issues.append(CrossStageIssue(
            code=code,
            verdict_impact="failed",
            stage="contract",
            kernel_name=contract.contract_id,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=None,
            consumer_byte_offset=None,
            access_bytes=0,
            source_location=loc,
            message=msg,
        ))
        ok = False

    if not _is_strict_int(contract.buffer_byte_size) or contract.buffer_byte_size <= 0:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_SCHEMA",
            verdict_impact="failed",
            stage="contract",
            kernel_name=contract.contract_id,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=None,
            consumer_byte_offset=None,
            access_bytes=0,
            source_location=loc,
            message=f"Invalid buffer_byte_size: {contract.buffer_byte_size!r}",
        ))
        ok = False

    if not _is_strict_bool(contract.require_full_coverage):
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_SCHEMA",
            verdict_impact="failed",
            stage="contract",
            kernel_name=contract.contract_id,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=None,
            consumer_byte_offset=None,
            access_bytes=0,
            source_location=loc,
            message="require_full_coverage must be a strict bool",
        ))
        ok = False

    for sha_label, sha_val in (
        ("producer_spv_sha256", contract.producer_spv_sha256),
        ("consumer_spv_sha256", contract.consumer_spv_sha256),
    ):
        if sha_val is not None:
            if not isinstance(sha_val, str) or len(sha_val) != 64 or any(c not in "0123456789abcdef" for c in sha_val):
                issues.append(CrossStageIssue(
                    code="ERR_CROSS_STAGE_SCHEMA",
                    verdict_impact="failed",
                    stage="contract",
                    kernel_name=contract.contract_id,
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    logical_coord=(),
                    field_name="",
                    producer_byte_offset=None,
                    consumer_byte_offset=None,
                    access_bytes=0,
                    source_location=loc,
                    message=f"Invalid {sha_label}: {sha_val!r}",
                ))
                ok = False

    return ok


def _validate_event_fields(
    ev: StageAccessEvent,
    expected_stage: str,
    issues: list[CrossStageIssue],
) -> bool:
    bad_msgs: list[str] = []
    if ev.stage != expected_stage or ev.stage not in VALID_STAGES:
        bad_msgs.append(f"event stage {ev.stage!r} != expected {expected_stage!r}")
    if ev.op != VALID_STAGE_OPS[expected_stage]:
        bad_msgs.append(f"event op {ev.op!r} != expected {VALID_STAGE_OPS[expected_stage]!r}")
    if not _is_strict_bool(ev.predicate):
        bad_msgs.append("predicate must be strict bool")
    if not (
        isinstance(ev.workgroup_id, tuple)
        and len(ev.workgroup_id) == 3
        and all(_is_strict_int(v) and v >= 0 for v in ev.workgroup_id)
    ):
        bad_msgs.append("workgroup_id must be 3 non-negative strict ints")
    for name, val, min_v in (
        ("subgroup_id", ev.subgroup_id, 0),
        ("lane_id", ev.lane_id, 0),
        ("binding", ev.binding, 0),
        ("byte_offset", ev.byte_offset, 0),
        ("access_bytes", ev.access_bytes, 1),
        ("source_loc.line", ev.source_loc.line, 0),
        ("source_loc.col", ev.source_loc.col, 0),
        ("source_loc.spv_id", ev.source_loc.spv_id, 0),
    ):
        if not _is_strict_int(val) or int(val) < min_v:
            bad_msgs.append(f"{name}={val!r} invalid (expected strict int >= {min_v})")
    if not isinstance(ev.logical_coord, tuple) or not all(_is_strict_int(c) for c in ev.logical_coord):
        bad_msgs.append("logical_coord must be tuple of strict ints")
    if not isinstance(ev.field_name, str) or not ev.field_name:
        bad_msgs.append("field_name must be a non-empty string")
    if bad_msgs:
        safe_wg = ev.workgroup_id if isinstance(ev.workgroup_id, tuple) and len(ev.workgroup_id) == 3 and all(_is_strict_int(x) for x in ev.workgroup_id) else (0, 0, 0)
        safe_sg = int(ev.subgroup_id) if _is_strict_int(ev.subgroup_id) else 0
        safe_lane = int(ev.lane_id) if _is_strict_int(ev.lane_id) else 0
        safe_off = int(ev.byte_offset) if _is_strict_int(ev.byte_offset) else 0
        safe_bytes = int(ev.access_bytes) if _is_strict_int(ev.access_bytes) else 0
        safe_coord = tuple(int(c) for c in ev.logical_coord) if isinstance(ev.logical_coord, tuple) and all(_is_strict_int(c) for c in ev.logical_coord) else ()
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_SCHEMA",
            verdict_impact="failed",
            stage=expected_stage,
            kernel_name=str(ev.kernel_name),
            workgroup_id=safe_wg,
            subgroup_id=safe_sg,
            lane_id=safe_lane,
            logical_coord=safe_coord,
            field_name=str(ev.field_name),
            producer_byte_offset=safe_off if expected_stage == "producer" else None,
            consumer_byte_offset=safe_off if expected_stage == "consumer" else None,
            access_bytes=safe_bytes,
            source_location=ev.source_loc,
            message="; ".join(bad_msgs),
        ))
        return False
    return True


def _compare_layouts_cute(
    prod: LayoutDescriptor,
    cons: LayoutDescriptor,
    kernel_pair: str,
    loc: SourceLocation,
    issues: list[CrossStageIssue],
) -> tuple[bool, bool]:
    """Compare producer and consumer CuTe descriptors without mutating objects."""
    p_errs = prod.validate()
    c_errs = cons.validate()
    if p_errs:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_LAYOUT_INVALID",
            verdict_impact="failed",
            stage="producer",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=prod.base_offset if _is_strict_int(prod.base_offset) else None,
            consumer_byte_offset=None,
            access_bytes=0,
            source_location=loc,
            message="Producer layout invalid: " + "; ".join(p_errs),
        ))
    if c_errs:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_LAYOUT_INVALID",
            verdict_impact="failed",
            stage="consumer",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=None,
            consumer_byte_offset=cons.base_offset if _is_strict_int(cons.base_offset) else None,
            access_bytes=0,
            source_location=loc,
            message="Consumer layout invalid: " + "; ".join(c_errs),
        ))
    if p_errs or c_errs:
        return (not p_errs, not c_errs)

    if prod.shape != cons.shape:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_SHAPE_MISMATCH",
            verdict_impact="failed",
            stage="contract",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=prod.base_offset,
            consumer_byte_offset=cons.base_offset,
            access_bytes=0,
            source_location=loc,
            message=f"Shape mismatch: producer={prod.shape} != consumer={cons.shape}",
        ))
    if prod.axis_order != cons.axis_order:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_TRANSPOSE_MISMATCH",
            verdict_impact="failed",
            stage="contract",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=prod.base_offset,
            consumer_byte_offset=cons.base_offset,
            access_bytes=0,
            source_location=loc,
            message=f"Axis-order (transpose) mismatch: producer={prod.axis_order} != consumer={cons.axis_order}",
        ))
    if prod.stride_bytes != cons.stride_bytes:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_STRIDE_MISMATCH",
            verdict_impact="failed",
            stage="contract",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=prod.base_offset,
            consumer_byte_offset=cons.base_offset,
            access_bytes=0,
            source_location=loc,
            message=f"Stride mismatch: producer={prod.stride_bytes} != consumer={cons.stride_bytes}",
        ))
    if prod.base_offset != cons.base_offset:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_OFFSET_MISMATCH",
            verdict_impact="failed",
            stage="contract",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=prod.base_offset,
            consumer_byte_offset=cons.base_offset,
            access_bytes=0,
            source_location=loc,
            message=f"Base offset mismatch: producer={prod.base_offset} != consumer={cons.base_offset}",
        ))
    if prod.element_stride_bytes != cons.element_stride_bytes or prod.field_specs != cons.field_specs:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_FIELD_MISMATCH",
            verdict_impact="failed",
            stage="contract",
            kernel_name=kernel_pair,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=prod.base_offset,
            consumer_byte_offset=cons.base_offset,
            access_bytes=max(prod.element_stride_bytes, cons.element_stride_bytes),
            source_location=loc,
            message=(
                f"Record field/element-stride mismatch: "
                f"producer=({prod.element_stride_bytes}B, {sorted(prod.field_specs.items())}) vs "
                f"consumer=({cons.element_stride_bytes}B, {sorted(cons.field_specs.items())})"
            ),
        ))
    return (True, True)


def _check_single_event_bounds_and_layout(
    ev: StageAccessEvent,
    stage: str,
    layout: LayoutDescriptor,
    layout_valid: bool,
    buffer_byte_size: int,
    issues: list[CrossStageIssue],
) -> None:
    prod_off = ev.byte_offset if stage == "producer" else None
    cons_off = ev.byte_offset if stage == "consumer" else None
    if _is_strict_int(buffer_byte_size) and buffer_byte_size > 0 and (ev.byte_offset + ev.access_bytes > buffer_byte_size):
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_OOB",
            verdict_impact="failed",
            stage=stage,
            kernel_name=ev.kernel_name,
            workgroup_id=ev.workgroup_id,
            subgroup_id=ev.subgroup_id,
            lane_id=ev.lane_id,
            logical_coord=ev.logical_coord,
            field_name=ev.field_name,
            producer_byte_offset=prod_off,
            consumer_byte_offset=cons_off,
            access_bytes=ev.access_bytes,
            source_location=ev.source_loc,
            message=(
                f"{stage} access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) "
                f"exceeds buffer_byte_size={buffer_byte_size}"
            ),
        ))
    if layout_valid:
        try:
            exp_off, exp_w = layout.coord_to_byte_span(ev.logical_coord, ev.field_name)
        except ValueError as exc:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_LAYOUT_EVENT_DRIFT",
                verdict_impact="failed",
                stage=stage,
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=prod_off,
                consumer_byte_offset=cons_off,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"{stage} coordinate/field invalid for layout {layout.layout_id!r}: {exc}",
            ))
        else:
            if (ev.byte_offset, ev.access_bytes) != (exp_off, exp_w):
                issues.append(CrossStageIssue(
                    code="ERR_CROSS_STAGE_LAYOUT_EVENT_DRIFT",
                    verdict_impact="failed",
                    stage=stage,
                    kernel_name=ev.kernel_name,
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    logical_coord=ev.logical_coord,
                    field_name=ev.field_name,
                    producer_byte_offset=prod_off,
                    consumer_byte_offset=cons_off,
                    access_bytes=ev.access_bytes,
                    source_location=ev.source_loc,
                    message=(
                        f"{stage} event span ({ev.byte_offset}, {ev.access_bytes}B) != "
                        f"layout map ({exp_off}, {exp_w}B)"
                    ),
                ))


def verify_cross_stage_fast(contract: CrossStageContract) -> CrossStageVerificationResult:
    """
    Fast path: coordinate-map join + sorted producer byte-interval overlap tree.
    """
    issues: list[CrossStageIssue] = []
    loc = _contract_loc(contract)
    _validate_raw_contract_object(contract, issues)

    if contract.pipeline_class not in CROSS_STAGE_CLASSES:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_UNSUPPORTED_CLASS",
            verdict_impact="unsupported",
            stage="contract",
            kernel_name=contract.contract_id,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=None,
            consumer_byte_offset=None,
            access_bytes=0,
            source_location=loc,
            message=f"Unsupported cross-stage pipeline_class {contract.pipeline_class!r}",
        ))
        issues.sort(key=lambda i: i.canonical_key())
        return CrossStageVerificationResult(
            verdict="unsupported",
            issues=tuple(issues),
            checker="verify_cross_stage_fast",
            holds_par_eq=False,
            issues_with_eq=False,
            checked_producer_events=0,
            checked_consumer_events=0,
        )

    p_valid, c_valid = _compare_layouts_cute(
        contract.producer_layout,
        contract.consumer_layout,
        f"{contract.producer_kernel}->{contract.consumer_kernel}",
        loc,
        issues,
    )

    if _is_strict_int(contract.buffer_byte_size) and contract.buffer_byte_size > 0:
        if p_valid and contract.producer_layout.max_byte_extent() > contract.buffer_byte_size:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_OOB",
                verdict_impact="failed",
                stage="producer",
                kernel_name=contract.producer_kernel,
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                logical_coord=(),
                field_name="",
                producer_byte_offset=contract.producer_layout.max_byte_extent(),
                consumer_byte_offset=None,
                access_bytes=0,
                source_location=loc,
                message=(
                    f"Producer layout extent {contract.producer_layout.max_byte_extent()} "
                    f"> buffer_byte_size {contract.buffer_byte_size}"
                ),
            ))
        if c_valid and contract.consumer_layout.max_byte_extent() > contract.buffer_byte_size:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_OOB",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=contract.consumer_kernel,
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                logical_coord=(),
                field_name="",
                producer_byte_offset=None,
                consumer_byte_offset=contract.consumer_layout.max_byte_extent(),
                access_bytes=0,
                source_location=loc,
                message=(
                    f"Consumer layout extent {contract.consumer_layout.max_byte_extent()} "
                    f"> buffer_byte_size {contract.buffer_byte_size}"
                ),
            ))

    prod_by_coord: dict[tuple[tuple[int, ...], str], StageAccessEvent] = {}
    prod_intervals: list[tuple[int, int, tuple[tuple[int, ...], str]]] = []
    unknown_coords: set[tuple[tuple[int, ...], str]] = set()
    checked_p = 0
    for ev in contract.producer_events:
        if not _validate_event_fields(ev, "producer", issues):
            continue
        if not ev.predicate:
            continue
        checked_p += 1
        if ev.unknown_op is not None:
            unknown_coords.add((ev.logical_coord, ev.field_name))
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_UNKNOWN_OP",
                verdict_impact="unsupported",
                stage="producer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=ev.byte_offset,
                consumer_byte_offset=None,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Unsupported producer op {ev.unknown_op!r}",
            ))
            continue
        _check_single_event_bounds_and_layout(
            ev, "producer", contract.producer_layout, p_valid, contract.buffer_byte_size, issues
        )
        ckey = (ev.logical_coord, ev.field_name)
        span_lo = ev.byte_offset
        span_hi = ev.byte_offset + ev.access_bytes
        overlap = any(span_hi > o_lo and o_hi > span_lo for o_lo, o_hi, _ in prod_intervals)
        if ckey in prod_by_coord or overlap:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_PRODUCER_CONFLICT",
                verdict_impact="failed",
                stage="producer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=ev.byte_offset,
                consumer_byte_offset=None,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Conflicting producer write for coord={ev.logical_coord} field={ev.field_name!r} at [{span_lo}, {span_hi})",
            ))
        else:
            prod_by_coord[ckey] = ev
            prod_intervals.append((span_lo, span_hi, ckey))

    consumed_keys: set[tuple[tuple[int, ...], str]] = set()
    checked_c = 0
    for ev in contract.consumer_events:
        if not _validate_event_fields(ev, "consumer", issues):
            continue
        if not ev.predicate:
            continue
        checked_c += 1
        if ev.unknown_op is not None:
            unknown_coords.add((ev.logical_coord, ev.field_name))
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_UNKNOWN_OP",
                verdict_impact="unsupported",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=None,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Unsupported consumer op {ev.unknown_op!r}",
            ))
            continue
        _check_single_event_bounds_and_layout(
            ev, "consumer", contract.consumer_layout, c_valid, contract.buffer_byte_size, issues
        )
        ckey = (ev.logical_coord, ev.field_name)
        prod_ev = prod_by_coord.get(ckey)
        if prod_ev is None:
            if ckey in unknown_coords:
                continue
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_UNPRODUCED_READ",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=None,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Consumer read has no matching producer store for coord={ev.logical_coord} field={ev.field_name!r}",
            ))
            continue
        consumed_keys.add(ckey)
        if ev.byte_offset != prod_ev.byte_offset:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_BYTE_OFFSET_MISMATCH",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=prod_ev.byte_offset,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=(
                    f"Cross-stage byte offset mismatch for coord={ev.logical_coord} field={ev.field_name!r}: "
                    f"producer={prod_ev.byte_offset} != consumer={ev.byte_offset}"
                ),
            ))
        if ev.access_bytes != prod_ev.access_bytes:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_ACCESS_WIDTH_MISMATCH",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=prod_ev.byte_offset,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=(
                    f"Cross-stage access width mismatch for coord={ev.logical_coord} field={ev.field_name!r}: "
                    f"producer={prod_ev.access_bytes}B != consumer={ev.access_bytes}B"
                ),
            ))

    if _is_strict_bool(contract.require_full_coverage) and contract.require_full_coverage:
        for ckey, prod_ev in prod_by_coord.items():
            if ckey not in consumed_keys and ckey not in unknown_coords:
                issues.append(CrossStageIssue(
                    code="ERR_CROSS_STAGE_UNCONSUMED_WRITE",
                    verdict_impact="failed",
                    stage="producer",
                    kernel_name=prod_ev.kernel_name,
                    workgroup_id=prod_ev.workgroup_id,
                    subgroup_id=prod_ev.subgroup_id,
                    lane_id=prod_ev.lane_id,
                    logical_coord=prod_ev.logical_coord,
                    field_name=prod_ev.field_name,
                    producer_byte_offset=prod_ev.byte_offset,
                    consumer_byte_offset=None,
                    access_bytes=prod_ev.access_bytes,
                    source_location=prod_ev.source_loc,
                    message=f"Producer write coord={prod_ev.logical_coord} field={prod_ev.field_name!r} never consumed",
                ))

    issues.sort(key=lambda i: i.canonical_key())
    return CrossStageVerificationResult(
        verdict=_compute_verdict(issues),
        issues=tuple(issues),
        checker="verify_cross_stage_fast",
        holds_par_eq=False,
        issues_with_eq=False,
        checked_producer_events=checked_p,
        checked_consumer_events=checked_c,
    )


def verify_cross_stage_reference(contract: CrossStageContract) -> CrossStageVerificationResult:
    """
    Independent reference path: per-byte ownership simulation across [0, buffer_byte_size)
    combined with explicit coordinate-table verification.
    """
    issues: list[CrossStageIssue] = []
    loc = _contract_loc(contract)
    _validate_raw_contract_object(contract, issues)

    if contract.pipeline_class not in CROSS_STAGE_CLASSES:
        issues.append(CrossStageIssue(
            code="ERR_CROSS_STAGE_UNSUPPORTED_CLASS",
            verdict_impact="unsupported",
            stage="contract",
            kernel_name=contract.contract_id,
            workgroup_id=(0, 0, 0),
            subgroup_id=0,
            lane_id=0,
            logical_coord=(),
            field_name="",
            producer_byte_offset=None,
            consumer_byte_offset=None,
            access_bytes=0,
            source_location=loc,
            message=f"Unsupported cross-stage pipeline_class {contract.pipeline_class!r}",
        ))
        issues.sort(key=lambda i: i.canonical_key())
        return CrossStageVerificationResult(
            verdict="unsupported",
            issues=tuple(issues),
            checker="verify_cross_stage_reference",
            holds_par_eq=False,
            issues_with_eq=False,
            checked_producer_events=0,
            checked_consumer_events=0,
        )

    p_valid, c_valid = _compare_layouts_cute(
        contract.producer_layout,
        contract.consumer_layout,
        f"{contract.producer_kernel}->{contract.consumer_kernel}",
        loc,
        issues,
    )

    if _is_strict_int(contract.buffer_byte_size) and contract.buffer_byte_size > 0:
        if p_valid and contract.producer_layout.max_byte_extent() > contract.buffer_byte_size:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_OOB",
                verdict_impact="failed",
                stage="producer",
                kernel_name=contract.producer_kernel,
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                logical_coord=(),
                field_name="",
                producer_byte_offset=contract.producer_layout.max_byte_extent(),
                consumer_byte_offset=None,
                access_bytes=0,
                source_location=loc,
                message=(
                    f"Producer layout extent {contract.producer_layout.max_byte_extent()} "
                    f"> buffer_byte_size {contract.buffer_byte_size}"
                ),
            ))
        if c_valid and contract.consumer_layout.max_byte_extent() > contract.buffer_byte_size:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_OOB",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=contract.consumer_kernel,
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                logical_coord=(),
                field_name="",
                producer_byte_offset=None,
                consumer_byte_offset=contract.consumer_layout.max_byte_extent(),
                access_bytes=0,
                source_location=loc,
                message=(
                    f"Consumer layout extent {contract.consumer_layout.max_byte_extent()} "
                    f"> buffer_byte_size {contract.buffer_byte_size}"
                ),
            ))

    # Reference model: explicit per-byte provenance table + coordinate ownership
    byte_provenance: dict[int, tuple[tuple[int, ...], str, int, StageAccessEvent]] = {}
    written_coords: dict[tuple[tuple[int, ...], str], StageAccessEvent] = {}
    unknown_coords_ref: set[tuple[tuple[int, ...], str]] = set()
    checked_p = 0
    for ev in contract.producer_events:
        if not _validate_event_fields(ev, "producer", issues):
            continue
        if not ev.predicate:
            continue
        checked_p += 1
        if ev.unknown_op is not None:
            unknown_coords_ref.add((ev.logical_coord, ev.field_name))
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_UNKNOWN_OP",
                verdict_impact="unsupported",
                stage="producer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=ev.byte_offset,
                consumer_byte_offset=None,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Unsupported producer op {ev.unknown_op!r}",
            ))
            continue
        _check_single_event_bounds_and_layout(
            ev, "producer", contract.producer_layout, p_valid, contract.buffer_byte_size, issues
        )
        ckey = (ev.logical_coord, ev.field_name)
        conflict = ckey in written_coords
        if not conflict:
            for b in range(ev.byte_offset, ev.byte_offset + ev.access_bytes):
                if b in byte_provenance:
                    conflict = True
                    break
        if conflict:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_PRODUCER_CONFLICT",
                verdict_impact="failed",
                stage="producer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=ev.byte_offset,
                consumer_byte_offset=None,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=(
                    f"Conflicting producer write for coord={ev.logical_coord} field={ev.field_name!r} "
                    f"at [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes})"
                ),
            ))
        else:
            written_coords[ckey] = ev
            for rel_b in range(ev.access_bytes):
                byte_provenance[ev.byte_offset + rel_b] = (ev.logical_coord, ev.field_name, rel_b, ev)

    # Reconstruct per-coord byte extents purely from byte_provenance
    coord_byte_bounds: dict[tuple[tuple[int, ...], str], tuple[int, int, StageAccessEvent]] = {}
    for addr, (b_coord, b_field, _rel_b, b_ev) in byte_provenance.items():
        ckey = (b_coord, b_field)
        if ckey not in coord_byte_bounds:
            coord_byte_bounds[ckey] = (addr, addr + 1, b_ev)
        else:
            lo, hi, ref_ev = coord_byte_bounds[ckey]
            coord_byte_bounds[ckey] = (min(lo, addr), max(hi, addr + 1), ref_ev)

    consumed_by_ref: set[tuple[tuple[int, ...], str]] = set()
    checked_c = 0
    for ev in contract.consumer_events:
        if not _validate_event_fields(ev, "consumer", issues):
            continue
        if not ev.predicate:
            continue
        checked_c += 1
        if ev.unknown_op is not None:
            unknown_coords_ref.add((ev.logical_coord, ev.field_name))
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_UNKNOWN_OP",
                verdict_impact="unsupported",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=None,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Unsupported consumer op {ev.unknown_op!r}",
            ))
            continue
        _check_single_event_bounds_and_layout(
            ev, "consumer", contract.consumer_layout, c_valid, contract.buffer_byte_size, issues
        )
        ckey = (ev.logical_coord, ev.field_name)
        if ckey not in coord_byte_bounds:
            if ckey in unknown_coords_ref:
                continue
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_UNPRODUCED_READ",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=None,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=f"Consumer read has no matching producer store for coord={ev.logical_coord} field={ev.field_name!r}",
            ))
            continue
        consumed_by_ref.add(ckey)
        prod_lo, prod_hi, _prod_ev = coord_byte_bounds[ckey]
        prod_width = prod_hi - prod_lo

        byte_offset_mismatch = ev.byte_offset != prod_lo
        if not byte_offset_mismatch:
            for rel_b in range(ev.access_bytes):
                slot = byte_provenance.get(ev.byte_offset + rel_b)
                if slot is None or slot[0] != ev.logical_coord or slot[1] != ev.field_name or slot[2] != rel_b:
                    byte_offset_mismatch = True
                    break
        if byte_offset_mismatch:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_BYTE_OFFSET_MISMATCH",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=prod_lo,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=(
                    f"Cross-stage byte offset mismatch for coord={ev.logical_coord} field={ev.field_name!r}: "
                    f"producer={prod_lo} != consumer={ev.byte_offset}"
                ),
            ))
        if ev.access_bytes != prod_width:
            issues.append(CrossStageIssue(
                code="ERR_CROSS_STAGE_ACCESS_WIDTH_MISMATCH",
                verdict_impact="failed",
                stage="consumer",
                kernel_name=ev.kernel_name,
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                logical_coord=ev.logical_coord,
                field_name=ev.field_name,
                producer_byte_offset=prod_lo,
                consumer_byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                source_location=ev.source_loc,
                message=(
                    f"Cross-stage access width mismatch for coord={ev.logical_coord} field={ev.field_name!r}: "
                    f"producer={prod_width}B != consumer={ev.access_bytes}B"
                ),
            ))

    if _is_strict_bool(contract.require_full_coverage) and contract.require_full_coverage:
        for ckey, (prod_lo, prod_hi, prod_ev) in coord_byte_bounds.items():
            if ckey not in consumed_by_ref and ckey not in unknown_coords_ref:
                issues.append(CrossStageIssue(
                    code="ERR_CROSS_STAGE_UNCONSUMED_WRITE",
                    verdict_impact="failed",
                    stage="producer",
                    kernel_name=prod_ev.kernel_name,
                    workgroup_id=prod_ev.workgroup_id,
                    subgroup_id=prod_ev.subgroup_id,
                    lane_id=prod_ev.lane_id,
                    logical_coord=prod_ev.logical_coord,
                    field_name=prod_ev.field_name,
                    producer_byte_offset=prod_lo,
                    consumer_byte_offset=None,
                    access_bytes=prod_hi - prod_lo,
                    source_location=prod_ev.source_loc,
                    message=f"Producer write coord={prod_ev.logical_coord} field={prod_ev.field_name!r} never consumed",
                ))

    issues.sort(key=lambda i: i.canonical_key())
    return CrossStageVerificationResult(
        verdict=_compute_verdict(issues),
        issues=tuple(issues),
        checker="verify_cross_stage_reference",
        holds_par_eq=False,
        issues_with_eq=False,
        checked_producer_events=checked_p,
        checked_consumer_events=checked_c,
    )


def verify_cross_stage(contract: CrossStageContract) -> CrossStageVerificationResult:
    """
    Dual-path cross-stage verification enforcing 100% agreement between fast
    coordinate join and reference byte-provenance simulation.
    """
    fast_res = verify_cross_stage_fast(contract)
    ref_res = verify_cross_stage_reference(contract)

    holds_par_eq = fast_res.verdict == ref_res.verdict
    fast_keys = [i.canonical_key() for i in fast_res.issues]
    ref_keys = [i.canonical_key() for i in ref_res.issues]
    issues_with_eq = fast_keys == ref_keys

    if not (holds_par_eq and issues_with_eq):
        raise VerifierDiscrepancyError(
            f"Cross-stage dual-path discrepancy: fast={fast_res.verdict} ({len(fast_keys)} issues) "
            f"vs ref={ref_res.verdict} ({len(ref_keys)} issues)"
        )
    if fast_res.verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict: {fast_res.verdict!r}")

    return CrossStageVerificationResult(
        verdict=fast_res.verdict,
        issues=fast_res.issues,
        checker="dual(verify_cross_stage_fast,verify_cross_stage_reference)",
        holds_par_eq=True,
        issues_with_eq=True,
        checked_producer_events=fast_res.checked_producer_events,
        checked_consumer_events=fast_res.checked_consumer_events,
    )


def build_cross_stage_certificate(
    contract: CrossStageContract,
    result: CrossStageVerificationResult | None = None,
) -> dict[str, Any]:
    res = verify_cross_stage(contract) if result is None else result
    if res.verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid cross-stage verdict {res.verdict!r}")
    try:
        contract_sha: str | None = _sha256_canonical(contract.to_dict())
    except (TypeError, ValueError):
        contract_sha = None
    body: dict[str, Any] = {
        "schema": CROSS_STAGE_SCHEMA_V1,
        "contract_id": contract.contract_id,
        "pipeline_class": contract.pipeline_class,
        "producer_kernel": contract.producer_kernel,
        "consumer_kernel": contract.consumer_kernel,
        "producer_spv_sha256": contract.producer_spv_sha256,
        "consumer_spv_sha256": contract.consumer_spv_sha256,
        "verdict": res.verdict,
        "holds_par_eq": bool(res.holds_par_eq),
        "issues_with_eq": bool(res.issues_with_eq),
        "checker": res.checker,
        "checked_producer_events": int(res.checked_producer_events),
        "checked_consumer_events": int(res.checked_consumer_events),
        "contract_sha256": contract_sha,
        "issues_count": len(res.issues),
        "issues": [i.to_dict() for i in res.issues],
    }
    body["cert_sha256"] = _sha256_canonical(body)
    return body


def verify_cross_stage_certificate(cert: Any) -> bool:
    if not isinstance(cert, dict):
        return False
    if _scan_forbidden_and_nonfinite(cert):
        return False
    if cert.get("schema") != CROSS_STAGE_SCHEMA_V1:
        return False
    if cert.get("verdict") not in VALID_VERDICTS:
        return False
    expected_sha = cert.get("cert_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    body = {k: v for k, v in cert.items() if k != "cert_sha256"}
    try:
        actual_sha = _sha256_canonical(body)
    except (TypeError, ValueError):
        return False
    if actual_sha != expected_sha:
        return False
    issues = cert.get("issues", [])
    if not isinstance(issues, list) or len(issues) != cert.get("issues_count"):
        return False
    has_fail = any(isinstance(i, dict) and i.get("verdict_impact") == "failed" for i in issues)
    has_unsup = any(isinstance(i, dict) and i.get("verdict_impact") == "unsupported" for i in issues)
    expected_verdict = "failed" if has_fail else ("unsupported" if has_unsup else "proved")
    return cert.get("verdict") == expected_verdict


# =============================================================================
# REAL SANDRUNE PIPELINE CONTRACT BUILDERS
# =============================================================================


def build_q1_0_planes_contract(
    num_planes: int = 8,
    n_cols: int = 2,
    n_blocks: int = 4,
    consumer_kind: str = "mul_mat_vec_q1_0_pc",
) -> CrossStageContract:
    """
    Construct exact coordinate-to-byte agreement contract between
    `quantize_q1_0_planes.comp` and `mul_mat_vec_q1_0_pc.comp` / `mul_mm_q1_0_pc.comp`.
    """
    if num_planes not in (4, 6, 8):
        raise ValueError(f"Unsupported NUM_PLANES={num_planes}; expected 4, 6, or 8")
    if consumer_kind not in ("mul_mat_vec_q1_0_pc", "mul_mm_q1_0_pc"):
        raise ValueError(f"Unsupported Q1_0 consumer_kind={consumer_kind!r}")

    if num_planes == 8:
        blk_bytes = 9 * 16
        field_specs = {
            "plane_lo_0": (0, 16),
            "plane_hi_0": (16, 16),
            "plane_lo_1": (32, 16),
            "plane_hi_1": (48, 16),
            "plane_lo_2": (64, 16),
            "plane_hi_2": (80, 16),
            "plane_lo_3": (96, 16),
            "plane_hi_3": (112, 16),
            "meta": (128, 16),
        }
        prod_line, cons_line = 177, (62 if consumer_kind == "mul_mat_vec_q1_0_pc" else 165)
    elif num_planes == 6:
        blk_bytes = 7 * 16
        field_specs = {
            "plane_hi_0": (0, 16),
            "plane_hi_1": (16, 16),
            "plane_hi_2": (32, 16),
            "plane_hi_3": (48, 16),
            "plane_p23_0": (64, 16),
            "plane_p23_1": (80, 16),
            "meta": (96, 16),
        }
        prod_line, cons_line = 196, (57 if consumer_kind == "mul_mat_vec_q1_0_pc" else 165)
    else:
        blk_bytes = 5 * 16
        field_specs = {
            "plane_hi_0": (0, 16),
            "plane_hi_1": (16, 16),
            "plane_hi_2": (32, 16),
            "plane_hi_3": (48, 16),
            "meta": (64, 16),
        }
        prod_line, cons_line = 205, (54 if consumer_kind == "mul_mat_vec_q1_0_pc" else 165)

    shape = (n_cols, n_blocks)
    stride_bytes = (n_blocks * blk_bytes, blk_bytes)
    layout_id = f"q1_0_planes_B{num_planes}"
    prod_layout = LayoutDescriptor(
        layout_id=layout_id,
        shape=shape,
        stride_bytes=stride_bytes,
        axis_order=(0, 1),
        base_offset=0,
        field_specs=field_specs,
        element_stride_bytes=blk_bytes,
    )
    cons_layout = LayoutDescriptor(
        layout_id=layout_id,
        shape=shape,
        stride_bytes=stride_bytes,
        axis_order=(0, 1),
        base_offset=0,
        field_specs=dict(field_specs),
        element_stride_bytes=blk_bytes,
    )

    prod_events: list[StageAccessEvent] = []
    cons_events: list[StageAccessEvent] = []
    for col in range(n_cols):
        for ib in range(n_blocks):
            coord = (col, ib)
            for fname in field_specs:
                off, width = prod_layout.coord_to_byte_span(coord, fname)
                prod_events.append(StageAccessEvent(
                    stage="producer",
                    kernel_name="quantize_q1_0_planes",
                    workgroup_id=(col * n_blocks + ib, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    binding=1,
                    logical_coord=coord,
                    field_name=fname,
                    byte_offset=off,
                    access_bytes=width,
                    source_loc=SourceLocation("quantize_q1_0_planes.comp", prod_line, 21, 100),
                    op="store",
                ))
                cons_events.append(StageAccessEvent(
                    stage="consumer",
                    kernel_name=consumer_kind,
                    workgroup_id=(col, 0, 0),
                    subgroup_id=0,
                    lane_id=(ib % 4) * 8,
                    binding=1,
                    logical_coord=coord,
                    field_name=fname,
                    byte_offset=off,
                    access_bytes=width,
                    source_loc=SourceLocation(f"{consumer_kind}.comp", cons_line, 13, 200),
                    op="load",
                ))

    return CrossStageContract(
        contract_id=f"quantize_q1_0_planes->{consumer_kind}:B{num_planes}",
        pipeline_class="q1_0_planes",
        producer_kernel="quantize_q1_0_planes",
        consumer_kernel=consumer_kind,
        producer_spv_sha256="1" * 64,
        consumer_spv_sha256="2" * 64,
        producer_layout=prod_layout,
        consumer_layout=cons_layout,
        buffer_byte_size=n_cols * n_blocks * blk_bytes,
        producer_events=prod_events,
        consumer_events=cons_events,
        require_full_coverage=True,
        metadata={"num_planes": num_planes},
    )


def build_copy_to_quant_fa_contract(
    quant_type: str = "q4_0",
    n_heads: int = 2,
    n_rows: int = 4,
    head_dim: int = 128,
) -> CrossStageContract:
    """
    Construct exact coordinate-to-byte agreement contract between
    `copy_to_quant.comp` (AoS KV writer) and `flash_attn.comp` / `flash_attn_dequant.glsl`.
    """
    if head_dim % 32 != 0:
        raise ValueError("head_dim must be a multiple of 32")
    n_blks = head_dim // 32
    table: dict[str, tuple[int, dict[str, tuple[int, int]], int]] = {
        "q4_0": (18, {"d": (0, 2), "qs": (2, 16)}, 57),
        "q4_1": (20, {"d": (0, 2), "m": (2, 2), "qs": (4, 16)}, 88),
        "q5_0": (22, {"d": (0, 2), "qh": (2, 4), "qs": (6, 16)}, 125),
        "q5_1": (24, {"d": (0, 2), "m": (2, 2), "qh": (4, 4), "qs": (8, 16)}, 159),
        "q8_0": (34, {"d": (0, 2), "qs": (2, 32)}, 200),
        "iq4_nl": (18, {"d": (0, 2), "qs": (2, 16)}, 371),
    }
    if quant_type not in table:
        raise ValueError(f"Unsupported FA KV quant_type={quant_type!r}")
    blk_bytes, fields, prod_line = table[quant_type]
    shape = (n_heads, n_rows, n_blks)
    stride_bytes = (n_rows * n_blks * blk_bytes, n_blks * blk_bytes, blk_bytes)
    layout_id = f"kv_aos_{quant_type}"
    prod_layout = LayoutDescriptor(
        layout_id=layout_id,
        shape=shape,
        stride_bytes=stride_bytes,
        axis_order=(0, 1, 2),
        base_offset=0,
        field_specs=fields,
        element_stride_bytes=blk_bytes,
    )
    cons_layout = LayoutDescriptor(
        layout_id=layout_id,
        shape=shape,
        stride_bytes=stride_bytes,
        axis_order=(0, 1, 2),
        base_offset=0,
        field_specs=dict(fields),
        element_stride_bytes=blk_bytes,
    )

    prod_events: list[StageAccessEvent] = []
    cons_events: list[StageAccessEvent] = []
    for h in range(n_heads):
        for r in range(n_rows):
            for b in range(n_blks):
                coord = (h, r, b)
                for fname in fields:
                    off, width = prod_layout.coord_to_byte_span(coord, fname)
                    prod_events.append(StageAccessEvent(
                        stage="producer",
                        kernel_name="copy_to_quant",
                        workgroup_id=(r, h, 0),
                        subgroup_id=0,
                        lane_id=b % 32,
                        binding=2,
                        logical_coord=coord,
                        field_name=fname,
                        byte_offset=off,
                        access_bytes=width,
                        source_loc=SourceLocation("copy_to_quant.comp", prod_line, 9, 300),
                        op="store",
                    ))
                    cons_events.append(StageAccessEvent(
                        stage="consumer",
                        kernel_name="flash_attn",
                        workgroup_id=(r, h, 0),
                        subgroup_id=0,
                        lane_id=b % 32,
                        binding=1,
                        logical_coord=coord,
                        field_name=fname,
                        byte_offset=off,
                        access_bytes=width,
                        source_loc=SourceLocation("flash_attn_dequant.glsl", 58, 12, 400),
                        op="load",
                    ))

    return CrossStageContract(
        contract_id=f"copy_to_quant->flash_attn:{quant_type}",
        pipeline_class="copy_to_quant_fa",
        producer_kernel="copy_to_quant",
        consumer_kernel="flash_attn",
        producer_spv_sha256="3" * 64,
        consumer_spv_sha256="4" * 64,
        producer_layout=prod_layout,
        consumer_layout=cons_layout,
        buffer_byte_size=n_heads * n_rows * n_blks * blk_bytes,
        producer_events=prod_events,
        consumer_events=cons_events,
        require_full_coverage=True,
        metadata={"quant_type": quant_type},
    )


def build_soa_repack_gemm_contract(
    soa_layout: str = "q4_0_sb8",
    n_rows: int = 4,
    n_sb_per_row: int = 2,
) -> CrossStageContract:
    """
    Construct exact coordinate-to-byte agreement contract between host/device
    superblock packers (`ggml_vk_*_pack_sb*` in ggml-vulkan.cpp:2843-2995) and
    Sandrune SB8/SB2/SB16 GEMM/matvec consumers.
    """
    specs: dict[str, tuple[int, int, str, str, int, str, int]] = {
        "q1_0_sb8": (144, 8, "qs", "d", 16, "ggml_vk_q1_0_pack_sb8", 2843),
        "q4_0_sb8": (144, 8, "qs", "d", 16, "ggml_vk_q4_0_pack_sb8", 2939),
        "iq4_nl_sb8": (144, 8, "qs", "d", 16, "ggml_vk_q4_0_pack_sb8", 2994),
        "q8_0_sb8": (272, 8, "qs", "d", 32, "ggml_vk_q8_0_pack_sb8", 2867),
        "iq4_xs_sb2": (272, 2, "qs", "meta", 128, "ggml_vk_iq4_xs_pack_sb2", 2891),
        "q6_k_sb8": (1680, 8, "body", "d", 208, "ggml_vk_q6_k_pack_sb8", 2915),
        "mxfp4_sb16": (272, 16, "qs", "e", 16, "ggml_vk_mxfp4_pack_sb16", 2963),
    }
    if soa_layout not in specs:
        raise ValueError(f"Unsupported soa_layout={soa_layout!r}")
    sb_bytes, n_sub, payload_pfx, aux_pfx, payload_w, pack_fn, pack_line = specs[soa_layout]
    aux_w = (sb_bytes - n_sub * payload_w) // n_sub
    aux_base = n_sub * payload_w

    field_specs: dict[str, tuple[int, int]] = {}
    for b in range(n_sub):
        field_specs[f"{payload_pfx}_{b}"] = (b * payload_w, payload_w)
        field_specs[f"{aux_pfx}_{b}"] = (aux_base + b * aux_w, aux_w)

    shape = (n_rows, n_sb_per_row)
    stride_bytes = (n_sb_per_row * sb_bytes, sb_bytes)
    prod_layout = LayoutDescriptor(
        layout_id=soa_layout,
        shape=shape,
        stride_bytes=stride_bytes,
        axis_order=(0, 1),
        base_offset=0,
        field_specs=field_specs,
        element_stride_bytes=sb_bytes,
    )
    cons_layout = LayoutDescriptor(
        layout_id=soa_layout,
        shape=shape,
        stride_bytes=stride_bytes,
        axis_order=(0, 1),
        base_offset=0,
        field_specs=dict(field_specs),
        element_stride_bytes=sb_bytes,
    )

    prod_events: list[StageAccessEvent] = []
    cons_events: list[StageAccessEvent] = []
    for r in range(n_rows):
        for sb in range(n_sb_per_row):
            coord = (r, sb)
            for fname in field_specs:
                off, width = prod_layout.coord_to_byte_span(coord, fname)
                prod_events.append(StageAccessEvent(
                    stage="producer",
                    kernel_name=pack_fn,
                    workgroup_id=(r, sb, 0),
                    subgroup_id=0,
                    lane_id=sb % 32,
                    binding=0,
                    logical_coord=coord,
                    field_name=fname,
                    byte_offset=off,
                    access_bytes=width,
                    source_loc=SourceLocation("ggml-vulkan.cpp", pack_line, 5, 500),
                    op="store",
                ))
                cons_events.append(StageAccessEvent(
                    stage="consumer",
                    kernel_name=f"mul_mm_{soa_layout}",
                    workgroup_id=(r, 0, 0),
                    subgroup_id=0,
                    lane_id=sb % 32,
                    binding=0,
                    logical_coord=coord,
                    field_name=fname,
                    byte_offset=off,
                    access_bytes=width,
                    source_loc=SourceLocation("mul_mm.comp", 149, 1, 600),
                    op="load",
                ))

    return CrossStageContract(
        contract_id=f"{pack_fn}->mul_mm:{soa_layout}",
        pipeline_class="soa_repack_gemm",
        producer_kernel=pack_fn,
        consumer_kernel=f"mul_mm_{soa_layout}",
        producer_spv_sha256="5" * 64,
        consumer_spv_sha256="6" * 64,
        producer_layout=prod_layout,
        consumer_layout=cons_layout,
        buffer_byte_size=n_rows * n_sb_per_row * sb_bytes,
        producer_events=prod_events,
        consumer_events=cons_events,
        require_full_coverage=True,
        metadata={"soa_layout": soa_layout},
    )


def _run_builtin_self_test() -> dict[str, Any]:
    c_valid = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    r_valid = verify_cross_stage(c_valid)
    cert = build_cross_stage_certificate(c_valid, r_valid)
    cert_ok = verify_cross_stage_certificate(cert)

    c_bad_stride = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    c_bad_stride.consumer_layout = LayoutDescriptor(
        layout_id=c_bad_stride.consumer_layout.layout_id,
        shape=c_bad_stride.consumer_layout.shape,
        stride_bytes=(c_bad_stride.consumer_layout.stride_bytes[0], 112),
        axis_order=c_bad_stride.consumer_layout.axis_order,
        base_offset=0,
        field_specs=c_bad_stride.consumer_layout.field_specs,
        element_stride_bytes=144,
    )
    r_bad = verify_cross_stage(c_bad_stride)

    c_unsup = build_soa_repack_gemm_contract("q4_0_sb8", n_rows=1, n_sb_per_row=1)
    c_unsup.pipeline_class = "unknown_stage_v9"
    r_unsup = verify_cross_stage(c_unsup)

    ok = (
        r_valid.verdict == "proved"
        and cert_ok
        and r_bad.verdict == "failed"
        and r_unsup.verdict == "unsupported"
    )
    return {
        "ok": ok,
        "valid_verdict": r_valid.verdict,
        "cert_ok": cert_ok,
        "corrupt_verdict": r_bad.verdict,
        "unsupported_verdict": r_unsup.verdict,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.verify_spirv.cross_stage",
        description="Sandrune Dao-AILab Cross-Stage Producer/Consumer Coordinate Verifier",
    )
    ap.add_argument("contract_json", nargs="?", help="Path to CrossStageContract JSON file")
    ap.add_argument("--json", action="store_true", help="Emit sandrune.cross_stage_cert.v1 JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in cross-stage self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        res = _run_builtin_self_test()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"cross_stage self-test: {'PASS' if res['ok'] else 'FAIL'} ({res})")
        return 0 if res["ok"] else 1

    if not args.contract_json:
        ap.print_help(sys.stderr)
        return 2

    try:
        raw = json.loads(Path(args.contract_json).read_text(encoding="utf-8"))
        contract = CrossStageContract.from_dict(raw)
        result = verify_cross_stage(contract)
        cert = build_cross_stage_certificate(contract, result)
    except Exception as exc:
        if args.json:
            print(json.dumps({"schema": CROSS_STAGE_SCHEMA_V1, "verdict": "failed", "error": str(exc)}, indent=2))
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(cert, indent=2))
    else:
        print(
            f"[{cert['verdict'].upper()}] {cert['contract_id']} ({cert['pipeline_class']}) | "
            f"prod={cert['checked_producer_events']} cons={cert['checked_consumer_events']} "
            f"issues={cert['issues_count']} | cert={cert['cert_sha256'][:16]}"
        )
    if cert["verdict"] == "proved":
        return 0
    if cert["verdict"] == "failed":
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
