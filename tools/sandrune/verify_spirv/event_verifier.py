"""
Pure-stdlib SPIR-V Bounds / Ownership / Barrier Event Trace Verifier.

Inspired by Meta `lean_kernel_verify` (KIR + OpLine attribution + dual-path
`holdsPar_eq` / `issuesWith_eq` self-verification), adapted to Sandrune's 5
Vulkan/SPIR-V kernel invariant classes:
  1. `q1_0_sb8`       : 144-byte Q1_0_SB8 superblock bounds & 16-byte uvec4 alignment
  2. `mxfp4_sb16`     : 272-byte MXFP4_SB16 packed offsets, sub-regions & alignment
  3. `iq_packed_view` : Single-binding=0 SSBO view discipline & per-lane write ownership
  4. `mul_mm_tail`    : loadc_b + l < BN B-tile tail & N/BK shared/global bounds
  5. `coopmat_alias`  : COOPMAT_STAGE_ALIAS_BUF_A capacity, bf16/f32acc guards & barriers

Zero external dependencies (no Z3, numpy, CEGIS, lifter, or GPU calls).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

KERNEL_CLASSES = frozenset(
    {
        "q1_0_sb8",
        "mxfp4_sb16",
        "iq_packed_view",
        "mul_mm_tail",
        "coopmat_alias",
    }
)

VALID_SPACES = frozenset({"storage", "shared"})
VALID_MEM_OPS = frozenset({"load", "store"})
VALID_VERDICTS = frozenset({"proved", "failed", "unsupported"})

STRONG_BARRIER_SEMANTICS = frozenset(
    {
        "acquire_release",
        "workgroup_acquire_release",
        "workgroup_shared",
        "storage_and_shared",
        "all_memory",
    }
)
STORAGE_BARRIER_SEMANTICS = frozenset({"storage_and_shared", "all_memory"})
WEAK_BARRIER_SEMANTICS = frozenset({"", "none", "relaxed", "subgroup_only"})

CERT_SCHEMA_V1 = "sandrune.event_trace_cert.v1"
DEFAULT_AGX_SHMEM_BYTES = 32768


class VerifierDiscrepancyError(RuntimeError):
    """Raised if verify_trace_fast and verify_trace_reference ever diverge."""


@dataclass(frozen=True)
class SourceLocation:
    file: str
    line: int
    col: int = 0
    spv_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": int(self.line),
            "col": int(self.col),
            "spv_id": int(self.spv_id),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceLocation":
        return cls(
            file=str(data["file"]),
            line=int(data["line"]),
            col=int(data.get("col", 0)),
            spv_id=int(data.get("spv_id", 0)),
        )


@dataclass(frozen=True)
class KernelLaunchConfig:
    kernel_name: str
    kernel_class: str
    workgroups: tuple[int, int, int]
    workgroup_size: tuple[int, int, int]
    subgroup_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "kernel_class": self.kernel_class,
            "workgroups": list(self.workgroups),
            "workgroup_size": list(self.workgroup_size),
            "subgroup_size": int(self.subgroup_size),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KernelLaunchConfig":
        wg = tuple(int(x) for x in data["workgroups"])
        wgs = tuple(int(x) for x in data["workgroup_size"])
        if len(wg) != 3 or len(wgs) != 3:
            raise ValueError("workgroups and workgroup_size must be 3-tuples")
        return cls(
            kernel_name=str(data["kernel_name"]),
            kernel_class=str(data["kernel_class"]),
            workgroups=(wg[0], wg[1], wg[2]),
            workgroup_size=(wgs[0], wgs[1], wgs[2]),
            subgroup_size=int(data["subgroup_size"]),
        )


@dataclass(frozen=True)
class BufferBinding:
    binding: int
    view_name: str
    element_type: str
    element_bytes: int
    stride_bytes: int
    byte_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding": int(self.binding),
            "view_name": self.view_name,
            "element_type": self.element_type,
            "element_bytes": int(self.element_bytes),
            "stride_bytes": int(self.stride_bytes),
            "byte_size": int(self.byte_size),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BufferBinding":
        return cls(
            binding=int(data["binding"]),
            view_name=str(data["view_name"]),
            element_type=str(data["element_type"]),
            element_bytes=int(data["element_bytes"]),
            stride_bytes=int(data["stride_bytes"]),
            byte_size=int(data["byte_size"]),
        )


@dataclass(frozen=True)
class SharedMemRegion:
    name: str
    byte_offset: int
    byte_size: int
    alias_group: str | None = None
    elem_align: int = 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "byte_offset": int(self.byte_offset),
            "byte_size": int(self.byte_size),
            "alias_group": self.alias_group,
            "elem_align": int(self.elem_align),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SharedMemRegion":
        return cls(
            name=str(data["name"]),
            byte_offset=int(data["byte_offset"]),
            byte_size=int(data["byte_size"]),
            alias_group=data.get("alias_group"),
            elem_align=int(data.get("elem_align", 4)),
        )


@dataclass(frozen=True)
class MemoryEvent:
    op: str
    space: str
    workgroup_id: tuple[int, int, int]
    subgroup_id: int
    lane_id: int
    binding: int | None
    view_name: str
    region_name: str | None
    byte_offset: int
    access_bytes: int
    align_bytes: int
    barrier_phase: int
    predicate: bool
    source_loc: SourceLocation
    logical_coords: dict[str, int] | None = None
    owner_lane_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "memory",
            "op": self.op,
            "space": self.space,
            "workgroup_id": list(self.workgroup_id),
            "subgroup_id": int(self.subgroup_id),
            "lane_id": int(self.lane_id),
            "binding": None if self.binding is None else int(self.binding),
            "view_name": self.view_name,
            "region_name": self.region_name,
            "byte_offset": int(self.byte_offset),
            "access_bytes": int(self.access_bytes),
            "align_bytes": int(self.align_bytes),
            "barrier_phase": int(self.barrier_phase),
            "predicate": bool(self.predicate),
            "source_loc": self.source_loc.to_dict(),
            "logical_coords": dict(self.logical_coords) if self.logical_coords is not None else None,
            "owner_lane_id": None if self.owner_lane_id is None else int(self.owner_lane_id),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEvent":
        wg = tuple(int(x) for x in data["workgroup_id"])
        if len(wg) != 3:
            raise ValueError("workgroup_id must be a 3-tuple")
        lc = data.get("logical_coords")
        return cls(
            op=str(data["op"]),
            space=str(data["space"]),
            workgroup_id=(wg[0], wg[1], wg[2]),
            subgroup_id=int(data["subgroup_id"]),
            lane_id=int(data["lane_id"]),
            binding=None if data.get("binding") is None else int(data["binding"]),
            view_name=str(data.get("view_name", "")),
            region_name=data.get("region_name"),
            byte_offset=int(data["byte_offset"]),
            access_bytes=int(data["access_bytes"]),
            align_bytes=int(data["align_bytes"]),
            barrier_phase=int(data["barrier_phase"]),
            predicate=bool(data["predicate"]),
            source_loc=SourceLocation.from_dict(data["source_loc"]),
            logical_coords={str(k): int(v) for k, v in lc.items()} if lc is not None else None,
            owner_lane_id=None if data.get("owner_lane_id") is None else int(data["owner_lane_id"]),
        )


@dataclass(frozen=True)
class BarrierEvent:
    workgroup_id: tuple[int, int, int]
    barrier_phase_before: int
    barrier_phase_after: int
    memory_semantics: str
    source_loc: SourceLocation

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "barrier",
            "workgroup_id": list(self.workgroup_id),
            "barrier_phase_before": int(self.barrier_phase_before),
            "barrier_phase_after": int(self.barrier_phase_after),
            "memory_semantics": self.memory_semantics,
            "source_loc": self.source_loc.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BarrierEvent":
        wg = tuple(int(x) for x in data["workgroup_id"])
        if len(wg) != 3:
            raise ValueError("workgroup_id must be a 3-tuple")
        return cls(
            workgroup_id=(wg[0], wg[1], wg[2]),
            barrier_phase_before=int(data["barrier_phase_before"]),
            barrier_phase_after=int(data["barrier_phase_after"]),
            memory_semantics=str(data["memory_semantics"]),
            source_loc=SourceLocation.from_dict(data["source_loc"]),
        )


@dataclass(frozen=True)
class UnknownOpEvent:
    op_name: str
    space: str
    workgroup_id: tuple[int, int, int]
    subgroup_id: int
    lane_id: int
    source_loc: SourceLocation
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "unknown",
            "op_name": self.op_name,
            "space": self.space,
            "workgroup_id": list(self.workgroup_id),
            "subgroup_id": int(self.subgroup_id),
            "lane_id": int(self.lane_id),
            "source_loc": self.source_loc.to_dict(),
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnknownOpEvent":
        wg = tuple(int(x) for x in data["workgroup_id"])
        if len(wg) != 3:
            raise ValueError("workgroup_id must be a 3-tuple")
        return cls(
            op_name=str(data["op_name"]),
            space=str(data["space"]),
            workgroup_id=(wg[0], wg[1], wg[2]),
            subgroup_id=int(data["subgroup_id"]),
            lane_id=int(data["lane_id"]),
            source_loc=SourceLocation.from_dict(data["source_loc"]),
            detail=str(data.get("detail", "")),
        )


TraceEvent = Union[MemoryEvent, BarrierEvent, UnknownOpEvent]


def _event_from_dict(data: dict[str, Any]) -> TraceEvent:
    kind = data.get("kind")
    if kind == "memory" or ("op" in data and "byte_offset" in data):
        return MemoryEvent.from_dict(data)
    if kind == "barrier" or ("barrier_phase_before" in data and "barrier_phase_after" in data):
        return BarrierEvent.from_dict(data)
    if kind == "unknown" or "op_name" in data:
        return UnknownOpEvent.from_dict(data)
    raise ValueError(f"Unrecognized trace event payload: {data!r}")


@dataclass
class KernelTrace:
    launch: KernelLaunchConfig
    bindings: list[BufferBinding]
    shared_regions: list[SharedMemRegion]
    events: list[TraceEvent]
    params: dict[str, Any] = field(default_factory=dict)
    spv_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "launch": self.launch.to_dict(),
            "bindings": [b.to_dict() for b in self.bindings],
            "shared_regions": [r.to_dict() for r in self.shared_regions],
            "events": [ev.to_dict() for ev in self.events],
            "params": dict(self.params),
            "spv_sha256": self.spv_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KernelTrace":
        return cls(
            launch=KernelLaunchConfig.from_dict(data["launch"]),
            bindings=[BufferBinding.from_dict(b) for b in data.get("bindings", [])],
            shared_regions=[SharedMemRegion.from_dict(r) for r in data.get("shared_regions", [])],
            events=[_event_from_dict(ev) for ev in data.get("events", [])],
            params=dict(data.get("params", {})),
            spv_sha256=data.get("spv_sha256"),
        )


@dataclass(frozen=True)
class EventIssue:
    code: str
    verdict_impact: str
    workgroup_id: tuple[int, int, int]
    subgroup_id: int
    lane_id: int
    byte_offset: int
    access_bytes: int
    bound_bytes: int
    binding_or_region: str
    barrier_phase: int
    source_location: SourceLocation
    message: str

    def canonical_key(self) -> tuple[Any, ...]:
        return (
            self.code,
            self.verdict_impact,
            self.workgroup_id,
            self.subgroup_id,
            self.lane_id,
            self.byte_offset,
            self.access_bytes,
            self.bound_bytes,
            self.binding_or_region,
            self.barrier_phase,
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
            "workgroup_id": list(self.workgroup_id),
            "subgroup_id": int(self.subgroup_id),
            "lane_id": int(self.lane_id),
            "byte_offset": int(self.byte_offset),
            "access_bytes": int(self.access_bytes),
            "bound_bytes": int(self.bound_bytes),
            "binding_or_region": self.binding_or_region,
            "barrier_phase": int(self.barrier_phase),
            "source_location": self.source_location.to_dict(),
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EventIssue":
        wg = tuple(int(x) for x in data["workgroup_id"])
        return cls(
            code=str(data["code"]),
            verdict_impact=str(data["verdict_impact"]),
            workgroup_id=(wg[0], wg[1], wg[2]),
            subgroup_id=int(data["subgroup_id"]),
            lane_id=int(data["lane_id"]),
            byte_offset=int(data["byte_offset"]),
            access_bytes=int(data["access_bytes"]),
            bound_bytes=int(data["bound_bytes"]),
            binding_or_region=str(data["binding_or_region"]),
            barrier_phase=int(data["barrier_phase"]),
            source_location=SourceLocation.from_dict(data["source_location"]),
            message=str(data["message"]),
        )


@dataclass(frozen=True)
class VerificationResult:
    verdict: str
    issues: tuple[EventIssue, ...]
    checker: str
    holds_par_eq: bool = True
    issues_with_eq: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "checker": self.checker,
            "holds_par_eq": self.holds_par_eq,
            "issues_with_eq": self.issues_with_eq,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _default_loc(trace: KernelTrace) -> SourceLocation:
    src_file = str(trace.params.get("source_file", f"{trace.launch.kernel_name}.comp"))
    return SourceLocation(file=src_file, line=0, col=0, spv_id=0)


def _derive_verdict(issues: list[EventIssue]) -> str:
    if any(i.verdict_impact == "failed" for i in issues):
        return "failed"
    if any(i.verdict_impact == "unsupported" for i in issues):
        return "unsupported"
    return "proved"


def _sort_issues(issues: list[EventIssue]) -> tuple[EventIssue, ...]:
    return tuple(sorted(issues, key=lambda i: (i.canonical_key(), i.message)))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _is_q1_0_sb8_binding(binding: BufferBinding) -> bool:
    return binding.binding == 0 or "q1_0_sb8" in binding.element_type.lower()


def _is_mxfp4_sb16_binding(binding: BufferBinding) -> bool:
    return binding.binding == 0 or "mxfp4_sb16" in binding.element_type.lower()


def _check_launch_and_class(trace: KernelTrace, issues: list[EventIssue]) -> None:
    loc = _default_loc(trace)
    launch = trace.launch
    if launch.kernel_class not in KERNEL_CLASSES:
        issues.append(
            EventIssue(
                code="UNSUPPORTED_KERNEL_CLASS",
                verdict_impact="unsupported",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                byte_offset=0,
                access_bytes=0,
                bound_bytes=0,
                binding_or_region=f"kernel:{launch.kernel_name}",
                barrier_phase=0,
                source_location=loc,
                message=f"Unsupported kernel_class {launch.kernel_class!r}",
            )
        )
    if (
        any(d <= 0 for d in launch.workgroups)
        or any(d <= 0 for d in launch.workgroup_size)
        or launch.subgroup_size <= 0
    ):
        issues.append(
            EventIssue(
                code="INVALID_LAUNCH_CONFIG",
                verdict_impact="failed",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                byte_offset=0,
                access_bytes=0,
                bound_bytes=0,
                binding_or_region=f"kernel:{launch.kernel_name}",
                barrier_phase=0,
                source_location=loc,
                message=(
                    f"Invalid launch dimensions workgroups={launch.workgroups} "
                    f"workgroup_size={launch.workgroup_size} subgroup_size={launch.subgroup_size}"
                ),
            )
        )
    if not trace.events:
        issues.append(
            EventIssue(
                code="EMPTY_EVENT_TRACE",
                verdict_impact="unsupported",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                byte_offset=0,
                access_bytes=0,
                bound_bytes=0,
                binding_or_region=f"kernel:{launch.kernel_name}",
                barrier_phase=0,
                source_location=loc,
                message="Trace contains zero events; refusing vacuous proof",
            )
        )


def _check_binding_class_invariants(
    trace: KernelTrace,
    binding: BufferBinding,
    issues: list[EventIssue],
) -> None:
    loc = _default_loc(trace)
    kclass = trace.launch.kernel_class
    if binding.byte_size < 0 or binding.element_bytes <= 0 or binding.stride_bytes <= 0:
        issues.append(
            EventIssue(
                code="INVALID_BINDING_SPEC",
                verdict_impact="failed",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                byte_offset=0,
                access_bytes=0,
                bound_bytes=max(0, binding.byte_size),
                binding_or_region=f"binding:{binding.binding} ({binding.view_name})",
                barrier_phase=0,
                source_location=loc,
                message=f"Invalid negative/zero binding geometry on binding {binding.binding}",
            )
        )
        return

    if kclass == "q1_0_sb8" and _is_q1_0_sb8_binding(binding):
        if binding.stride_bytes != 144 or (binding.stride_bytes % 16) != 0 or (binding.byte_size % 144) != 0:
            issues.append(
                EventIssue(
                    code="Q1_0_SB8_STRIDE_INVALID",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=0,
                    access_bytes=binding.stride_bytes,
                    bound_bytes=binding.byte_size,
                    binding_or_region=f"binding:{binding.binding} ({binding.view_name})",
                    barrier_phase=0,
                    source_location=loc,
                    message=(
                        f"Q1_0_SB8 requires 144B 16B-aligned superblocks "
                        f"(got stride={binding.stride_bytes}, byte_size={binding.byte_size})"
                    ),
                )
            )
    elif kclass == "mxfp4_sb16" and _is_mxfp4_sb16_binding(binding):
        if binding.stride_bytes != 272 or (binding.stride_bytes % 16) != 0 or (binding.byte_size % 272) != 0:
            issues.append(
                EventIssue(
                    code="MXFP4_SB16_STRIDE_INVALID",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=0,
                    access_bytes=binding.stride_bytes,
                    bound_bytes=binding.byte_size,
                    binding_or_region=f"binding:{binding.binding} ({binding.view_name})",
                    barrier_phase=0,
                    source_location=loc,
                    message=(
                        f"MXFP4_SB16 requires 272B 16B-aligned superblocks "
                        f"(got stride={binding.stride_bytes}, byte_size={binding.byte_size})"
                    ),
                )
            )


def _check_coopmat_alias_static(
    trace: KernelTrace,
    region_map: dict[str, SharedMemRegion],
    issues: list[EventIssue],
) -> None:
    if trace.launch.kernel_class != "coopmat_alias":
        return
    loc = _default_loc(trace)
    params = trace.params
    is_bf16 = bool(params.get("is_bf16", False))
    is_f32acc = bool(params.get("is_f32acc", False))
    use_alias = bool(params.get("use_coopmat_alias", True))

    if use_alias and is_bf16:
        issues.append(
            EventIssue(
                code="COOPMAT_ALIAS_DISALLOWED_BF16",
                verdict_impact="failed",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                byte_offset=0,
                access_bytes=0,
                bound_bytes=0,
                binding_or_region="shared:buf_a",
                barrier_phase=0,
                source_location=loc,
                message="COOPMAT_STAGE_ALIAS_BUF_A is forbidden when is_bf16=True",
            )
        )
    if use_alias and is_f32acc:
        issues.append(
            EventIssue(
                code="COOPMAT_ALIAS_DISALLOWED_F32ACC",
                verdict_impact="failed",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                byte_offset=0,
                access_bytes=0,
                bound_bytes=0,
                binding_or_region="shared:buf_a",
                barrier_phase=0,
                source_location=loc,
                message="COOPMAT_STAGE_ALIAS_BUF_A is forbidden when is_f32acc=True",
            )
        )

    if use_alias:
        bm = int(params.get("BM", 0))
        bk = int(params.get("BK", 0))
        pad = int(params.get("PAD", 0))
        shmem_stride = int(params.get("SHMEM_STRIDE", (bk // 2 + pad) if bk > 0 else 0))
        num_warps = int(params.get("NUM_WARPS", 0))
        tm = int(params.get("TM", 0))
        tn = int(params.get("TN", 0))
        elem_bytes = int(params.get("elem_bytes", 4))

        if bm <= 0 or shmem_stride <= 0 or num_warps <= 0 or tm <= 0 or tn <= 0 or (tm % 2) != 0 or elem_bytes <= 0:
            issues.append(
                EventIssue(
                    code="COOPMAT_ALIAS_PARAMS_INVALID",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=0,
                    access_bytes=0,
                    bound_bytes=0,
                    binding_or_region="shared:buf_a",
                    barrier_phase=0,
                    source_location=loc,
                    message=(
                        f"Invalid coopmat alias params BM={bm} SHMEM_STRIDE={shmem_stride} "
                        f"NUM_WARPS={num_warps} TM={tm} TN={tn} elem_bytes={elem_bytes}"
                    ),
                )
            )
        else:
            req_elems = max(bm * shmem_stride, num_warps * (tm * tn // 2))
            req_bytes = req_elems * elem_bytes
            buf_a = region_map.get("buf_a")
            if buf_a is None:
                issues.append(
                    EventIssue(
                        code="MISSING_SHARED_REGION",
                        verdict_impact="unsupported",
                        workgroup_id=(0, 0, 0),
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=0,
                        access_bytes=req_bytes,
                        bound_bytes=0,
                        binding_or_region="shared:buf_a",
                        barrier_phase=0,
                        source_location=loc,
                        message="use_coopmat_alias=True requires shared region 'buf_a'",
                    )
                )
            else:
                if buf_a.byte_size < req_bytes:
                    issues.append(
                        EventIssue(
                            code="COOPMAT_ALIAS_CAPACITY_INSUFFICIENT",
                            verdict_impact="failed",
                            workgroup_id=(0, 0, 0),
                            subgroup_id=0,
                            lane_id=0,
                            byte_offset=buf_a.byte_offset,
                            access_bytes=req_bytes,
                            bound_bytes=buf_a.byte_size,
                            binding_or_region="shared:buf_a",
                            barrier_phase=0,
                            source_location=loc,
                            message=(
                                f"buf_a capacity {buf_a.byte_size}B < required "
                                f"max(BM*SHMEM_STRIDE, NUM_WARPS*(TM*TN//2))*{elem_bytes} = {req_bytes}B"
                            ),
                        )
                    )
                stage = region_map.get("coopmat_stage")
                if stage is not None:
                    stage_end = stage.byte_offset + stage.byte_size
                    buf_a_end = buf_a.byte_offset + buf_a.byte_size
                    if (
                        stage.alias_group is None
                        or stage.alias_group != buf_a.alias_group
                        or stage.byte_offset < buf_a.byte_offset
                        or stage_end > buf_a_end
                    ):
                        issues.append(
                            EventIssue(
                                code="COOPMAT_ALIAS_REGION_OVERFLOW",
                                verdict_impact="failed",
                                workgroup_id=(0, 0, 0),
                                subgroup_id=0,
                                lane_id=0,
                                byte_offset=stage.byte_offset,
                                access_bytes=stage.byte_size,
                                bound_bytes=buf_a.byte_size,
                                binding_or_region="shared:coopmat_stage",
                                barrier_phase=0,
                                source_location=loc,
                                message=(
                                    f"coopmat_stage [{stage.byte_offset}, {stage_end}) alias_group={stage.alias_group!r} "
                                    f"must share alias_group={buf_a.alias_group!r} and fit inside buf_a "
                                    f"[{buf_a.byte_offset}, {buf_a_end})"
                                ),
                            )
                        )

    max_shmem = params.get("max_shmem_bytes", DEFAULT_AGX_SHMEM_BYTES)
    if max_shmem is not None and region_map:
        max_end = max(r.byte_offset + r.byte_size for r in region_map.values())
        if max_end > int(max_shmem):
            issues.append(
                EventIssue(
                    code="SHMEM_BUDGET_EXCEEDED",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=0,
                    access_bytes=max_end,
                    bound_bytes=int(max_shmem),
                    binding_or_region="shared:__total__",
                    barrier_phase=0,
                    source_location=loc,
                    message=f"Total TG-SRAM span {max_end}B exceeds budget {int(max_shmem)}B",
                )
            )


def _check_memory_event_properties(
    trace: KernelTrace,
    ev: MemoryEvent,
    binding_obj: BufferBinding | None,
    region_obj: SharedMemRegion | None,
    issues: list[EventIssue],
) -> None:
    if not ev.predicate:
        return

    kclass = trace.launch.kernel_class
    params = trace.params
    target_label = f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
    bound_bytes = (
        binding_obj.byte_size
        if (ev.space == "storage" and binding_obj is not None)
        else (region_obj.byte_size if region_obj is not None else 0)
    )

    if ev.access_bytes <= 0:
        issues.append(
            EventIssue(
                code="INVALID_ACCESS_SIZE",
                verdict_impact="failed",
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                bound_bytes=bound_bytes,
                binding_or_region=target_label,
                barrier_phase=ev.barrier_phase,
                source_location=ev.source_loc,
                message=f"Non-positive access_bytes={ev.access_bytes}",
            )
        )
        return

    if ev.align_bytes <= 0:
        issues.append(
            EventIssue(
                code="INVALID_ALIGNMENT",
                verdict_impact="failed",
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                bound_bytes=bound_bytes,
                binding_or_region=target_label,
                barrier_phase=ev.barrier_phase,
                source_location=ev.source_loc,
                message=f"Non-positive align_bytes={ev.align_bytes}",
            )
        )
        return

    if ev.op == "store" and ev.owner_lane_id is not None and ev.owner_lane_id != ev.lane_id:
        issues.append(
            EventIssue(
                code="WRITE_OWNERSHIP_VIOLATION",
                verdict_impact="failed",
                workgroup_id=ev.workgroup_id,
                subgroup_id=ev.subgroup_id,
                lane_id=ev.lane_id,
                byte_offset=ev.byte_offset,
                access_bytes=ev.access_bytes,
                bound_bytes=bound_bytes,
                binding_or_region=target_label,
                barrier_phase=ev.barrier_phase,
                source_location=ev.source_loc,
                message=f"Lane {ev.lane_id} wrote address owned by lane {ev.owner_lane_id}",
            )
        )

    if ev.space == "storage" and binding_obj is not None:
        if ev.view_name and ev.view_name != binding_obj.view_name:
            issues.append(
                EventIssue(
                    code="EVENT_VIEW_NAME_MISMATCH",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=binding_obj.byte_size,
                    binding_or_region=f"binding:{ev.binding} ({ev.view_name})",
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=(
                        f"Event view_name {ev.view_name!r} mismatches binding {ev.binding} "
                        f"declared view_name {binding_obj.view_name!r}"
                    ),
                )
            )

        if ev.byte_offset < 0 or ev.byte_offset + ev.access_bytes > binding_obj.byte_size:
            issues.append(
                EventIssue(
                    code="STORAGE_OOB",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=binding_obj.byte_size,
                    binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=(
                        f"Storage access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) "
                        f"out of bounds [0, {binding_obj.byte_size})"
                    ),
                )
            )

        if (ev.byte_offset % ev.align_bytes) != 0:
            issues.append(
                EventIssue(
                    code="STORAGE_MISALIGNED",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=binding_obj.byte_size,
                    binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=(
                        f"Storage byte_offset {ev.byte_offset} not aligned to {ev.align_bytes} bytes"
                    ),
                )
            )

        if kclass == "q1_0_sb8" and _is_q1_0_sb8_binding(binding_obj) and ev.byte_offset >= 0:
            sb_start = ev.byte_offset // 144
            sb_end = (ev.byte_offset + ev.access_bytes - 1) // 144
            if sb_start != sb_end:
                issues.append(
                    EventIssue(
                        code="Q1_0_SB8_SUPERBLOCK_STRADDLE",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=binding_obj.byte_size,
                        binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=(
                            f"Q1_0_SB8 access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) "
                            f"straddles 144B superblock boundary (sb {sb_start} -> {sb_end})"
                        ),
                    )
                )
            else:
                rel = ev.byte_offset % 144
                if rel < 128 and rel + ev.access_bytes > 128:
                    issues.append(
                        EventIssue(
                            code="Q1_0_SB8_SUBREGION_STRADDLE",
                            verdict_impact="failed",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=binding_obj.byte_size,
                            binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=(
                                f"Q1_0_SB8 access at sb_rel={rel} len={ev.access_bytes} "
                                f"straddles qs[0..128) into d[128..144)"
                            ),
                        )
                    )
            if ev.access_bytes == 16 and ((ev.byte_offset % 16) != 0 or ev.align_bytes < 16):
                issues.append(
                    EventIssue(
                        code="Q1_0_SB8_UVEC4_MISALIGNED",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=binding_obj.byte_size,
                        binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=(
                            f"Q1_0_SB8 uvec4 load at byte_offset={ev.byte_offset} align={ev.align_bytes} "
                            f"violates 16-byte alignment"
                        ),
                    )
                )
            if ev.logical_coords and "sb" in ev.logical_coords:
                expected_sb = ev.logical_coords["sb"]
                if ev.byte_offset // 144 != expected_sb:
                    issues.append(
                        EventIssue(
                            code="Q1_0_SB8_LOGICAL_SB_MISMATCH",
                            verdict_impact="failed",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=binding_obj.byte_size,
                            binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=(
                                f"Q1_0_SB8 access falls in sb={ev.byte_offset // 144} != logical sb={expected_sb}"
                            ),
                        )
                    )

        elif kclass == "mxfp4_sb16" and _is_mxfp4_sb16_binding(binding_obj) and ev.byte_offset >= 0:
            sb_start = ev.byte_offset // 272
            sb_end = (ev.byte_offset + ev.access_bytes - 1) // 272
            if sb_start != sb_end:
                issues.append(
                    EventIssue(
                        code="MXFP4_SB16_SUPERBLOCK_STRADDLE",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=binding_obj.byte_size,
                        binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=(
                            f"MXFP4_SB16 access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) "
                            f"straddles 272B superblock boundary (sb {sb_start} -> {sb_end})"
                        ),
                    )
                )
            else:
                rel = ev.byte_offset % 272
                if rel < 256:
                    if rel + ev.access_bytes > 256:
                        issues.append(
                            EventIssue(
                                code="MXFP4_SB16_SUBREGION_STRADDLE",
                                verdict_impact="failed",
                                workgroup_id=ev.workgroup_id,
                                subgroup_id=ev.subgroup_id,
                                lane_id=ev.lane_id,
                                byte_offset=ev.byte_offset,
                                access_bytes=ev.access_bytes,
                                bound_bytes=binding_obj.byte_size,
                                binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                                barrier_phase=ev.barrier_phase,
                                source_location=ev.source_loc,
                                message=(
                                    f"MXFP4_SB16 access at sb_rel={rel} len={ev.access_bytes} "
                                    f"straddles qs[0..256) into e[256..272)"
                                ),
                            )
                        )
                    elif ev.access_bytes <= 16 and (rel // 16) != ((rel + ev.access_bytes - 1) // 16):
                        issues.append(
                            EventIssue(
                                code="MXFP4_SB16_BLOCK_STRADDLE",
                                verdict_impact="failed",
                                workgroup_id=ev.workgroup_id,
                                subgroup_id=ev.subgroup_id,
                                lane_id=ev.lane_id,
                                byte_offset=ev.byte_offset,
                                access_bytes=ev.access_bytes,
                                bound_bytes=binding_obj.byte_size,
                                binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                                barrier_phase=ev.barrier_phase,
                                source_location=ev.source_loc,
                                message=(
                                    f"MXFP4_SB16 qs access at rel={rel} len={ev.access_bytes} "
                                    f"crosses 16B intra-superblock boundary"
                                ),
                            )
                        )
                    if ev.logical_coords and "blk" in ev.logical_coords:
                        blk = ev.logical_coords["blk"]
                        if blk < 0 or blk >= 16 or rel < 16 * blk or rel + ev.access_bytes > 16 * blk + 16:
                            issues.append(
                                EventIssue(
                                    code="MXFP4_SB16_BLOCK_OOB",
                                    verdict_impact="failed",
                                    workgroup_id=ev.workgroup_id,
                                    subgroup_id=ev.subgroup_id,
                                    lane_id=ev.lane_id,
                                    byte_offset=ev.byte_offset,
                                    access_bytes=ev.access_bytes,
                                    bound_bytes=binding_obj.byte_size,
                                    binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                                    barrier_phase=ev.barrier_phase,
                                    source_location=ev.source_loc,
                                    message=f"MXFP4_SB16 qs rel={rel} len={ev.access_bytes} outside blk={blk}",
                                )
                            )
                else:
                    if ev.logical_coords and "blk" in ev.logical_coords:
                        blk = ev.logical_coords["blk"]
                        if blk < 0 or blk >= 16 or not (rel <= 256 + blk < rel + ev.access_bytes):
                            issues.append(
                                EventIssue(
                                    code="MXFP4_SB16_SCALE_OOB",
                                    verdict_impact="failed",
                                    workgroup_id=ev.workgroup_id,
                                    subgroup_id=ev.subgroup_id,
                                    lane_id=ev.lane_id,
                                    byte_offset=ev.byte_offset,
                                    access_bytes=ev.access_bytes,
                                    bound_bytes=binding_obj.byte_size,
                                    binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                                    barrier_phase=ev.barrier_phase,
                                    source_location=ev.source_loc,
                                    message=f"MXFP4_SB16 e rel={rel} len={ev.access_bytes} misses scale blk={blk}",
                                )
                            )
            if ev.access_bytes in (2, 4, 8, 16) and (
                ev.align_bytes < ev.access_bytes or (ev.byte_offset % ev.access_bytes) != 0
            ):
                issues.append(
                    EventIssue(
                        code="MXFP4_SB16_VEC_MISALIGNED",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=binding_obj.byte_size,
                        binding_or_region=f"binding:{ev.binding} ({binding_obj.view_name})",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=(
                            f"MXFP4_SB16 {ev.access_bytes}B vector load at byte_offset={ev.byte_offset} "
                            f"align={ev.align_bytes} is misaligned"
                        ),
                    )
                )

    elif ev.space == "shared" and region_obj is not None:
        if ev.byte_offset < 0 or ev.byte_offset + ev.access_bytes > region_obj.byte_size:
            issues.append(
                EventIssue(
                    code="SHARED_OOB",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=region_obj.byte_size,
                    binding_or_region=f"shared:{region_obj.name}",
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=(
                        f"Shared access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) "
                        f"out of bounds [0, {region_obj.byte_size}) on {region_obj.name}"
                    ),
                )
            )

        phys_offset = region_obj.byte_offset + ev.byte_offset
        if (ev.byte_offset % ev.align_bytes) != 0 or (phys_offset % ev.align_bytes) != 0 or (
            region_obj.elem_align > 0 and (region_obj.byte_offset % region_obj.elem_align) != 0
        ):
            issues.append(
                EventIssue(
                    code="SHARED_MISALIGNED",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=region_obj.byte_size,
                    binding_or_region=f"shared:{region_obj.name}",
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=(
                        f"Shared access byte_offset={ev.byte_offset} (phys={phys_offset}) "
                        f"misaligned for align={ev.align_bytes}, elem_align={region_obj.elem_align}"
                    ),
                )
            )

    if kclass == "mul_mm_tail":
        def _strict_int(v: Any) -> bool:
            return type(v) is int

        def _pos_int(v: Any) -> bool:
            return type(v) is int and v > 0

        needs_tail_meta = (ev.space == "storage") or (ev.space == "shared" and ev.op == "store")
        if ev.logical_coords is None:
            if needs_tail_meta:
                issues.append(
                    EventIssue(
                        code="MISSING_PROOF_METADATA",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=bound_bytes,
                        binding_or_region=target_label,
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message="mul_mm_tail active storage/shared-store event missing logical_coords",
                    )
                )
            return

        lc = ev.logical_coords
        if not isinstance(lc, dict):
            issues.append(
                EventIssue(
                    code="MISSING_PROOF_METADATA",
                    verdict_impact="unsupported",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=bound_bytes,
                    binding_or_region=target_label,
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message="mul_mm_tail logical_coords must be a mapping",
                )
            )
            return

        recognized_keys = (
            "loadc_b",
            "l",
            "col_b",
            "dst_col_b",
            "dst_row_a",
            "loadr_a",
            "k_local",
            "global_n",
            "global_k",
            "global_m",
        )
        missing_items: list[str] = []
        for k in recognized_keys:
            if k in lc and not _strict_int(lc[k]):
                missing_items.append(f"invalid_coord_type:{k}")

        has_col_pair = (
            "loadc_b" in lc
            and "l" in lc
            and _strict_int(lc["loadc_b"])
            and _strict_int(lc["l"])
        )
        if ("loadc_b" in lc) != ("l" in lc):
            missing_items.append("incomplete_loadc_b_l_pair")

        bm = params.get("BM")
        bn = params.get("BN")
        bk = params.get("BK")
        n_dim = params.get("N")
        k_dim = params.get("K")
        m_dim = params.get("M")

        a_only_coords = ("dst_row_a", "loadr_a", "global_m")
        b_only_coords = ("loadc_b", "l", "col_b", "dst_col_b", "global_n")
        d_forbidden_coords = (
            "loadc_b",
            "l",
            "col_b",
            "dst_col_b",
            "dst_row_a",
            "loadr_a",
            "k_local",
            "global_k",
        )

        if ev.space == "shared" and ev.op == "store":
            rname = region_obj.name if region_obj is not None else (ev.region_name or "")
            if rname == "buf_a" or rname.startswith("buf_a_"):
                if not (
                    ("dst_row_a" in lc and _strict_int(lc["dst_row_a"]))
                    or ("loadr_a" in lc and _strict_int(lc["loadr_a"]))
                ):
                    missing_items.append("dst_row_a|loadr_a")
                if not _pos_int(bm):
                    missing_items.append("param:BM")
                if not ("k_local" in lc and _strict_int(lc["k_local"])):
                    missing_items.append("k_local")
                if not _pos_int(bk):
                    missing_items.append("param:BK")
                for bad_k in b_only_coords:
                    if bad_k in lc:
                        missing_items.append(f"contradictory_coord_for_a_tile:{bad_k}")
            elif rname in ("buf_b", "buf_b_rm") or rname.startswith("buf_b_"):
                if not (
                    has_col_pair
                    or ("col_b" in lc and _strict_int(lc["col_b"]))
                    or ("dst_col_b" in lc and _strict_int(lc["dst_col_b"]))
                ):
                    missing_items.append("loadc_b+l|col_b|dst_col_b")
                if not _pos_int(bn):
                    missing_items.append("param:BN")
                if not ("k_local" in lc and _strict_int(lc["k_local"])):
                    missing_items.append("k_local")
                if not _pos_int(bk):
                    missing_items.append("param:BK")
                for bad_k in a_only_coords:
                    if bad_k in lc:
                        missing_items.append(f"contradictory_coord_for_b_tile:{bad_k}")
            else:
                missing_items.append(f"unrecognized_tail_shared_region:{rname}")

        elif ev.space == "storage" and ev.op == "load":
            vname = binding_obj.view_name if binding_obj is not None else ev.view_name
            is_a_view = vname == "data_a" or vname.startswith("data_a_") or vname.startswith("a_")
            is_b_view = vname == "data_b" or vname.startswith("data_b_") or vname.startswith("b_")
            if is_a_view or (not is_b_view and vname == "" and ev.binding == 0):
                if not ("global_m" in lc and _strict_int(lc["global_m"])):
                    missing_items.append("global_m")
                if not _pos_int(m_dim):
                    missing_items.append("param:M")
                if not ("global_k" in lc and _strict_int(lc["global_k"])):
                    missing_items.append("global_k")
                if not _pos_int(k_dim):
                    missing_items.append("param:K")
                if not ("k_local" in lc and _strict_int(lc["k_local"])):
                    missing_items.append("k_local")
                if not _pos_int(bk):
                    missing_items.append("param:BK")
                for bad_k in b_only_coords:
                    if bad_k in lc:
                        missing_items.append(f"contradictory_coord_for_a_load:{bad_k}")
            elif is_b_view or (not is_a_view and vname == "" and ev.binding == 1):
                if not (has_col_pair or ("col_b" in lc and _strict_int(lc["col_b"]))):
                    missing_items.append("loadc_b+l|col_b")
                if not _pos_int(bn):
                    missing_items.append("param:BN")
                if not ("k_local" in lc and _strict_int(lc["k_local"])):
                    missing_items.append("k_local")
                if not _pos_int(bk):
                    missing_items.append("param:BK")
                if not ("global_n" in lc and _strict_int(lc["global_n"])):
                    missing_items.append("global_n")
                if not _pos_int(n_dim):
                    missing_items.append("param:N")
                if not ("global_k" in lc and _strict_int(lc["global_k"])):
                    missing_items.append("global_k")
                if not _pos_int(k_dim):
                    missing_items.append("param:K")
                for bad_k in a_only_coords:
                    if bad_k in lc:
                        missing_items.append(f"contradictory_coord_for_b_load:{bad_k}")
            else:
                missing_items.append(f"unrecognized_tail_storage_load_target:{ev.binding}:{vname}")

        elif ev.space == "storage" and ev.op == "store":
            vname = binding_obj.view_name if binding_obj is not None else ev.view_name
            is_d_view = (
                vname == "data_d"
                or vname.startswith("data_d_")
                or (vname == "" and ev.binding == 2)
            )
            if not is_d_view:
                missing_items.append(f"unrecognized_tail_storage_store_target:{ev.binding}:{vname}")
            if not ("global_m" in lc and _strict_int(lc["global_m"])):
                missing_items.append("global_m")
            if not _pos_int(m_dim):
                missing_items.append("param:M")
            if not ("global_n" in lc and _strict_int(lc["global_n"])):
                missing_items.append("global_n")
            if not _pos_int(n_dim):
                missing_items.append("param:N")
            for bad_k in d_forbidden_coords:
                if bad_k in lc:
                    missing_items.append(f"contradictory_coord_for_d_store:{bad_k}")

        # Also fail closed if any present optional tail coord lacks a positive int dim param.
        if (has_col_pair or "col_b" in lc or "dst_col_b" in lc) and not _pos_int(bn):
            missing_items.append("param:BN")
        if ("dst_row_a" in lc or "loadr_a" in lc) and not _pos_int(bm):
            missing_items.append("param:BM")
        if "k_local" in lc and not _pos_int(bk):
            missing_items.append("param:BK")
        if "global_n" in lc and not _pos_int(n_dim):
            missing_items.append("param:N")
        if "global_k" in lc and not _pos_int(k_dim):
            missing_items.append("param:K")
        if "global_m" in lc and not _pos_int(m_dim):
            missing_items.append("param:M")

        if missing_items:
            dedup_missing = list(dict.fromkeys(missing_items))
            issues.append(
                EventIssue(
                    code="MISSING_PROOF_METADATA",
                    verdict_impact="unsupported",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=bound_bytes,
                    binding_or_region=target_label,
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"mul_mm_tail missing proof-critical metadata: {','.join(dedup_missing)}",
                )
            )

        if has_col_pair and _pos_int(bn):
            col = lc["loadc_b"] + lc["l"]
            if col < 0 or col >= int(bn):
                issues.append(
                    EventIssue(
                        code="MUL_MM_LOADC_B_TAIL_OOB",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=bound_bytes,
                        binding_or_region=target_label,
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"loadc_b + l = {col} violates 0 <= loadc_b + l < BN ({int(bn)})",
                    )
                )
        elif "col_b" in lc and _strict_int(lc["col_b"]) and _pos_int(bn):
            col = lc["col_b"]
            if col < 0 or col >= int(bn):
                issues.append(
                    EventIssue(
                        code="MUL_MM_LOADC_B_TAIL_OOB",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=bound_bytes,
                        binding_or_region=target_label,
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"col_b = {col} violates 0 <= col_b < BN ({int(bn)})",
                    )
                )

        if "dst_col_b" in lc and _strict_int(lc["dst_col_b"]) and _pos_int(bn):
            if lc["dst_col_b"] < 0 or lc["dst_col_b"] >= int(bn):
                issues.append(
                    EventIssue(
                        code="MUL_MM_SHMEM_TAIL_OOB",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=bound_bytes,
                        binding_or_region=target_label,
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"dst_col_b = {lc['dst_col_b']} out of [0, BN={int(bn)})",
                    )
                )

        for row_key in ("dst_row_a", "loadr_a"):
            if row_key in lc and _strict_int(lc[row_key]) and _pos_int(bm):
                if lc[row_key] < 0 or lc[row_key] >= int(bm):
                    issues.append(
                        EventIssue(
                            code="MUL_MM_SHMEM_TAIL_OOB",
                            verdict_impact="failed",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=bound_bytes,
                            binding_or_region=target_label,
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=f"{row_key} = {lc[row_key]} out of [0, BM={int(bm)})",
                        )
                    )

        if "k_local" in lc and _strict_int(lc["k_local"]) and _pos_int(bk):
            if lc["k_local"] < 0 or lc["k_local"] >= int(bk):
                issues.append(
                    EventIssue(
                        code="MUL_MM_BK_TAIL_OOB",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=bound_bytes,
                        binding_or_region=target_label,
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"k_local = {lc['k_local']} out of [0, BK={int(bk)})",
                    )
                )

        if "global_n" in lc and _strict_int(lc["global_n"]) and _pos_int(n_dim) and (lc["global_n"] < 0 or lc["global_n"] >= int(n_dim)):
            issues.append(
                EventIssue(
                    code="MUL_MM_GLOBAL_TAIL_OOB",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=bound_bytes,
                    binding_or_region=target_label,
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"global_n = {lc['global_n']} out of [0, N={int(n_dim)})",
                )
            )
        if "global_k" in lc and _strict_int(lc["global_k"]) and _pos_int(k_dim) and (lc["global_k"] < 0 or lc["global_k"] >= int(k_dim)):
            issues.append(
                EventIssue(
                    code="MUL_MM_GLOBAL_TAIL_OOB",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=bound_bytes,
                    binding_or_region=target_label,
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"global_k = {lc['global_k']} out of [0, K={int(k_dim)})",
                )
            )
        if "global_m" in lc and _strict_int(lc["global_m"]) and _pos_int(m_dim) and (lc["global_m"] < 0 or lc["global_m"] >= int(m_dim)):
            issues.append(
                EventIssue(
                    code="MUL_MM_GLOBAL_TAIL_OOB",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=bound_bytes,
                    binding_or_region=target_label,
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"global_m = {lc['global_m']} out of [0, M={int(m_dim)})",
                )
            )


def _storage_accesses_synchronized(
    wg_a: tuple[int, int, int],
    epoch_a: int,
    wg_b: tuple[int, int, int],
    epoch_b: int,
) -> bool:
    """Only same-workgroup storage accesses separated by a storage-capable barrier are ordered."""
    return wg_a == wg_b and epoch_a != epoch_b


def _race_code_and_msg(
    space: str,
    earlier_op: str,
    later_op: str,
    earlier_tid: tuple[tuple[int, int, int], int, int],
    later_tid: tuple[tuple[int, int, int], int, int],
    phys_start: int,
    phys_end: int,
    phase: int,
) -> tuple[str, str]:
    prefix = "SHARED" if space == "shared" else "STORAGE"
    if earlier_op == "store" and later_op == "store":
        kind = "WAW"
    elif earlier_op == "store" and later_op == "load":
        kind = "RAW"
    else:
        kind = "WAR"
    code = f"{prefix}_{kind}_RACE"
    e_wg, e_sg, e_lane = earlier_tid
    l_wg, l_sg, l_lane = later_tid
    if space == "storage" and e_wg != l_wg:
        scope_note = "across distinct workgroups without global synchronization"
    else:
        scope_note = f"in phase {phase} without intervening barrier"
    msg = (
        f"{prefix} {kind} hazard {scope_note} over bytes [{phys_start}, {phys_end}): "
        f"thread (wg={e_wg}, sg={e_sg}, lane={e_lane}) {earlier_op} vs "
        f"thread (wg={l_wg}, sg={l_sg}, lane={l_lane}) {later_op}"
    )
    return code, msg


# =============================================================================
# PATH 1: OPTIMIZED GROUPED CHECKER (SWEEP-LINE + GROUPED PASSES)
# =============================================================================


@dataclass(frozen=True)
class _FastAccessRec:
    seq_idx: int
    phys_start: int
    phys_end: int
    op: str
    space: str
    thread_id: tuple[tuple[int, int, int], int, int]
    storage_epoch: int
    event: MemoryEvent
    bound_bytes: int
    target_label: str


def verify_trace_fast(trace: KernelTrace) -> VerificationResult:
    """Optimized grouped pass + interval sweep-line checker."""
    issues: list[EventIssue] = []
    loc = _default_loc(trace)

    # Pass 1: Static config, binding uniqueness/views, shared region layout
    _check_launch_and_class(trace, issues)

    binding_map: dict[int, BufferBinding] = {}
    for b in trace.bindings:
        if b.binding in binding_map:
            first = binding_map[b.binding]
            if (
                first.view_name != b.view_name
                or first.element_type != b.element_type
                or first.element_bytes != b.element_bytes
                or first.stride_bytes != b.stride_bytes
                or first.byte_size != b.byte_size
            ):
                issues.append(
                    EventIssue(
                        code="MIXED_BINDING_VIEW_ALIAS",
                        verdict_impact="failed",
                        workgroup_id=(0, 0, 0),
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=0,
                        access_bytes=b.element_bytes,
                        bound_bytes=max(0, b.byte_size),
                        binding_or_region=f"binding:{b.binding} ({b.view_name})",
                        barrier_phase=0,
                        source_location=loc,
                        message=(
                            f"Mixed SSBO view aliasing on binding={b.binding}: "
                            f"{first.view_name!r}/{first.element_type!r}/stride={first.stride_bytes} vs "
                            f"{b.view_name!r}/{b.element_type!r}/stride={b.stride_bytes}"
                        ),
                    )
                )
            elif trace.launch.kernel_class == "iq_packed_view":
                issues.append(
                    EventIssue(
                        code="DUPLICATE_BINDING_ENTRY",
                        verdict_impact="failed",
                        workgroup_id=(0, 0, 0),
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=0,
                        access_bytes=b.element_bytes,
                        bound_bytes=max(0, b.byte_size),
                        binding_or_region=f"binding:{b.binding} ({b.view_name})",
                        barrier_phase=0,
                        source_location=loc,
                        message=f"Duplicate binding={b.binding} declaration in iq_packed_view",
                    )
                )
        else:
            binding_map[b.binding] = b
        _check_binding_class_invariants(trace, b, issues)

    region_map: dict[str, SharedMemRegion] = {}
    for r in trace.shared_regions:
        if r.byte_offset < 0 or r.byte_size <= 0 or r.elem_align <= 0:
            issues.append(
                EventIssue(
                    code="INVALID_SHARED_REGION",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=r.byte_offset,
                    access_bytes=r.byte_size,
                    bound_bytes=max(0, r.byte_size),
                    binding_or_region=f"shared:{r.name}",
                    barrier_phase=0,
                    source_location=loc,
                    message=f"Invalid shared region {r.name!r} offset={r.byte_offset} size={r.byte_size}",
                )
            )
        if r.name in region_map:
            issues.append(
                EventIssue(
                    code="DUPLICATE_SHARED_REGION",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=r.byte_offset,
                    access_bytes=r.byte_size,
                    bound_bytes=max(0, r.byte_size),
                    binding_or_region=f"shared:{r.name}",
                    barrier_phase=0,
                    source_location=loc,
                    message=f"Duplicate shared memory region name {r.name!r}",
                )
            )
        else:
            region_map[r.name] = r

    # Sweep-line check for unintended physical overlap between distinct non-aliased SharedMemRegions
    sorted_regions = sorted(trace.shared_regions, key=lambda r: (r.byte_offset, r.byte_offset + r.byte_size, r.name))
    active_regs: list[SharedMemRegion] = []
    for cur_r in sorted_regions:
        active_regs = [p for p in active_regs if (p.byte_offset + p.byte_size) > cur_r.byte_offset]
        for prev_r in active_regs:
            same_alias = (
                cur_r.alias_group is not None
                and prev_r.alias_group is not None
                and cur_r.alias_group == prev_r.alias_group
            )
            if not same_alias and cur_r.name != prev_r.name:
                issues.append(
                    EventIssue(
                        code="SHARED_REGION_UNINTENDED_OVERLAP",
                        verdict_impact="failed",
                        workgroup_id=(0, 0, 0),
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=cur_r.byte_offset,
                        access_bytes=cur_r.byte_size,
                        bound_bytes=prev_r.byte_offset + prev_r.byte_size,
                        binding_or_region=f"shared:{cur_r.name}",
                        barrier_phase=0,
                        source_location=loc,
                        message=(
                            f"Shared regions {prev_r.name!r} and {cur_r.name!r} overlap physically "
                            f"without a matching alias_group"
                        ),
                    )
                )
        active_regs.append(cur_r)

    _check_coopmat_alias_static(trace, region_map, issues)

    # Pass 2: Partition events by workgroup, validate barriers, unknown ops, spaces, ops, targets
    wg_events: dict[tuple[int, int, int], list[tuple[int, TraceEvent]]] = {}
    for seq_idx, ev in enumerate(trace.events):
        wg_events.setdefault(ev.workgroup_id, []).append((seq_idx, ev))

    grouped_accesses: dict[tuple[tuple[int, int, int] | None, int, str, str], list[_FastAccessRec]] = {}
    alias_groups: dict[tuple[tuple[int, int, int], int, str], list[tuple[int, MemoryEvent, str]]] = {}

    for wg_id, items in wg_events.items():
        cur_phase = 0
        cur_storage_epoch = 0
        for seq_idx, ev in items:
            if isinstance(ev, UnknownOpEvent):
                issues.append(
                    EventIssue(
                        code="UNKNOWN_SPIRV_OP",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=0,
                        access_bytes=0,
                        bound_bytes=0,
                        binding_or_region=f"unknown:{ev.op_name}",
                        barrier_phase=cur_phase,
                        source_location=ev.source_loc,
                        message=f"Unsupported SPIR-V op {ev.op_name!r} in space {ev.space!r}: {ev.detail}".strip(),
                    )
                )
                continue

            if isinstance(ev, BarrierEvent):
                if ev.memory_semantics in WEAK_BARRIER_SEMANTICS:
                    issues.append(
                        EventIssue(
                            code="WEAK_BARRIER_SEMANTICS",
                            verdict_impact="failed",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=0,
                            lane_id=0,
                            byte_offset=0,
                            access_bytes=0,
                            bound_bytes=0,
                            binding_or_region="barrier",
                            barrier_phase=ev.barrier_phase_before,
                            source_location=ev.source_loc,
                            message=f"Insufficient barrier memory_semantics {ev.memory_semantics!r}",
                        )
                    )
                elif ev.memory_semantics not in STRONG_BARRIER_SEMANTICS:
                    issues.append(
                        EventIssue(
                            code="UNSUPPORTED_BARRIER_SEMANTICS",
                            verdict_impact="unsupported",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=0,
                            lane_id=0,
                            byte_offset=0,
                            access_bytes=0,
                            bound_bytes=0,
                            binding_or_region="barrier",
                            barrier_phase=ev.barrier_phase_before,
                            source_location=ev.source_loc,
                            message=f"Unrecognized barrier memory_semantics {ev.memory_semantics!r}",
                        )
                    )

                if ev.barrier_phase_before != cur_phase or ev.barrier_phase_after != ev.barrier_phase_before + 1:
                    issues.append(
                        EventIssue(
                            code="INVALID_BARRIER_PHASE_TRANSITION",
                            verdict_impact="failed",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=0,
                            lane_id=0,
                            byte_offset=0,
                            access_bytes=0,
                            bound_bytes=0,
                            binding_or_region="barrier",
                            barrier_phase=ev.barrier_phase_before,
                            source_location=ev.source_loc,
                            message=(
                                f"Barrier transition {ev.barrier_phase_before}->{ev.barrier_phase_after} "
                                f"expected {cur_phase}->{cur_phase + 1}"
                            ),
                        )
                    )
                if ev.barrier_phase_after > cur_phase:
                    cur_phase = ev.barrier_phase_after
                if ev.memory_semantics in STORAGE_BARRIER_SEMANTICS:
                    cur_storage_epoch += 1
                continue

            # MemoryEvent
            if ev.space not in VALID_SPACES:
                issues.append(
                    EventIssue(
                        code="UNSUPPORTED_MEMORY_SPACE",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=0,
                        binding_or_region=f"space:{ev.space}",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"Unsupported memory space {ev.space!r}",
                    )
                )
                continue

            if ev.op not in VALID_MEM_OPS:
                issues.append(
                    EventIssue(
                        code="UNSUPPORTED_MEMORY_OP",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=0,
                        binding_or_region=(
                            f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
                        ),
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"Unsupported memory op {ev.op!r}",
                    )
                )
                continue

            if ev.predicate and ev.barrier_phase != cur_phase:
                issues.append(
                    EventIssue(
                        code="BARRIER_PHASE_MISMATCH",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=0,
                        binding_or_region=(
                            f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
                        ),
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"Event barrier_phase={ev.barrier_phase} != active workgroup phase={cur_phase}",
                    )
                )

            if not ev.predicate:
                continue

            if ev.space == "storage":
                b_obj = None if ev.binding is None else binding_map.get(ev.binding)
                if b_obj is None:
                    issues.append(
                        EventIssue(
                            code="MISSING_BUFFER_BINDING",
                            verdict_impact="unsupported",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=0,
                            binding_or_region=f"binding:{ev.binding}",
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=f"MemoryEvent references missing BufferBinding {ev.binding!r}",
                        )
                    )
                    continue
                _check_memory_event_properties(trace, ev, b_obj, None, issues)
                if ev.access_bytes > 0:
                    target_key = f"binding:{b_obj.binding}"
                    gkey = (None, -1, "storage", target_key)
                    grouped_accesses.setdefault(gkey, []).append(
                        _FastAccessRec(
                            seq_idx=seq_idx,
                            phys_start=ev.byte_offset,
                            phys_end=ev.byte_offset + ev.access_bytes,
                            op=ev.op,
                            space="storage",
                            thread_id=(ev.workgroup_id, ev.subgroup_id, ev.lane_id),
                            storage_epoch=cur_storage_epoch,
                            event=ev,
                            bound_bytes=b_obj.byte_size,
                            target_label=f"binding:{b_obj.binding} ({b_obj.view_name})",
                        )
                    )
            else:
                r_obj = None if ev.region_name is None else region_map.get(ev.region_name)
                if r_obj is None:
                    issues.append(
                        EventIssue(
                            code="MISSING_SHARED_REGION",
                            verdict_impact="unsupported",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=0,
                            binding_or_region=f"shared:{ev.region_name}",
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=f"MemoryEvent references missing SharedMemRegion {ev.region_name!r}",
                        )
                    )
                    continue
                _check_memory_event_properties(trace, ev, None, r_obj, issues)
                if r_obj.alias_group is not None:
                    akey = (ev.workgroup_id, ev.barrier_phase, r_obj.alias_group)
                    alias_groups.setdefault(akey, []).append((seq_idx, ev, r_obj.name))
                if ev.access_bytes > 0:
                    target_key = r_obj.alias_group if r_obj.alias_group is not None else r_obj.name
                    gkey = (ev.workgroup_id, ev.barrier_phase, "shared", target_key)
                    phys_start = r_obj.byte_offset + ev.byte_offset
                    grouped_accesses.setdefault(gkey, []).append(
                        _FastAccessRec(
                            seq_idx=seq_idx,
                            phys_start=phys_start,
                            phys_end=phys_start + ev.access_bytes,
                            op=ev.op,
                            space="shared",
                            thread_id=(ev.workgroup_id, ev.subgroup_id, ev.lane_id),
                            storage_epoch=0,
                            event=ev,
                            bound_bytes=r_obj.byte_size,
                            target_label=f"shared:{r_obj.name}",
                        )
                    )

    # Pass 3a: Alias-group phase lifetime check (cannot mix distinct regions in same alias_group & phase)
    for (wg_id, phase, alias_group), entries in alias_groups.items():
        entries_sorted = sorted(entries, key=lambda x: x[0])
        first_region = entries_sorted[0][2]
        for _, ev, rname in entries_sorted[1:]:
            if rname != first_region:
                r_obj = region_map[rname]
                issues.append(
                    EventIssue(
                        code="COOPMAT_ALIAS_SAME_PHASE_CONFLICT",
                        verdict_impact="failed",
                        workgroup_id=wg_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=r_obj.byte_size,
                        binding_or_region=f"shared:{rname}",
                        barrier_phase=phase,
                        source_location=ev.source_loc,
                        message=(
                            f"Alias group {alias_group!r} mixed regions {first_region!r} and {rname!r} "
                            f"in barrier_phase={phase} without an intervening barrier"
                        ),
                    )
                )

    # Pass 3b: Interval sweep-line race detector per (wg_or_global, phase_or_global, space, target)
    for (_wg_id_key, _phase_key, space, _target), recs in grouped_accesses.items():
        by_seq = {r.seq_idx: r for r in recs}
        ordered = sorted(recs, key=lambda r: (r.phys_start, r.phys_end, r.seq_idx))
        active: list[_FastAccessRec] = []
        earliest_conflict: dict[tuple[int, str], tuple[int, str]] = {}

        for cur in ordered:
            active = [p for p in active if p.phys_end > cur.phys_start]
            for prev in active:
                if prev.thread_id == cur.thread_id:
                    continue
                if prev.op == "load" and cur.op == "load":
                    continue
                if space == "storage" and _storage_accesses_synchronized(
                    prev.event.workgroup_id,
                    prev.storage_epoch,
                    cur.event.workgroup_id,
                    cur.storage_epoch,
                ):
                    continue
                earlier, later = (prev, cur) if prev.seq_idx < cur.seq_idx else (cur, prev)
                ov_start = max(earlier.phys_start, later.phys_start)
                ov_end = min(earlier.phys_end, later.phys_end)
                code, msg = _race_code_and_msg(
                    space,
                    earlier.op,
                    later.op,
                    earlier.thread_id,
                    later.thread_id,
                    ov_start,
                    ov_end,
                    later.event.barrier_phase,
                )
                ck = (later.seq_idx, code)
                if ck not in earliest_conflict or earlier.seq_idx < earliest_conflict[ck][0]:
                    earliest_conflict[ck] = (earlier.seq_idx, msg)
            active.append(cur)

        for (later_seq, code), (_earlier_seq, msg) in sorted(earliest_conflict.items()):
            rec = by_seq[later_seq]
            ev = rec.event
            issues.append(
                EventIssue(
                    code=code,
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=rec.bound_bytes,
                    binding_or_region=rec.target_label,
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=msg,
                )
            )

    sorted_issues = _sort_issues(issues)
    return VerificationResult(
        verdict=_derive_verdict(issues),
        issues=sorted_issues,
        checker="verify_trace_fast",
    )


# =============================================================================
# PATH 2: NAIVE SCALAR REFERENCE CHECKER (EXECUTION-ORDER SIMULATION)
# =============================================================================


def verify_trace_reference(trace: KernelTrace) -> VerificationResult:
    """
    Naive scalar reference checker: simulates events strictly in execution order
    and maintains explicit per-(workgroup_id, barrier_phase, space, target)
    interval history logs for byte-range conflict checks.
    """
    issues: list[EventIssue] = []
    loc = _default_loc(trace)

    _check_launch_and_class(trace, issues)

    # Naive O(n^2) duplicate / mixed-view scan over bindings
    seen_bindings: list[BufferBinding] = []
    binding_lookup: dict[int, BufferBinding] = {}
    for b in trace.bindings:
        for prev in seen_bindings:
            if prev.binding == b.binding:
                if (
                    prev.view_name != b.view_name
                    or prev.element_type != b.element_type
                    or prev.element_bytes != b.element_bytes
                    or prev.stride_bytes != b.stride_bytes
                    or prev.byte_size != b.byte_size
                ):
                    issues.append(
                        EventIssue(
                            code="MIXED_BINDING_VIEW_ALIAS",
                            verdict_impact="failed",
                            workgroup_id=(0, 0, 0),
                            subgroup_id=0,
                            lane_id=0,
                            byte_offset=0,
                            access_bytes=b.element_bytes,
                            bound_bytes=max(0, b.byte_size),
                            binding_or_region=f"binding:{b.binding} ({b.view_name})",
                            barrier_phase=0,
                            source_location=loc,
                            message=(
                                f"Mixed SSBO view aliasing on binding={b.binding}: "
                                f"{prev.view_name!r}/{prev.element_type!r}/stride={prev.stride_bytes} vs "
                                f"{b.view_name!r}/{b.element_type!r}/stride={b.stride_bytes}"
                            ),
                        )
                    )
                elif trace.launch.kernel_class == "iq_packed_view":
                    issues.append(
                        EventIssue(
                            code="DUPLICATE_BINDING_ENTRY",
                            verdict_impact="failed",
                            workgroup_id=(0, 0, 0),
                            subgroup_id=0,
                            lane_id=0,
                            byte_offset=0,
                            access_bytes=b.element_bytes,
                            bound_bytes=max(0, b.byte_size),
                            binding_or_region=f"binding:{b.binding} ({b.view_name})",
                            barrier_phase=0,
                            source_location=loc,
                            message=f"Duplicate binding={b.binding} declaration in iq_packed_view",
                        )
                    )
                break
        if b.binding not in binding_lookup:
            binding_lookup[b.binding] = b
        seen_bindings.append(b)
        _check_binding_class_invariants(trace, b, issues)

    # Naive O(n^2) shared-region duplicate + non-aliased overlap scan
    seen_regions: list[SharedMemRegion] = []
    region_lookup: dict[str, SharedMemRegion] = {}
    for r in trace.shared_regions:
        if r.byte_offset < 0 or r.byte_size <= 0 or r.elem_align <= 0:
            issues.append(
                EventIssue(
                    code="INVALID_SHARED_REGION",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=r.byte_offset,
                    access_bytes=r.byte_size,
                    bound_bytes=max(0, r.byte_size),
                    binding_or_region=f"shared:{r.name}",
                    barrier_phase=0,
                    source_location=loc,
                    message=f"Invalid shared region {r.name!r} offset={r.byte_offset} size={r.byte_size}",
                )
            )
        if r.name in region_lookup:
            issues.append(
                EventIssue(
                    code="DUPLICATE_SHARED_REGION",
                    verdict_impact="failed",
                    workgroup_id=(0, 0, 0),
                    subgroup_id=0,
                    lane_id=0,
                    byte_offset=r.byte_offset,
                    access_bytes=r.byte_size,
                    bound_bytes=max(0, r.byte_size),
                    binding_or_region=f"shared:{r.name}",
                    barrier_phase=0,
                    source_location=loc,
                    message=f"Duplicate shared memory region name {r.name!r}",
                )
            )
        else:
            region_lookup[r.name] = r
        for prev_r in seen_regions:
            ov = prev_r.byte_offset < (r.byte_offset + r.byte_size) and r.byte_offset < (prev_r.byte_offset + prev_r.byte_size)
            same_alias = (
                r.alias_group is not None
                and prev_r.alias_group is not None
                and r.alias_group == prev_r.alias_group
            )
            if ov and not same_alias and r.name != prev_r.name:
                # Emit with cur_r >= prev_r order consistent with physical layout
                hi, lo = (r, prev_r) if (r.byte_offset, r.byte_offset + r.byte_size, r.name) >= (prev_r.byte_offset, prev_r.byte_offset + prev_r.byte_size, prev_r.name) else (prev_r, r)
                issues.append(
                    EventIssue(
                        code="SHARED_REGION_UNINTENDED_OVERLAP",
                        verdict_impact="failed",
                        workgroup_id=(0, 0, 0),
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=hi.byte_offset,
                        access_bytes=hi.byte_size,
                        bound_bytes=lo.byte_offset + lo.byte_size,
                        binding_or_region=f"shared:{hi.name}",
                        barrier_phase=0,
                        source_location=loc,
                        message=(
                            f"Shared regions {lo.name!r} and {hi.name!r} overlap physically "
                            f"without a matching alias_group"
                        ),
                    )
                )
        seen_regions.append(r)

    _check_coopmat_alias_static(trace, region_lookup, issues)

    # Naive sequential event-by-event simulator
    wg_phase: dict[tuple[int, int, int], int] = {}
    wg_storage_epoch: dict[tuple[int, int, int], int] = {}
    history: dict[
        tuple[tuple[int, int, int] | None, int, str, str],
        list[tuple[int, int, str, tuple[tuple[int, int, int], int, int], int]],
    ] = {}
    alias_first_region: dict[tuple[tuple[int, int, int], int, str], str] = {}

    for ev in trace.events:
        wg_id = ev.workgroup_id
        cur_phase = wg_phase.get(wg_id, 0)

        if isinstance(ev, UnknownOpEvent):
            issues.append(
                EventIssue(
                    code="UNKNOWN_SPIRV_OP",
                    verdict_impact="unsupported",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=0,
                    access_bytes=0,
                    bound_bytes=0,
                    binding_or_region=f"unknown:{ev.op_name}",
                    barrier_phase=cur_phase,
                    source_location=ev.source_loc,
                    message=f"Unsupported SPIR-V op {ev.op_name!r} in space {ev.space!r}: {ev.detail}".strip(),
                )
            )
            continue

        if isinstance(ev, BarrierEvent):
            if ev.memory_semantics in WEAK_BARRIER_SEMANTICS:
                issues.append(
                    EventIssue(
                        code="WEAK_BARRIER_SEMANTICS",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=0,
                        access_bytes=0,
                        bound_bytes=0,
                        binding_or_region="barrier",
                        barrier_phase=ev.barrier_phase_before,
                        source_location=ev.source_loc,
                        message=f"Insufficient barrier memory_semantics {ev.memory_semantics!r}",
                    )
                )
            elif ev.memory_semantics not in STRONG_BARRIER_SEMANTICS:
                issues.append(
                    EventIssue(
                        code="UNSUPPORTED_BARRIER_SEMANTICS",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=0,
                        access_bytes=0,
                        bound_bytes=0,
                        binding_or_region="barrier",
                        barrier_phase=ev.barrier_phase_before,
                        source_location=ev.source_loc,
                        message=f"Unrecognized barrier memory_semantics {ev.memory_semantics!r}",
                    )
                )
            if ev.barrier_phase_before != cur_phase or ev.barrier_phase_after != ev.barrier_phase_before + 1:
                issues.append(
                    EventIssue(
                        code="INVALID_BARRIER_PHASE_TRANSITION",
                        verdict_impact="failed",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=0,
                        lane_id=0,
                        byte_offset=0,
                        access_bytes=0,
                        bound_bytes=0,
                        binding_or_region="barrier",
                        barrier_phase=ev.barrier_phase_before,
                        source_location=ev.source_loc,
                        message=(
                            f"Barrier transition {ev.barrier_phase_before}->{ev.barrier_phase_after} "
                            f"expected {cur_phase}->{cur_phase + 1}"
                        ),
                    )
                )
            if ev.barrier_phase_after > cur_phase:
                wg_phase[wg_id] = ev.barrier_phase_after
            if ev.memory_semantics in STORAGE_BARRIER_SEMANTICS:
                wg_storage_epoch[wg_id] = wg_storage_epoch.get(wg_id, 0) + 1
            continue

        # MemoryEvent
        if ev.space not in VALID_SPACES:
            issues.append(
                EventIssue(
                    code="UNSUPPORTED_MEMORY_SPACE",
                    verdict_impact="unsupported",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=0,
                    binding_or_region=f"space:{ev.space}",
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"Unsupported memory space {ev.space!r}",
                )
            )
            continue

        if ev.op not in VALID_MEM_OPS:
            issues.append(
                EventIssue(
                    code="UNSUPPORTED_MEMORY_OP",
                    verdict_impact="unsupported",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=0,
                    binding_or_region=(
                        f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
                    ),
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"Unsupported memory op {ev.op!r}",
                )
            )
            continue

        if ev.predicate and ev.barrier_phase != cur_phase:
            issues.append(
                EventIssue(
                    code="BARRIER_PHASE_MISMATCH",
                    verdict_impact="failed",
                    workgroup_id=ev.workgroup_id,
                    subgroup_id=ev.subgroup_id,
                    lane_id=ev.lane_id,
                    byte_offset=ev.byte_offset,
                    access_bytes=ev.access_bytes,
                    bound_bytes=0,
                    binding_or_region=(
                        f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
                    ),
                    barrier_phase=ev.barrier_phase,
                    source_location=ev.source_loc,
                    message=f"Event barrier_phase={ev.barrier_phase} != active workgroup phase={cur_phase}",
                )
            )

        if not ev.predicate:
            continue

        if ev.space == "storage":
            b_obj = None if ev.binding is None else binding_lookup.get(ev.binding)
            if b_obj is None:
                issues.append(
                    EventIssue(
                        code="MISSING_BUFFER_BINDING",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=0,
                        binding_or_region=f"binding:{ev.binding}",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"MemoryEvent references missing BufferBinding {ev.binding!r}",
                    )
                )
                continue
            _check_memory_event_properties(trace, ev, b_obj, None, issues)
            if ev.access_bytes <= 0:
                continue
            phys_start = ev.byte_offset
            phys_end = ev.byte_offset + ev.access_bytes
            hkey = (None, -1, "storage", f"binding:{b_obj.binding}")
            bound_bytes = b_obj.byte_size
            target_label = f"binding:{b_obj.binding} ({b_obj.view_name})"
        else:
            r_obj = None if ev.region_name is None else region_lookup.get(ev.region_name)
            if r_obj is None:
                issues.append(
                    EventIssue(
                        code="MISSING_SHARED_REGION",
                        verdict_impact="unsupported",
                        workgroup_id=ev.workgroup_id,
                        subgroup_id=ev.subgroup_id,
                        lane_id=ev.lane_id,
                        byte_offset=ev.byte_offset,
                        access_bytes=ev.access_bytes,
                        bound_bytes=0,
                        binding_or_region=f"shared:{ev.region_name}",
                        barrier_phase=ev.barrier_phase,
                        source_location=ev.source_loc,
                        message=f"MemoryEvent references missing SharedMemRegion {ev.region_name!r}",
                    )
                )
                continue
            _check_memory_event_properties(trace, ev, None, r_obj, issues)
            if r_obj.alias_group is not None:
                akey = (wg_id, ev.barrier_phase, r_obj.alias_group)
                if akey not in alias_first_region:
                    alias_first_region[akey] = r_obj.name
                elif alias_first_region[akey] != r_obj.name:
                    issues.append(
                        EventIssue(
                            code="COOPMAT_ALIAS_SAME_PHASE_CONFLICT",
                            verdict_impact="failed",
                            workgroup_id=wg_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=r_obj.byte_size,
                            binding_or_region=f"shared:{r_obj.name}",
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=(
                                f"Alias group {r_obj.alias_group!r} mixed regions "
                                f"{alias_first_region[akey]!r} and {r_obj.name!r} "
                                f"in barrier_phase={ev.barrier_phase} without an intervening barrier"
                            ),
                        )
                    )
            if ev.access_bytes <= 0:
                continue
            phys_start = r_obj.byte_offset + ev.byte_offset
            phys_end = phys_start + ev.access_bytes
            target_key = r_obj.alias_group if r_obj.alias_group is not None else r_obj.name
            hkey = (wg_id, ev.barrier_phase, "shared", target_key)
            bound_bytes = r_obj.byte_size
            target_label = f"shared:{r_obj.name}"

        tid = (ev.workgroup_id, ev.subgroup_id, ev.lane_id)
        cur_storage_epoch = wg_storage_epoch.get(wg_id, 0)
        prior_list = history.setdefault(hkey, [])
        recorded_codes: set[str] = set()
        for p_start, p_end, p_op, p_tid, p_epoch in prior_list:
            if p_tid == tid:
                continue
            if p_op == "load" and ev.op == "load":
                continue
            if ev.space == "storage" and _storage_accesses_synchronized(
                p_tid[0], p_epoch, wg_id, cur_storage_epoch
            ):
                continue
            if p_start < phys_end and phys_start < p_end:
                ov_start = max(p_start, phys_start)
                ov_end = min(p_end, phys_end)
                code, msg = _race_code_and_msg(
                    ev.space,
                    p_op,
                    ev.op,
                    p_tid,
                    tid,
                    ov_start,
                    ov_end,
                    ev.barrier_phase,
                )
                if code not in recorded_codes:
                    recorded_codes.add(code)
                    issues.append(
                        EventIssue(
                            code=code,
                            verdict_impact="failed",
                            workgroup_id=ev.workgroup_id,
                            subgroup_id=ev.subgroup_id,
                            lane_id=ev.lane_id,
                            byte_offset=ev.byte_offset,
                            access_bytes=ev.access_bytes,
                            bound_bytes=bound_bytes,
                            binding_or_region=target_label,
                            barrier_phase=ev.barrier_phase,
                            source_location=ev.source_loc,
                            message=msg,
                        )
                    )
        prior_list.append((phys_start, phys_end, ev.op, tid, cur_storage_epoch if ev.space == "storage" else 0))

    sorted_issues = _sort_issues(issues)
    return VerificationResult(
        verdict=_derive_verdict(issues),
        issues=sorted_issues,
        checker="verify_trace_reference",
    )


# =============================================================================
# DUAL-PATH ENTRYPOINT + DETERMINISTIC CERTIFICATE EXPORT + CLI
# =============================================================================


def verify_trace(trace: KernelTrace) -> VerificationResult:
    """
    Run BOTH `verify_trace_fast` and `verify_trace_reference` and assert
    100% agreement (`holdsPar_eq` and `issuesWith_eq`) before returning.
    """
    fast_res = verify_trace_fast(trace)
    ref_res = verify_trace_reference(trace)

    holds_par_eq = fast_res.verdict == ref_res.verdict
    fast_keys = [i.canonical_key() for i in fast_res.issues]
    ref_keys = [i.canonical_key() for i in ref_res.issues]
    issues_with_eq = fast_keys == ref_keys

    if not (holds_par_eq and issues_with_eq):
        raise VerifierDiscrepancyError(
            f"Dual-path discrepancy: fast={fast_res.verdict} ({len(fast_keys)} issues) "
            f"vs ref={ref_res.verdict} ({len(ref_keys)} issues); "
            f"fast_only={set(fast_keys) - set(ref_keys)}, ref_only={set(ref_keys) - set(fast_keys)}"
        )

    return VerificationResult(
        verdict=fast_res.verdict,
        issues=fast_res.issues,
        checker="dual(verify_trace_fast,verify_trace_reference)",
        holds_par_eq=True,
        issues_with_eq=True,
    )


def build_certificate(
    trace: KernelTrace,
    result: VerificationResult | None = None,
) -> dict[str, Any]:
    """Build deterministic `sandrune.event_trace_cert.v1` JSON certificate."""
    res = verify_trace(trace) if result is None else result
    if res.verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict: {res.verdict!r}")

    n_mem = sum(1 for e in trace.events if isinstance(e, MemoryEvent))
    n_bar = sum(1 for e in trace.events if isinstance(e, BarrierEvent))
    n_unk = sum(1 for e in trace.events if isinstance(e, UnknownOpEvent))

    body: dict[str, Any] = {
        "schema": CERT_SCHEMA_V1,
        "verdict": res.verdict,
        "holds_par_eq": bool(res.holds_par_eq),
        "issues_with_eq": bool(res.issues_with_eq),
        "checker": res.checker,
        "spv_sha256": trace.spv_sha256,
        "config": {
            "launch": trace.launch.to_dict(),
            "bindings": [b.to_dict() for b in trace.bindings],
            "shared_regions": [r.to_dict() for r in trace.shared_regions],
            "params": dict(trace.params),
        },
        "trace_summary": {
            "total_events": len(trace.events),
            "memory_events": n_mem,
            "barrier_events": n_bar,
            "unknown_events": n_unk,
        },
        "trace_sha256": _sha256_canonical(trace.to_dict()),
        "issues_count": len(res.issues),
        "issues": [issue.to_dict() for issue in res.issues],
    }
    body["cert_sha256"] = _sha256_canonical(body)
    return body


def verify_certificate(cert: dict[str, Any]) -> bool:
    """Verify integrity & deterministic SHA-256 of a `sandrune.event_trace_cert.v1` certificate."""
    if cert.get("schema") != CERT_SCHEMA_V1:
        return False
    if cert.get("verdict") not in VALID_VERDICTS:
        return False
    expected_sha = cert.get("cert_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    body = {k: v for k, v in cert.items() if k != "cert_sha256"}
    if _sha256_canonical(body) != expected_sha:
        return False
    issues = cert.get("issues", [])
    if len(issues) != cert.get("issues_count"):
        return False
    has_fail = any(i.get("verdict_impact") == "failed" for i in issues)
    has_unsup = any(i.get("verdict_impact") == "unsupported" for i in issues)
    expected_verdict = "failed" if has_fail else ("unsupported" if has_unsup else "proved")
    return cert.get("verdict") == expected_verdict


def _run_builtin_self_test() -> dict[str, Any]:
    """Quick built-in self-test verifying all 5 classes + fail-closed unsupported check."""
    loc = SourceLocation(file="self_test.comp", line=10, col=1, spv_id=42)
    valid = KernelTrace(
        launch=KernelLaunchConfig("q1_0_selftest", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 288)],
        shared_regions=[],
        events=[
            MemoryEvent(
                op="load",
                space="storage",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=0,
                binding=0,
                view_name="data_a_sb8",
                region_name=None,
                byte_offset=144,
                access_bytes=16,
                align_bytes=16,
                barrier_phase=0,
                predicate=True,
                source_loc=loc,
                logical_coords={"sb": 1},
            )
        ],
    )
    corrupt = KernelTrace(
        launch=valid.launch,
        bindings=valid.bindings,
        shared_regions=[],
        events=[
            MemoryEvent(
                op="load",
                space="storage",
                workgroup_id=(0, 0, 0),
                subgroup_id=0,
                lane_id=3,
                binding=0,
                view_name="data_a_sb8",
                region_name=None,
                byte_offset=120,
                access_bytes=16,
                align_bytes=16,
                barrier_phase=0,
                predicate=True,
                source_loc=loc,
            )
        ],
    )
    unsup = KernelTrace(
        launch=valid.launch,
        bindings=valid.bindings,
        shared_regions=[],
        events=[UnknownOpEvent("OpAtomicXor", "storage", (0, 0, 0), 0, 0, loc, "atomic unsupported")],
    )
    r1 = verify_trace(valid)
    r2 = verify_trace(corrupt)
    r3 = verify_trace(unsup)
    ok = r1.verdict == "proved" and r2.verdict == "failed" and r3.verdict == "unsupported"
    return {
        "ok": ok,
        "valid_verdict": r1.verdict,
        "corrupt_verdict": r2.verdict,
        "unsupported_verdict": r3.verdict,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.verify_spirv.event_verifier",
        description="Sandrune SPIR-V Bounds/Ownership/Barrier Event Trace Verifier",
    )
    ap.add_argument("trace_json", nargs="?", help="Path to KernelTrace JSON file")
    ap.add_argument("--json", action="store_true", help="Emit sandrune.event_trace_cert.v1 JSON on stdout")
    ap.add_argument("--self-test", action="store_true", help="Run built-in smoke self-test")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        res = _run_builtin_self_test()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"event_verifier self-test: {'PASS' if res['ok'] else 'FAIL'} ({res})")
        return 0 if res["ok"] else 1

    if not args.trace_json:
        ap.print_help(sys.stderr)
        return 2

    try:
        raw = json.loads(Path(args.trace_json).read_text(encoding="utf-8"))
        trace = KernelTrace.from_dict(raw)
        result = verify_trace(trace)
        cert = build_certificate(trace, result)
    except Exception as exc:
        if args.json:
            print(json.dumps({"schema": CERT_SCHEMA_V1, "verdict": "unsupported", "error": str(exc)}, indent=2))
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 2

    if args.json:
        print(json.dumps(cert, indent=2))
    else:
        print(
            f"[{cert['verdict'].upper()}] {trace.launch.kernel_name} ({trace.launch.kernel_class}) | "
            f"events={cert['trace_summary']['total_events']} issues={cert['issues_count']} | "
            f"cert={cert['cert_sha256'][:16]}"
        )
        for iss in cert["issues"]:
            sl = iss["source_location"]
            print(
                f"  - [{iss['verdict_impact']}] {iss['code']} wg={iss['workgroup_id']} "
                f"sg={iss['subgroup_id']} lane={iss['lane_id']} off={iss['byte_offset']} "
                f"phase={iss['barrier_phase']} @ {sl['file']}:{sl['line']} :: {iss['message']}"
            )

    if cert["verdict"] == "proved":
        return 0
    if cert["verdict"] == "failed":
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
