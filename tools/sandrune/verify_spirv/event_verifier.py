"""
Pure-stdlib SPIR-V Bounds / Ownership / Barrier Event Trace Verifier.

Dual-path (`verify_trace_fast` + `verify_trace_reference`) verifier for
Sandrune's 5 Vulkan/SPIR-V kernel invariant classes:
`q1_0_sb8`, `mxfp4_sb16`, `iq_packed_view`, `mul_mm_tail`, `coopmat_alias`.
Zero external dependencies (no Z3, numpy, CEGIS, lifter, or GPU calls).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field, fields as dc_fields
from pathlib import Path
from typing import Any, ClassVar, Union

KERNEL_CLASSES = frozenset({"q1_0_sb8", "mxfp4_sb16", "iq_packed_view", "mul_mm_tail", "coopmat_alias"})
VALID_SPACES = frozenset({"storage", "shared"})
VALID_MEM_OPS = frozenset({"load", "store"})
VALID_VERDICTS = frozenset({"proved", "failed", "unsupported"})

STRONG_BARRIER_SEMANTICS = frozenset(
    {"acquire_release", "workgroup_acquire_release", "workgroup_shared", "storage_and_shared", "all_memory"}
)
STORAGE_BARRIER_SEMANTICS = frozenset({"storage_and_shared", "all_memory"})
WEAK_BARRIER_SEMANTICS = frozenset({"", "none", "relaxed", "subgroup_only"})

CERT_SCHEMA_V1 = "sandrune.event_trace_cert.v1"
DEFAULT_AGX_SHMEM_BYTES = 32768

_TAIL_RECOGNIZED_KEYS = (
    "loadc_b", "l", "col_b", "dst_col_b", "dst_row_a", "loadr_a",
    "k_local", "global_n", "global_k", "global_m",
)
_TAIL_A_ONLY = ("dst_row_a", "loadr_a", "global_m")
_TAIL_B_ONLY = ("loadc_b", "l", "col_b", "dst_col_b", "global_n")
_TAIL_D_FORBIDDEN = ("loadc_b", "l", "col_b", "dst_col_b", "dst_row_a", "loadr_a", "k_local", "global_k")
_TAIL_BOUND_RULES = (
    ("dst_col_b", "BN", "MUL_MM_SHMEM_TAIL_OOB"), ("dst_row_a", "BM", "MUL_MM_SHMEM_TAIL_OOB"),
    ("loadr_a", "BM", "MUL_MM_SHMEM_TAIL_OOB"), ("k_local", "BK", "MUL_MM_BK_TAIL_OOB"),
    ("global_n", "N", "MUL_MM_GLOBAL_TAIL_OOB"), ("global_k", "K", "MUL_MM_GLOBAL_TAIL_OOB"),
    ("global_m", "M", "MUL_MM_GLOBAL_TAIL_OOB"),
)
_SB_SPECS: dict[str, tuple[int, int, str, str, str]] = {
    "q1_0_sb8": (144, 128, "Q1_0_SB8", "d", "q1_0_sb8"),
    "mxfp4_sb16": (272, 256, "MXFP4_SB16", "e", "mxfp4_sb16"),
}


class VerifierDiscrepancyError(RuntimeError):
    """Raised if verify_trace_fast and verify_trace_reference ever diverge."""


def _parse_vec3(raw: Any, err_msg: str = "workgroup_id must be a 3-tuple") -> tuple[int, int, int]:
    t = tuple(int(x) for x in raw)
    if len(t) != 3:
        raise ValueError(err_msg)
    return (t[0], t[1], t[2])


def _int_opt(val: Any) -> int | None:
    return None if val is None else int(val)


def _ser_val(v: Any) -> Any:
    if hasattr(v, "to_dict"):
        return v.to_dict()
    if isinstance(v, (tuple, list)):
        return [_ser_val(x) for x in v]
    if isinstance(v, dict):
        return dict(v)
    return bool(v) if isinstance(v, bool) else (int(v) if isinstance(v, int) else v)


class _DictMixin:
    _kind: ClassVar[str | None] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self._kind} if self._kind is not None else {}
        for f in dc_fields(self):
            out[f.name] = _ser_val(getattr(self, f.name))
        return out


@dataclass(frozen=True)
class SourceLocation(_DictMixin):
    file: str
    line: int
    col: int = 0
    spv_id: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceLocation":
        return cls(str(data["file"]), int(data["line"]), int(data.get("col", 0)), int(data.get("spv_id", 0)))


@dataclass(frozen=True)
class KernelLaunchConfig(_DictMixin):
    kernel_name: str
    kernel_class: str
    workgroups: tuple[int, int, int]
    workgroup_size: tuple[int, int, int]
    subgroup_size: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KernelLaunchConfig":
        msg = "workgroups and workgroup_size must be 3-tuples"
        return cls(
            str(data["kernel_name"]), str(data["kernel_class"]),
            _parse_vec3(data["workgroups"], msg), _parse_vec3(data["workgroup_size"], msg), int(data["subgroup_size"]),
        )


@dataclass(frozen=True)
class BufferBinding(_DictMixin):
    binding: int
    view_name: str
    element_type: str
    element_bytes: int
    stride_bytes: int
    byte_size: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BufferBinding":
        return cls(
            int(data["binding"]), str(data["view_name"]), str(data["element_type"]),
            int(data["element_bytes"]), int(data["stride_bytes"]), int(data["byte_size"]),
        )


@dataclass(frozen=True)
class SharedMemRegion(_DictMixin):
    name: str
    byte_offset: int
    byte_size: int
    alias_group: str | None = None
    elem_align: int = 4

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SharedMemRegion":
        return cls(str(data["name"]), int(data["byte_offset"]), int(data["byte_size"]), data.get("alias_group"), int(data.get("elem_align", 4)))


@dataclass(frozen=True)
class MemoryEvent(_DictMixin):
    _kind: ClassVar[str | None] = "memory"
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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEvent":
        lc = data.get("logical_coords")
        return cls(
            str(data["op"]), str(data["space"]), _parse_vec3(data["workgroup_id"]),
            int(data["subgroup_id"]), int(data["lane_id"]), _int_opt(data.get("binding")),
            str(data.get("view_name", "")), data.get("region_name"),
            int(data["byte_offset"]), int(data["access_bytes"]), int(data["align_bytes"]),
            int(data["barrier_phase"]), bool(data["predicate"]), SourceLocation.from_dict(data["source_loc"]),
            {str(k): int(v) for k, v in lc.items()} if lc is not None else None, _int_opt(data.get("owner_lane_id")),
        )


@dataclass(frozen=True)
class BarrierEvent(_DictMixin):
    _kind: ClassVar[str | None] = "barrier"
    workgroup_id: tuple[int, int, int]
    barrier_phase_before: int
    barrier_phase_after: int
    memory_semantics: str
    source_loc: SourceLocation

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BarrierEvent":
        return cls(
            _parse_vec3(data["workgroup_id"]), int(data["barrier_phase_before"]),
            int(data["barrier_phase_after"]), str(data["memory_semantics"]), SourceLocation.from_dict(data["source_loc"]),
        )


@dataclass(frozen=True)
class UnknownOpEvent(_DictMixin):
    _kind: ClassVar[str | None] = "unknown"
    op_name: str
    space: str
    workgroup_id: tuple[int, int, int]
    subgroup_id: int
    lane_id: int
    source_loc: SourceLocation
    detail: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnknownOpEvent":
        return cls(
            str(data["op_name"]), str(data["space"]), _parse_vec3(data["workgroup_id"]),
            int(data["subgroup_id"]), int(data["lane_id"]), SourceLocation.from_dict(data["source_loc"]), str(data.get("detail", "")),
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
class KernelTrace(_DictMixin):
    launch: KernelLaunchConfig
    bindings: list[BufferBinding]
    shared_regions: list[SharedMemRegion]
    events: list[TraceEvent]
    params: dict[str, Any] = field(default_factory=dict)
    spv_sha256: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KernelTrace":
        return cls(
            KernelLaunchConfig.from_dict(data["launch"]),
            [BufferBinding.from_dict(b) for b in data.get("bindings", [])],
            [SharedMemRegion.from_dict(r) for r in data.get("shared_regions", [])],
            [_event_from_dict(ev) for ev in data.get("events", [])],
            dict(data.get("params", {})), data.get("spv_sha256"),
        )


@dataclass(frozen=True)
class EventIssue(_DictMixin):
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
        sl = self.source_location
        return (
            self.code, self.verdict_impact, self.workgroup_id, self.subgroup_id, self.lane_id,
            self.byte_offset, self.access_bytes, self.bound_bytes, self.binding_or_region,
            self.barrier_phase, (sl.file, sl.line, sl.col, sl.spv_id),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EventIssue":
        return cls(
            str(data["code"]), str(data["verdict_impact"]), _parse_vec3(data["workgroup_id"]),
            int(data["subgroup_id"]), int(data["lane_id"]), int(data["byte_offset"]),
            int(data["access_bytes"]), int(data["bound_bytes"]), str(data["binding_or_region"]),
            int(data["barrier_phase"]), SourceLocation.from_dict(data["source_location"]), str(data["message"]),
        )


@dataclass(frozen=True)
class VerificationResult(_DictMixin):
    verdict: str
    issues: tuple[EventIssue, ...]
    checker: str
    holds_par_eq: bool = True
    issues_with_eq: bool = True


def _default_loc(trace: KernelTrace) -> SourceLocation:
    return SourceLocation(file=str(trace.params.get("source_file", f"{trace.launch.kernel_name}.comp")), line=0)


def _derive_verdict(issues: list[EventIssue]) -> str:
    if any(i.verdict_impact == "failed" for i in issues):
        return "failed"
    return "unsupported" if any(i.verdict_impact == "unsupported" for i in issues) else "proved"


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def _emit(
    issues: list[EventIssue], code: str, impact: str, target: str, loc: SourceLocation, message: str, *,
    wg: tuple[int, int, int] = (0, 0, 0), sg: int = 0, lane: int = 0,
    byte_offset: int = 0, access_bytes: int = 0, bound_bytes: int = 0, phase: int = 0,
) -> None:
    issues.append(EventIssue(code, impact, wg, sg, lane, byte_offset, access_bytes, bound_bytes, target, phase, loc, message))


def _emit_ev(issues: list[EventIssue], ev: MemoryEvent, code: str, impact: str, target: str, bound_bytes: int, message: str) -> None:
    issues.append(EventIssue(
        code, impact, ev.workgroup_id, ev.subgroup_id, ev.lane_id,
        ev.byte_offset, ev.access_bytes, bound_bytes, target, ev.barrier_phase, ev.source_loc, message,
    ))


def _check_launch_and_class(trace: KernelTrace, issues: list[EventIssue]) -> None:
    loc, launch = _default_loc(trace), trace.launch
    ktarget = f"kernel:{launch.kernel_name}"
    if launch.kernel_class not in KERNEL_CLASSES:
        _emit(issues, "UNSUPPORTED_KERNEL_CLASS", "unsupported", ktarget, loc, f"Unsupported kernel_class {launch.kernel_class!r}")
    if any(d <= 0 for d in launch.workgroups) or any(d <= 0 for d in launch.workgroup_size) or launch.subgroup_size <= 0:
        _emit(issues, "INVALID_LAUNCH_CONFIG", "failed", ktarget, loc, f"Invalid launch dimensions workgroups={launch.workgroups} workgroup_size={launch.workgroup_size} subgroup_size={launch.subgroup_size}")
    if not trace.events:
        _emit(issues, "EMPTY_EVENT_TRACE", "unsupported", ktarget, loc, "Trace contains zero events; refusing vacuous proof")


def _check_binding_class_invariants(trace: KernelTrace, binding: BufferBinding, issues: list[EventIssue]) -> None:
    loc, btarget = _default_loc(trace), f"binding:{binding.binding} ({binding.view_name})"
    if binding.byte_size < 0 or binding.element_bytes <= 0 or binding.stride_bytes <= 0:
        _emit(issues, "INVALID_BINDING_SPEC", "failed", btarget, loc, f"Invalid negative/zero binding geometry on binding {binding.binding}", bound_bytes=max(0, binding.byte_size))
        return
    spec = _SB_SPECS.get(trace.launch.kernel_class)
    if spec is not None:
        sb_sz, _qs_sz, prefix, _tail_name, tag = spec
        if (binding.binding == 0 or tag in binding.element_type.lower()) and (binding.stride_bytes != sb_sz or (binding.stride_bytes % 16) != 0 or (binding.byte_size % sb_sz) != 0):
            _emit(issues, f"{prefix}_STRIDE_INVALID", "failed", btarget, loc, f"{prefix} requires {sb_sz}B 16B-aligned superblocks (got stride={binding.stride_bytes}, byte_size={binding.byte_size})", access_bytes=binding.stride_bytes, bound_bytes=binding.byte_size)


def _check_coopmat_alias_static(trace: KernelTrace, region_map: dict[str, SharedMemRegion], issues: list[EventIssue]) -> None:
    if trace.launch.kernel_class != "coopmat_alias":
        return
    loc, params = _default_loc(trace), trace.params
    use_alias = bool(params.get("use_coopmat_alias", True))
    for flag, code in (("is_bf16", "COOPMAT_ALIAS_DISALLOWED_BF16"), ("is_f32acc", "COOPMAT_ALIAS_DISALLOWED_F32ACC")):
        if use_alias and bool(params.get(flag, False)):
            _emit(issues, code, "failed", "shared:buf_a", loc, f"COOPMAT_STAGE_ALIAS_BUF_A is forbidden when {flag}=True")
    if use_alias:
        bm, bk, pad = int(params.get("BM", 0)), int(params.get("BK", 0)), int(params.get("PAD", 0))
        shmem_stride = int(params.get("SHMEM_STRIDE", (bk // 2 + pad) if bk > 0 else 0))
        num_warps, tm, tn, elem_bytes = int(params.get("NUM_WARPS", 0)), int(params.get("TM", 0)), int(params.get("TN", 0)), int(params.get("elem_bytes", 4))
        if bm <= 0 or shmem_stride <= 0 or num_warps <= 0 or tm <= 0 or tn <= 0 or (tm % 2) != 0 or elem_bytes <= 0:
            _emit(issues, "COOPMAT_ALIAS_PARAMS_INVALID", "failed", "shared:buf_a", loc, f"Invalid coopmat alias params BM={bm} SHMEM_STRIDE={shmem_stride} NUM_WARPS={num_warps} TM={tm} TN={tn} elem_bytes={elem_bytes}")
        else:
            req_bytes, buf_a = max(bm * shmem_stride, num_warps * (tm * tn // 2)) * elem_bytes, region_map.get("buf_a")
            if buf_a is None:
                _emit(issues, "MISSING_SHARED_REGION", "unsupported", "shared:buf_a", loc, "use_coopmat_alias=True requires shared region 'buf_a'", access_bytes=req_bytes)
            else:
                if buf_a.byte_size < req_bytes:
                    _emit(issues, "COOPMAT_ALIAS_CAPACITY_INSUFFICIENT", "failed", "shared:buf_a", loc, f"buf_a capacity {buf_a.byte_size}B < required max(BM*SHMEM_STRIDE, NUM_WARPS*(TM*TN//2))*{elem_bytes} = {req_bytes}B", byte_offset=buf_a.byte_offset, access_bytes=req_bytes, bound_bytes=buf_a.byte_size)
                stage = region_map.get("coopmat_stage")
                if stage is not None:
                    stage_end, buf_a_end = stage.byte_offset + stage.byte_size, buf_a.byte_offset + buf_a.byte_size
                    if stage.alias_group is None or stage.alias_group != buf_a.alias_group or stage.byte_offset < buf_a.byte_offset or stage_end > buf_a_end:
                        _emit(issues, "COOPMAT_ALIAS_REGION_OVERFLOW", "failed", "shared:coopmat_stage", loc, f"coopmat_stage [{stage.byte_offset}, {stage_end}) alias_group={stage.alias_group!r} must share alias_group={buf_a.alias_group!r} and fit inside buf_a [{buf_a.byte_offset}, {buf_a_end})", byte_offset=stage.byte_offset, access_bytes=stage.byte_size, bound_bytes=buf_a.byte_size)
    max_shmem = params.get("max_shmem_bytes", DEFAULT_AGX_SHMEM_BYTES)
    if max_shmem is not None and region_map:
        max_end = max(r.byte_offset + r.byte_size for r in region_map.values())
        if max_end > int(max_shmem):
            _emit(issues, "SHMEM_BUDGET_EXCEEDED", "failed", "shared:__total__", loc, f"Total TG-SRAM span {max_end}B exceeds budget {int(max_shmem)}B", access_bytes=max_end, bound_bytes=int(max_shmem))


def _check_mul_mm_tail_event(
    trace: KernelTrace, ev: MemoryEvent, binding_obj: BufferBinding | None,
    region_obj: SharedMemRegion | None, target_label: str, bound_bytes: int, issues: list[EventIssue],
) -> None:
    lc = ev.logical_coords
    if lc is None:
        if ev.space == "storage" or (ev.space == "shared" and ev.op == "store"):
            _emit_ev(issues, ev, "MISSING_PROOF_METADATA", "unsupported", target_label, bound_bytes, "mul_mm_tail active storage/shared-store event missing logical_coords")
        return
    if not isinstance(lc, dict):
        _emit_ev(issues, ev, "MISSING_PROOF_METADATA", "unsupported", target_label, bound_bytes, "mul_mm_tail logical_coords must be a mapping")
        return

    params = trace.params
    is_pint = lambda v: type(v) is int and v > 0  # noqa: E731
    has_int = lambda k: k in lc and type(lc[k]) is int  # noqa: E731
    missing = [f"invalid_coord_type:{k}" for k in _TAIL_RECOGNIZED_KEYS if k in lc and type(lc[k]) is not int]
    has_col_pair = has_int("loadc_b") and has_int("l")
    if ("loadc_b" in lc) != ("l" in lc):
        missing.append("incomplete_loadc_b_l_pair")

    def _req(coords: tuple[tuple[str, bool], ...], pnames: tuple[str, ...], forbidden: tuple[str, ...], tag: str) -> None:
        missing.extend(lbl for lbl, ok in coords if not ok)
        missing.extend(f"param:{p}" for p in pnames if not is_pint(params.get(p)))
        missing.extend(f"contradictory_coord_for_{tag}:{bk}" for bk in forbidden if bk in lc)

    if ev.space == "shared" and ev.op == "store":
        rname = region_obj.name if region_obj is not None else (ev.region_name or "")
        if rname == "buf_a" or rname.startswith("buf_a_"):
            _req((("dst_row_a|loadr_a", has_int("dst_row_a") or has_int("loadr_a")), ("k_local", has_int("k_local"))), ("BM", "BK"), _TAIL_B_ONLY, "a_tile")
        elif rname in ("buf_b", "buf_b_rm") or rname.startswith("buf_b_"):
            _req((("loadc_b+l|col_b|dst_col_b", has_col_pair or has_int("col_b") or has_int("dst_col_b")), ("k_local", has_int("k_local"))), ("BN", "BK"), _TAIL_A_ONLY, "b_tile")
        else:
            missing.append(f"unrecognized_tail_shared_region:{rname}")
    elif ev.space == "storage" and ev.op == "load":
        vname = binding_obj.view_name if binding_obj is not None else ev.view_name
        is_a, is_b = vname == "data_a" or vname.startswith(("data_a_", "a_")), vname == "data_b" or vname.startswith(("data_b_", "b_"))
        if is_a or (not is_b and vname == "" and ev.binding == 0):
            _req((("global_m", has_int("global_m")), ("global_k", has_int("global_k")), ("k_local", has_int("k_local"))), ("M", "K", "BK"), _TAIL_B_ONLY, "a_load")
        elif is_b or (not is_a and vname == "" and ev.binding == 1):
            _req((("loadc_b+l|col_b", has_col_pair or has_int("col_b")), ("k_local", has_int("k_local")), ("global_n", has_int("global_n")), ("global_k", has_int("global_k"))), ("BN", "BK", "N", "K"), _TAIL_A_ONLY, "b_load")
        else:
            missing.append(f"unrecognized_tail_storage_load_target:{ev.binding}:{vname}")
    elif ev.space == "storage" and ev.op == "store":
        vname = binding_obj.view_name if binding_obj is not None else ev.view_name
        if not (vname == "data_d" or vname.startswith("data_d_") or (vname == "" and ev.binding == 2)):
            missing.append(f"unrecognized_tail_storage_store_target:{ev.binding}:{vname}")
        _req((("global_m", has_int("global_m")), ("global_n", has_int("global_n"))), ("M", "N"), _TAIL_D_FORBIDDEN, "d_store")

    for cond, pname in (
        (has_col_pair or "col_b" in lc or "dst_col_b" in lc, "BN"), ("dst_row_a" in lc or "loadr_a" in lc, "BM"),
        ("k_local" in lc, "BK"), ("global_n" in lc, "N"), ("global_k" in lc, "K"), ("global_m" in lc, "M"),
    ):
        if cond and not is_pint(params.get(pname)):
            missing.append(f"param:{pname}")
    if missing:
        _emit_ev(issues, ev, "MISSING_PROOF_METADATA", "unsupported", target_label, bound_bytes, f"mul_mm_tail missing proof-critical metadata: {','.join(dict.fromkeys(missing))}")

    bn = params.get("BN")
    if has_col_pair and is_pint(bn) and not (0 <= lc["loadc_b"] + lc["l"] < int(bn)):
        _emit_ev(issues, ev, "MUL_MM_LOADC_B_TAIL_OOB", "failed", target_label, bound_bytes, f"loadc_b + l = {lc['loadc_b'] + lc['l']} violates 0 <= loadc_b + l < BN ({int(bn)})")
    elif not has_col_pair and has_int("col_b") and is_pint(bn) and not (0 <= lc["col_b"] < int(bn)):
        _emit_ev(issues, ev, "MUL_MM_LOADC_B_TAIL_OOB", "failed", target_label, bound_bytes, f"col_b = {lc['col_b']} violates 0 <= col_b < BN ({int(bn)})")
    for ckey, pkey, code in _TAIL_BOUND_RULES:
        dim = params.get(pkey)
        if has_int(ckey) and is_pint(dim) and not (0 <= lc[ckey] < int(dim)):
            _emit_ev(issues, ev, code, "failed", target_label, bound_bytes, f"{ckey} = {lc[ckey]} out of [0, {pkey}={int(dim)})")


def _check_memory_event_properties(
    trace: KernelTrace, ev: MemoryEvent, binding_obj: BufferBinding | None,
    region_obj: SharedMemRegion | None, issues: list[EventIssue],
) -> None:
    if not ev.predicate:
        return
    kclass = trace.launch.kernel_class
    target_label = f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
    bound_bytes = binding_obj.byte_size if (ev.space == "storage" and binding_obj is not None) else (region_obj.byte_size if region_obj is not None else 0)
    if ev.access_bytes <= 0:
        _emit_ev(issues, ev, "INVALID_ACCESS_SIZE", "failed", target_label, bound_bytes, f"Non-positive access_bytes={ev.access_bytes}")
        return
    if ev.align_bytes <= 0:
        _emit_ev(issues, ev, "INVALID_ALIGNMENT", "failed", target_label, bound_bytes, f"Non-positive align_bytes={ev.align_bytes}")
        return
    if ev.op == "store" and ev.owner_lane_id is not None and ev.owner_lane_id != ev.lane_id:
        _emit_ev(issues, ev, "WRITE_OWNERSHIP_VIOLATION", "failed", target_label, bound_bytes, f"Lane {ev.lane_id} wrote address owned by lane {ev.owner_lane_id}")

    if ev.space == "storage" and binding_obj is not None:
        btarget, bsz = f"binding:{ev.binding} ({binding_obj.view_name})", binding_obj.byte_size
        if ev.view_name and ev.view_name != binding_obj.view_name:
            _emit_ev(issues, ev, "EVENT_VIEW_NAME_MISMATCH", "failed", f"binding:{ev.binding} ({ev.view_name})", bsz,
                     f"Event view_name {ev.view_name!r} mismatches binding {ev.binding} declared view_name {binding_obj.view_name!r}")
        if ev.byte_offset < 0 or ev.byte_offset + ev.access_bytes > bsz:
            _emit_ev(issues, ev, "STORAGE_OOB", "failed", btarget, bsz, f"Storage access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) out of bounds [0, {bsz})")
        if (ev.byte_offset % ev.align_bytes) != 0:
            _emit_ev(issues, ev, "STORAGE_MISALIGNED", "failed", btarget, bsz, f"Storage byte_offset {ev.byte_offset} not aligned to {ev.align_bytes} bytes")
        spec = _SB_SPECS.get(kclass)
        if spec is not None and ev.byte_offset >= 0 and (binding_obj.binding == 0 or spec[4] in binding_obj.element_type.lower()):
            sb_sz, qs_sz, prefix, tail_name, _tag = spec
            sb_start, sb_end = ev.byte_offset // sb_sz, (ev.byte_offset + ev.access_bytes - 1) // sb_sz
            if sb_start != sb_end:
                _emit_ev(issues, ev, f"{prefix}_SUPERBLOCK_STRADDLE", "failed", btarget, bsz, f"{prefix} access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) straddles {sb_sz}B superblock boundary (sb {sb_start} -> {sb_end})")
            else:
                rel = ev.byte_offset % sb_sz
                blk = ev.logical_coords.get("blk") if (kclass == "mxfp4_sb16" and ev.logical_coords) else None
                if rel < qs_sz:
                    if rel + ev.access_bytes > qs_sz:
                        _emit_ev(issues, ev, f"{prefix}_SUBREGION_STRADDLE", "failed", btarget, bsz, f"{prefix} access at sb_rel={rel} len={ev.access_bytes} straddles qs[0..{qs_sz}) into {tail_name}[{qs_sz}..{sb_sz})")
                    elif kclass == "mxfp4_sb16" and ev.access_bytes <= 16 and (rel // 16) != ((rel + ev.access_bytes - 1) // 16):
                        _emit_ev(issues, ev, "MXFP4_SB16_BLOCK_STRADDLE", "failed", btarget, bsz, f"MXFP4_SB16 qs access at rel={rel} len={ev.access_bytes} crosses 16B intra-superblock boundary")
                    if blk is not None and (blk < 0 or blk >= 16 or rel < 16 * blk or rel + ev.access_bytes > 16 * blk + 16):
                        _emit_ev(issues, ev, "MXFP4_SB16_BLOCK_OOB", "failed", btarget, bsz, f"MXFP4_SB16 qs rel={rel} len={ev.access_bytes} outside blk={blk}")
                elif blk is not None and (blk < 0 or blk >= 16 or not (rel <= 256 + blk < rel + ev.access_bytes)):
                    _emit_ev(issues, ev, "MXFP4_SB16_SCALE_OOB", "failed", btarget, bsz, f"MXFP4_SB16 e rel={rel} len={ev.access_bytes} misses scale blk={blk}")
            if kclass == "q1_0_sb8":
                if ev.access_bytes == 16 and ((ev.byte_offset % 16) != 0 or ev.align_bytes < 16):
                    _emit_ev(issues, ev, "Q1_0_SB8_UVEC4_MISALIGNED", "failed", btarget, bsz, f"Q1_0_SB8 uvec4 load at byte_offset={ev.byte_offset} align={ev.align_bytes} violates 16-byte alignment")
                if ev.logical_coords and "sb" in ev.logical_coords and ev.byte_offset // 144 != ev.logical_coords["sb"]:
                    _emit_ev(issues, ev, "Q1_0_SB8_LOGICAL_SB_MISMATCH", "failed", btarget, bsz, f"Q1_0_SB8 access falls in sb={ev.byte_offset // 144} != logical sb={ev.logical_coords['sb']}")
            elif ev.access_bytes in (2, 4, 8, 16) and (ev.align_bytes < ev.access_bytes or (ev.byte_offset % ev.access_bytes) != 0):
                _emit_ev(issues, ev, "MXFP4_SB16_VEC_MISALIGNED", "failed", btarget, bsz, f"MXFP4_SB16 {ev.access_bytes}B vector load at byte_offset={ev.byte_offset} align={ev.align_bytes} is misaligned")
    elif ev.space == "shared" and region_obj is not None:
        rtarget, rsz = f"shared:{region_obj.name}", region_obj.byte_size
        if ev.byte_offset < 0 or ev.byte_offset + ev.access_bytes > rsz:
            _emit_ev(issues, ev, "SHARED_OOB", "failed", rtarget, rsz, f"Shared access [{ev.byte_offset}, {ev.byte_offset + ev.access_bytes}) out of bounds [0, {rsz}) on {region_obj.name}")
        phys_offset = region_obj.byte_offset + ev.byte_offset
        if (ev.byte_offset % ev.align_bytes) != 0 or (phys_offset % ev.align_bytes) != 0 or (region_obj.elem_align > 0 and (region_obj.byte_offset % region_obj.elem_align) != 0):
            _emit_ev(issues, ev, "SHARED_MISALIGNED", "failed", rtarget, rsz, f"Shared access byte_offset={ev.byte_offset} (phys={phys_offset}) misaligned for align={ev.align_bytes}, elem_align={region_obj.elem_align}")
    if kclass == "mul_mm_tail":
        _check_mul_mm_tail_event(trace, ev, binding_obj, region_obj, target_label, bound_bytes, issues)


def _is_race_pair(
    space: str, op_a: str, tid_a: tuple[tuple[int, int, int], int, int], epoch_a: int,
    op_b: str, tid_b: tuple[tuple[int, int, int], int, int], epoch_b: int,
) -> bool:
    if tid_a == tid_b or (op_a == "load" and op_b == "load"):
        return False
    return not (space == "storage" and tid_a[0] == tid_b[0] and epoch_a != epoch_b)


def _race_code_and_msg(
    space: str, earlier_op: str, later_op: str,
    earlier_tid: tuple[tuple[int, int, int], int, int], later_tid: tuple[tuple[int, int, int], int, int],
    phys_start: int, phys_end: int, phase: int,
) -> tuple[str, str]:
    prefix = "SHARED" if space == "shared" else "STORAGE"
    kind = "WAW" if (earlier_op == "store" and later_op == "store") else ("RAW" if earlier_op == "store" else "WAR")
    e_wg, e_sg, e_lane = earlier_tid
    l_wg, l_sg, l_lane = later_tid
    scope_note = "across distinct workgroups without global synchronization" if (space == "storage" and e_wg != l_wg) else f"in phase {phase} without intervening barrier"
    return (
        f"{prefix}_{kind}_RACE",
        f"{prefix} {kind} hazard {scope_note} over bytes [{phys_start}, {phys_end}): "
        f"thread (wg={e_wg}, sg={e_sg}, lane={e_lane}) {earlier_op} vs thread (wg={l_wg}, sg={l_sg}, lane={l_lane}) {later_op}",
    )


def _check_binding_conflict(trace: KernelTrace, first: BufferBinding, cur: BufferBinding, loc: SourceLocation, issues: list[EventIssue]) -> None:
    btarget = f"binding:{cur.binding} ({cur.view_name})"
    if (first.view_name, first.element_type, first.element_bytes, first.stride_bytes, first.byte_size) != (cur.view_name, cur.element_type, cur.element_bytes, cur.stride_bytes, cur.byte_size):
        _emit(issues, "MIXED_BINDING_VIEW_ALIAS", "failed", btarget, loc, f"Mixed SSBO view aliasing on binding={cur.binding}: {first.view_name!r}/{first.element_type!r}/stride={first.stride_bytes} vs {cur.view_name!r}/{cur.element_type!r}/stride={cur.stride_bytes}", access_bytes=cur.element_bytes, bound_bytes=max(0, cur.byte_size))
    elif trace.launch.kernel_class == "iq_packed_view":
        _emit(issues, "DUPLICATE_BINDING_ENTRY", "failed", btarget, loc, f"Duplicate binding={cur.binding} declaration in iq_packed_view", access_bytes=cur.element_bytes, bound_bytes=max(0, cur.byte_size))


def _check_shared_region_entry(r: SharedMemRegion, region_map: dict[str, SharedMemRegion], loc: SourceLocation, issues: list[EventIssue]) -> None:
    rtarget = f"shared:{r.name}"
    if r.byte_offset < 0 or r.byte_size <= 0 or r.elem_align <= 0:
        _emit(issues, "INVALID_SHARED_REGION", "failed", rtarget, loc, f"Invalid shared region {r.name!r} offset={r.byte_offset} size={r.byte_size}", byte_offset=r.byte_offset, access_bytes=r.byte_size, bound_bytes=max(0, r.byte_size))
    if r.name in region_map:
        _emit(issues, "DUPLICATE_SHARED_REGION", "failed", rtarget, loc, f"Duplicate shared memory region name {r.name!r}", byte_offset=r.byte_offset, access_bytes=r.byte_size, bound_bytes=max(0, r.byte_size))
    else:
        region_map[r.name] = r


def _emit_region_overlap(lo: SharedMemRegion, hi: SharedMemRegion, loc: SourceLocation, issues: list[EventIssue]) -> None:
    _emit(issues, "SHARED_REGION_UNINTENDED_OVERLAP", "failed", f"shared:{hi.name}", loc, f"Shared regions {lo.name!r} and {hi.name!r} overlap physically without a matching alias_group", byte_offset=hi.byte_offset, access_bytes=hi.byte_size, bound_bytes=lo.byte_offset + lo.byte_size)


def _emit_alias_conflict(issues: list[EventIssue], ev: MemoryEvent, alias_group: str, first_region: str, r_obj: SharedMemRegion) -> None:
    _emit_ev(issues, ev, "COOPMAT_ALIAS_SAME_PHASE_CONFLICT", "failed", f"shared:{r_obj.name}", r_obj.byte_size, f"Alias group {alias_group!r} mixed regions {first_region!r} and {r_obj.name!r} in barrier_phase={ev.barrier_phase} without an intervening barrier")


def _step_event(
    trace: KernelTrace, ev: TraceEvent, cur_phase: int, cur_epoch: int,
    binding_map: dict[int, BufferBinding], region_map: dict[str, SharedMemRegion], issues: list[EventIssue],
) -> tuple[int, int, BufferBinding | None, SharedMemRegion | None]:
    if isinstance(ev, UnknownOpEvent):
        _emit(issues, "UNKNOWN_SPIRV_OP", "unsupported", f"unknown:{ev.op_name}", ev.source_loc, f"Unsupported SPIR-V op {ev.op_name!r} in space {ev.space!r}: {ev.detail}".strip(), wg=ev.workgroup_id, sg=ev.subgroup_id, lane=ev.lane_id, phase=cur_phase)
        return cur_phase, cur_epoch, None, None
    if isinstance(ev, BarrierEvent):
        if ev.memory_semantics in WEAK_BARRIER_SEMANTICS:
            _emit(issues, "WEAK_BARRIER_SEMANTICS", "failed", "barrier", ev.source_loc, f"Insufficient barrier memory_semantics {ev.memory_semantics!r}", wg=ev.workgroup_id, phase=ev.barrier_phase_before)
        elif ev.memory_semantics not in STRONG_BARRIER_SEMANTICS:
            _emit(issues, "UNSUPPORTED_BARRIER_SEMANTICS", "unsupported", "barrier", ev.source_loc, f"Unrecognized barrier memory_semantics {ev.memory_semantics!r}", wg=ev.workgroup_id, phase=ev.barrier_phase_before)
        if ev.barrier_phase_before != cur_phase or ev.barrier_phase_after != ev.barrier_phase_before + 1:
            _emit(issues, "INVALID_BARRIER_PHASE_TRANSITION", "failed", "barrier", ev.source_loc, f"Barrier transition {ev.barrier_phase_before}->{ev.barrier_phase_after} expected {cur_phase}->{cur_phase + 1}", wg=ev.workgroup_id, phase=ev.barrier_phase_before)
        return (ev.barrier_phase_after if ev.barrier_phase_after > cur_phase else cur_phase), cur_epoch + (1 if ev.memory_semantics in STORAGE_BARRIER_SEMANTICS else 0), None, None
    if ev.space not in VALID_SPACES:
        _emit_ev(issues, ev, "UNSUPPORTED_MEMORY_SPACE", "unsupported", f"space:{ev.space}", 0, f"Unsupported memory space {ev.space!r}")
        return cur_phase, cur_epoch, None, None
    target = f"binding:{ev.binding}" if ev.space == "storage" else f"shared:{ev.region_name}"
    if ev.op not in VALID_MEM_OPS:
        _emit_ev(issues, ev, "UNSUPPORTED_MEMORY_OP", "unsupported", target, 0, f"Unsupported memory op {ev.op!r}")
        return cur_phase, cur_epoch, None, None
    if ev.predicate and ev.barrier_phase != cur_phase:
        _emit_ev(issues, ev, "BARRIER_PHASE_MISMATCH", "failed", target, 0, f"Event barrier_phase={ev.barrier_phase} != active workgroup phase={cur_phase}")
    if not ev.predicate:
        return cur_phase, cur_epoch, None, None
    if ev.space == "storage":
        b_obj = None if ev.binding is None else binding_map.get(ev.binding)
        if b_obj is None:
            _emit_ev(issues, ev, "MISSING_BUFFER_BINDING", "unsupported", f"binding:{ev.binding}", 0, f"MemoryEvent references missing BufferBinding {ev.binding!r}")
            return cur_phase, cur_epoch, None, None
        _check_memory_event_properties(trace, ev, b_obj, None, issues)
        return cur_phase, cur_epoch, b_obj, None
    r_obj = None if ev.region_name is None else region_map.get(ev.region_name)
    if r_obj is None:
        _emit_ev(issues, ev, "MISSING_SHARED_REGION", "unsupported", f"shared:{ev.region_name}", 0, f"MemoryEvent references missing SharedMemRegion {ev.region_name!r}")
        return cur_phase, cur_epoch, None, None
    _check_memory_event_properties(trace, ev, None, r_obj, issues)
    return cur_phase, cur_epoch, None, r_obj


def _access_span(
    ev: MemoryEvent, b_obj: BufferBinding | None, r_obj: SharedMemRegion | None,
) -> tuple[tuple[tuple[int, int, int] | None, int, str, str], int, int, int, str]:
    if b_obj is not None:
        return (None, -1, "storage", f"binding:{b_obj.binding}"), ev.byte_offset, ev.byte_offset + ev.access_bytes, b_obj.byte_size, f"binding:{b_obj.binding} ({b_obj.view_name})"
    assert r_obj is not None
    phys_start = r_obj.byte_offset + ev.byte_offset
    tkey = r_obj.alias_group if r_obj.alias_group is not None else r_obj.name
    return (ev.workgroup_id, ev.barrier_phase, "shared", tkey), phys_start, phys_start + ev.access_bytes, r_obj.byte_size, f"shared:{r_obj.name}"


# --- Path 1: Optimized Grouped Checker (Sweep-Line + Grouped Passes) ---


def verify_trace_fast(trace: KernelTrace) -> VerificationResult:
    """Optimized grouped pass + interval sweep-line checker."""
    issues: list[EventIssue] = []
    loc = _default_loc(trace)
    _check_launch_and_class(trace, issues)

    binding_map: dict[int, BufferBinding] = {}
    for b in trace.bindings:
        if b.binding in binding_map:
            _check_binding_conflict(trace, binding_map[b.binding], b, loc, issues)
        else:
            binding_map[b.binding] = b
        _check_binding_class_invariants(trace, b, issues)

    region_map: dict[str, SharedMemRegion] = {}
    for r in trace.shared_regions:
        _check_shared_region_entry(r, region_map, loc, issues)

    active_regs: list[SharedMemRegion] = []
    for cur_r in sorted(trace.shared_regions, key=lambda r: (r.byte_offset, r.byte_offset + r.byte_size, r.name)):
        active_regs = [p for p in active_regs if (p.byte_offset + p.byte_size) > cur_r.byte_offset]
        for prev_r in active_regs:
            if not (cur_r.alias_group is not None and prev_r.alias_group == cur_r.alias_group) and cur_r.name != prev_r.name:
                _emit_region_overlap(prev_r, cur_r, loc, issues)
        active_regs.append(cur_r)
    _check_coopmat_alias_static(trace, region_map, issues)

    wg_events: dict[tuple[int, int, int], list[tuple[int, TraceEvent]]] = {}
    for seq_idx, ev in enumerate(trace.events):
        wg_events.setdefault(ev.workgroup_id, []).append((seq_idx, ev))

    grouped_accesses: dict[tuple[tuple[int, int, int] | None, int, str, str], list[tuple[Any, ...]]] = {}
    alias_groups: dict[tuple[tuple[int, int, int], int, str], list[tuple[int, MemoryEvent, SharedMemRegion]]] = {}

    for _wg_id, items in wg_events.items():
        cur_phase = cur_epoch = 0
        for seq_idx, ev in items:
            cur_phase, cur_epoch, b_obj, r_obj = _step_event(trace, ev, cur_phase, cur_epoch, binding_map, region_map, issues)
            if (b_obj is None and r_obj is None) or not isinstance(ev, MemoryEvent):
                continue
            if r_obj is not None and r_obj.alias_group is not None:
                alias_groups.setdefault((ev.workgroup_id, ev.barrier_phase, r_obj.alias_group), []).append((seq_idx, ev, r_obj))
            if ev.access_bytes > 0:
                gkey, phys_start, phys_end, bound_bytes, tlabel = _access_span(ev, b_obj, r_obj)
                grouped_accesses.setdefault(gkey, []).append((
                    seq_idx, phys_start, phys_end, ev.op, (ev.workgroup_id, ev.subgroup_id, ev.lane_id),
                    cur_epoch if ev.space == "storage" else 0, ev, bound_bytes, tlabel,
                ))

    for (_wg_id, _phase, alias_group), entries in alias_groups.items():
        entries_sorted = sorted(entries, key=lambda x: x[0])
        first_region = entries_sorted[0][2].name
        for _, ev, r_obj in entries_sorted[1:]:
            if r_obj.name != first_region:
                _emit_alias_conflict(issues, ev, alias_group, first_region, r_obj)

    for (_wg_key, _phase_key, space, _target), recs in grouped_accesses.items():
        by_seq, active, earliest_conflict = {r[0]: r for r in recs}, [], {}
        for cur in sorted(recs, key=lambda r: (r[1], r[2], r[0])):
            active = [p for p in active if p[2] > cur[1]]
            for prev in active:
                if not _is_race_pair(space, prev[3], prev[4], prev[5], cur[3], cur[4], cur[5]):
                    continue
                earlier, later = (prev, cur) if prev[0] < cur[0] else (cur, prev)
                code, msg = _race_code_and_msg(
                    space, earlier[3], later[3], earlier[4], later[4],
                    max(earlier[1], later[1]), min(earlier[2], later[2]), later[6].barrier_phase,
                )
                ck = (later[0], code)
                if ck not in earliest_conflict or earlier[0] < earliest_conflict[ck][0]:
                    earliest_conflict[ck] = (earlier[0], msg)
            active.append(cur)
        for (later_seq, code), (_earlier_seq, msg) in sorted(earliest_conflict.items()):
            rec = by_seq[later_seq]
            _emit_ev(issues, rec[6], code, "failed", rec[8], rec[7], msg)

    return VerificationResult(_derive_verdict(issues), tuple(sorted(issues, key=lambda i: (i.canonical_key(), i.message))), "verify_trace_fast")


# --- Path 2: Naive Scalar Reference Checker (Execution-Order Simulation) ---


def verify_trace_reference(trace: KernelTrace) -> VerificationResult:
    """Naive scalar reference checker simulating events strictly in execution order."""
    issues: list[EventIssue] = []
    loc = _default_loc(trace)
    _check_launch_and_class(trace, issues)

    seen_bindings: list[BufferBinding] = []
    binding_lookup: dict[int, BufferBinding] = {}
    for b in trace.bindings:
        for prev in seen_bindings:
            if prev.binding == b.binding:
                _check_binding_conflict(trace, prev, b, loc, issues)
                break
        binding_lookup.setdefault(b.binding, b)
        seen_bindings.append(b)
        _check_binding_class_invariants(trace, b, issues)

    seen_regions: list[SharedMemRegion] = []
    region_lookup: dict[str, SharedMemRegion] = {}
    for r in trace.shared_regions:
        _check_shared_region_entry(r, region_lookup, loc, issues)
        r_key = (r.byte_offset, r.byte_offset + r.byte_size, r.name)
        for prev_r in seen_regions:
            ov = prev_r.byte_offset < (r.byte_offset + r.byte_size) and r.byte_offset < (prev_r.byte_offset + prev_r.byte_size)
            if ov and not (r.alias_group is not None and prev_r.alias_group == r.alias_group) and r.name != prev_r.name:
                hi, lo = (r, prev_r) if r_key >= (prev_r.byte_offset, prev_r.byte_offset + prev_r.byte_size, prev_r.name) else (prev_r, r)
                _emit_region_overlap(lo, hi, loc, issues)
        seen_regions.append(r)
    _check_coopmat_alias_static(trace, region_lookup, issues)

    wg_phase: dict[tuple[int, int, int], int] = {}
    wg_epoch: dict[tuple[int, int, int], int] = {}
    history: dict[tuple[tuple[int, int, int] | None, int, str, str], list[tuple[int, int, str, tuple[tuple[int, int, int], int, int], int]]] = {}
    alias_first_region: dict[tuple[tuple[int, int, int], int, str], str] = {}

    for ev in trace.events:
        wg_id = ev.workgroup_id
        next_p, next_e, b_obj, r_obj = _step_event(trace, ev, wg_phase.get(wg_id, 0), wg_epoch.get(wg_id, 0), binding_lookup, region_lookup, issues)
        wg_phase[wg_id], wg_epoch[wg_id] = next_p, next_e
        if (b_obj is None and r_obj is None) or not isinstance(ev, MemoryEvent):
            continue
        if r_obj is not None and r_obj.alias_group is not None:
            first_reg = alias_first_region.setdefault((wg_id, ev.barrier_phase, r_obj.alias_group), r_obj.name)
            if first_reg != r_obj.name:
                _emit_alias_conflict(issues, ev, r_obj.alias_group, first_reg, r_obj)
        if ev.access_bytes <= 0:
            continue

        hkey, phys_start, phys_end, bound_bytes, tlabel = _access_span(ev, b_obj, r_obj)
        tid, prior_list, recorded_codes = (ev.workgroup_id, ev.subgroup_id, ev.lane_id), history.setdefault(hkey, []), set()
        for p_start, p_end, p_op, p_tid, p_epoch in prior_list:
            if p_start < phys_end and phys_start < p_end and _is_race_pair(ev.space, p_op, p_tid, p_epoch, ev.op, tid, next_e):
                code, msg = _race_code_and_msg(ev.space, p_op, ev.op, p_tid, tid, max(p_start, phys_start), min(p_end, phys_end), ev.barrier_phase)
                if code not in recorded_codes:
                    recorded_codes.add(code)
                    _emit_ev(issues, ev, code, "failed", tlabel, bound_bytes, msg)
        prior_list.append((phys_start, phys_end, ev.op, tid, next_e if ev.space == "storage" else 0))

    return VerificationResult(_derive_verdict(issues), tuple(sorted(issues, key=lambda i: (i.canonical_key(), i.message))), "verify_trace_reference")


# --- Dual-Path Entrypoint, Certificate Export, CLI ---


def verify_trace(trace: KernelTrace) -> VerificationResult:
    """Run BOTH `verify_trace_fast` and `verify_trace_reference` and assert 100% agreement."""
    fast_res, ref_res = verify_trace_fast(trace), verify_trace_reference(trace)
    fast_keys, ref_keys = [i.canonical_key() for i in fast_res.issues], [i.canonical_key() for i in ref_res.issues]
    if fast_res.verdict != ref_res.verdict or fast_keys != ref_keys:
        raise VerifierDiscrepancyError(
            f"Dual-path discrepancy: fast={fast_res.verdict} ({len(fast_keys)} issues) vs ref={ref_res.verdict} ({len(ref_keys)} issues); "
            f"fast_only={set(fast_keys) - set(ref_keys)}, ref_only={set(ref_keys) - set(fast_keys)}"
        )
    return VerificationResult(fast_res.verdict, fast_res.issues, "dual(verify_trace_fast,verify_trace_reference)", True, True)


def build_certificate(trace: KernelTrace, result: VerificationResult | None = None) -> dict[str, Any]:
    """Build deterministic `sandrune.event_trace_cert.v1` JSON certificate."""
    res = verify_trace(trace) if result is None else result
    if res.verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict: {res.verdict!r}")
    body: dict[str, Any] = {
        "schema": CERT_SCHEMA_V1, "verdict": res.verdict, "holds_par_eq": bool(res.holds_par_eq),
        "issues_with_eq": bool(res.issues_with_eq), "checker": res.checker, "spv_sha256": trace.spv_sha256,
        "config": {"launch": trace.launch.to_dict(), "bindings": [b.to_dict() for b in trace.bindings], "shared_regions": [r.to_dict() for r in trace.shared_regions], "params": dict(trace.params)},
        "trace_summary": {
            "total_events": len(trace.events),
            "memory_events": sum(1 for e in trace.events if isinstance(e, MemoryEvent)),
            "barrier_events": sum(1 for e in trace.events if isinstance(e, BarrierEvent)),
            "unknown_events": sum(1 for e in trace.events if isinstance(e, UnknownOpEvent)),
        },
        "trace_sha256": _sha256_canonical(trace.to_dict()), "issues_count": len(res.issues), "issues": [i.to_dict() for i in res.issues],
    }
    body["cert_sha256"] = _sha256_canonical(body)
    return body


def verify_certificate(cert: dict[str, Any]) -> bool:
    """Verify integrity & deterministic SHA-256 of a `sandrune.event_trace_cert.v1` certificate."""
    expected_sha = cert.get("cert_sha256")
    if cert.get("schema") != CERT_SCHEMA_V1 or cert.get("verdict") not in VALID_VERDICTS or not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    if _sha256_canonical({k: v for k, v in cert.items() if k != "cert_sha256"}) != expected_sha:
        return False
    issues = cert.get("issues", [])
    if len(issues) != cert.get("issues_count"):
        return False
    has_fail, has_unsup = any(i.get("verdict_impact") == "failed" for i in issues), any(i.get("verdict_impact") == "unsupported" for i in issues)
    return cert.get("verdict") == ("failed" if has_fail else ("unsupported" if has_unsup else "proved"))


def _run_builtin_self_test() -> dict[str, Any]:
    loc, launch = SourceLocation(file="self_test.comp", line=10, col=1, spv_id=42), KernelLaunchConfig("q1_0_selftest", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32)
    bindings = [BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 288)]
    r1 = verify_trace(KernelTrace(launch, bindings, [], [MemoryEvent("load", "storage", (0, 0, 0), 0, 0, 0, "data_a_sb8", None, 144, 16, 16, 0, True, loc, {"sb": 1})]))
    r2 = verify_trace(KernelTrace(launch, bindings, [], [MemoryEvent("load", "storage", (0, 0, 0), 0, 3, 0, "data_a_sb8", None, 120, 16, 16, 0, True, loc)]))
    r3 = verify_trace(KernelTrace(launch, bindings, [], [UnknownOpEvent("OpAtomicXor", "storage", (0, 0, 0), 0, 0, loc, "atomic unsupported")]))
    return {"ok": r1.verdict == "proved" and r2.verdict == "failed" and r3.verdict == "unsupported", "valid_verdict": r1.verdict, "corrupt_verdict": r2.verdict, "unsupported_verdict": r3.verdict}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python3 -m tools.sandrune.verify_spirv.event_verifier", description="Sandrune SPIR-V Bounds/Ownership/Barrier Event Trace Verifier")
    ap.add_argument("trace_json", nargs="?", help="Path to KernelTrace JSON file")
    ap.add_argument("--json", action="store_true", help="Emit sandrune.event_trace_cert.v1 JSON on stdout")
    ap.add_argument("--self-test", action="store_true", help="Run built-in smoke self-test")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        res = _run_builtin_self_test()
        print(json.dumps(res, indent=2) if args.json else f"event_verifier self-test: {'PASS' if res['ok'] else 'FAIL'} ({res})")
        return 0 if res["ok"] else 1
    if not args.trace_json:
        ap.print_help(sys.stderr)
        return 2
    try:
        trace = KernelTrace.from_dict(json.loads(Path(args.trace_json).read_text(encoding="utf-8")))
        cert = build_certificate(trace, verify_trace(trace))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError, VerifierDiscrepancyError) as exc:
        print(json.dumps({"schema": CERT_SCHEMA_V1, "verdict": "unsupported", "error": str(exc)}, indent=2)) if args.json else sys.stderr.write(f"Error: {exc}\n")
        return 2

    if args.json:
        print(json.dumps(cert, indent=2))
    else:
        print(f"[{cert['verdict'].upper()}] {trace.launch.kernel_name} ({trace.launch.kernel_class}) | events={cert['trace_summary']['total_events']} issues={cert['issues_count']} | cert={cert['cert_sha256'][:16]}")
        for iss in cert["issues"]:
            sl = iss["source_location"]
            print(f"  - [{iss['verdict_impact']}] {iss['code']} wg={iss['workgroup_id']} sg={iss['subgroup_id']} lane={iss['lane_id']} off={iss['byte_offset']} phase={iss['barrier_phase']} @ {sl['file']}:{sl['line']} :: {iss['message']}")
    return 0 if cert["verdict"] == "proved" else (1 if cert["verdict"] == "failed" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
