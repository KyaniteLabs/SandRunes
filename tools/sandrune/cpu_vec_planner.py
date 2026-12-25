"""KE-11 CPU backend vectorization and NUMA threadpool planner."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.cpu_vec_planner_ke11.v1"
SUPPORTED_ARCHS: Tuple[str, ...] = ("arm64", "x86_64")
SUPPORTED_OPS: Tuple[str, ...] = ("mul_mat_vec", "mul_mat", "mul_mat_id")
SUPPORTED_WORKLOADS: Tuple[str, ...] = ("decode", "moe_offload", "prefill", "encoder", "mixed")
ARM64_FEATURES: Tuple[str, ...] = ("neon", "dotprod", "i8mm", "sve", "sve2", "sme")
X86_64_FEATURES: Tuple[str, ...] = ("avx2", "avx_vnni", "avx512", "avx512_vnni", "amx")
ARCH_FEATURES: dict[str, frozenset[str]] = {"arm64": frozenset(ARM64_FEATURES), "x86_64": frozenset(X86_64_FEATURES)}

ARCH_PRIORITY: dict[str, dict[str, Tuple[str, ...]]] = {
    "arm64": {
        "mul_mat_vec": ("sme", "sve2", "i8mm", "sve", "dotprod", "neon", "scalar"),
        "mul_mat": ("sme", "i8mm", "sve2", "sve", "dotprod", "neon", "scalar"),
        "mul_mat_id": ("sme", "i8mm", "sve2", "sve", "dotprod", "neon", "scalar"),
    },
    "x86_64": {
        "mul_mat_vec": ("avx512_vnni", "avx512", "avx_vnni", "avx2", "scalar"),
        "mul_mat": ("amx", "avx512_vnni", "avx512", "avx_vnni", "avx2", "scalar"),
        "mul_mat_id": ("amx", "avx512_vnni", "avx512", "avx_vnni", "avx2", "scalar"),
    },
}

ISA_THROUGHPUT: dict[str, dict[str, dict[str, float]]] = _pb.load_planner_catalog("cpu_vec_planner.isa_throughput")
ISA_MICROKERNEL_TILE: dict[str, Tuple[int, int]] = {
    k: tuple(v) for k, v in _pb.load_planner_catalog("cpu_vec_planner.isa_microkernel_tile").items()
}
QUANT_GEOMETRY: dict[str, Tuple[int, int, str]] = {
    k: tuple(v) for k, v in _pb.load_planner_catalog("cpu_vec_planner.quant_geometry").items()
}
SUPPORTED_QUANTS: Tuple[str, ...] = tuple(QUANT_GEOMETRY)
ACT_BYTES_PER_ELEM: dict[str, float] = {"q8_0": 34.0 / 32.0, "q8_K": 292.0 / 256.0}
VERIFIED_VEC_DOT_ISAS: dict[str, dict[str, frozenset[str]]] = {
    a: {q: frozenset(s) for q, s in m.items()}
    for a, m in _pb.load_planner_catalog("cpu_vec_planner.verified_vec_dot_isas").items()
}
VERIFIED_PACKED_GEMM_ISAS: dict[str, dict[str, frozenset[str]]] = {
    a: {q: frozenset(s) for q, s in m.items()}
    for a, m in _pb.load_planner_catalog("cpu_vec_planner.verified_packed_gemm_isas").items()
}

_MACOS_SYSCTL_MAP: dict[str, Tuple[str, str]] = {
    k: tuple(v) for k, v in _pb.load_planner_catalog("cpu_vec_planner.macos_sysctl_map").items()
}
_LINUX_ARM_FLAG_MAP: dict[str, str] = dict(_pb.load_planner_catalog("cpu_vec_planner.linux_arm_flag_map"))
_LINUX_X86_FLAG_MAP: dict[str, str] = dict(_pb.load_planner_catalog("cpu_vec_planner.linux_x86_flag_map"))
_GGML_CPU_FLAG_MAP: dict[str, str] = dict(_pb.load_planner_catalog("cpu_vec_planner.ggml_cpu_flag_map"))

_DEFAULT_TOPOLOGY = {
    "p_cores": 8, "e_cores": 0, "smt_threads": 1, "numa_nodes": 1,
    "l2_kib_per_core": 1024.0, "l3_mib": 16.0, "dram_bw_gbps": 100.0,
}
_TOPOLOGY_ALLOWED_KEYS = frozenset({
    "label", "arch", "features", "p_cores", "e_cores", "smt_threads",
    "numa_nodes", "l2_kib_per_core", "l3_mib", "dram_bw_gbps",
})
_SPEC_ALLOWED_KEYS = frozenset({"schema", "cpu_caps", "topology", "quant", "quants", "op", "workload", "batch_tokens"})
_MAX_INT_BOUND = 1_000_000_000
_MAX_SPEC_BYTES = 1024 * 1024
_E_CORE_REL_SPEED = 0.42
_SMT_CONTENTION_FACTOR = 0.72
_BARRIER_ALPHA_DECODE = 0.015
_BARRIER_ALPHA_BATCH = 0.004
_NUMA_REMOTE_PENALTY = 0.35
_CACHE_UTIL_FRACTION = 0.75
_PROBE_TIMEOUT_DEFAULT_S = 30.0
_MAX_PROBE_OUTPUT_BYTES = 4 * 1024 * 1024
_GGML_KV_RE = re.compile(r"\b([A-Z][A-Z0-9_]+)\s*=\s*([0-9]+)\b")
_SYSCTL_LINE_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*[:=]\s*(.*?)\s*$")
_EXTENDED_COMPARE_FEATURES: dict[str, Tuple[str, ...]] = {
    "arm64": ("neon", "fp16", "bf16", "dotprod", "i8mm", "sve", "sve2", "sme", "sme2"),
    "x86_64": ("avx2", "avx_vnni", "avx512", "avx512f", "avx512_vnni", "avx512_bf16", "amx"),
}
_EXTRA_GGML_KEYS = frozenset({"SSE3", "SSSE3", "AVX", "FMA", "F16C", "BMI2", "ACCELERATE", "OPENMP", "KLEIDIAI"})


class CpuVecPlannerError(ValueError):
    """Fail-closed validation or planning error for KE-11."""


def _strict_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    return _pb.require_str(value, name, allow_empty=allow_empty, error_cls=CpuVecPlannerError)


def _strict_mapping(value: Any, name: str, allowed_keys: Optional[frozenset[str]] = None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CpuVecPlannerError(f"{name} must be a mapping, got {type(value).__name__}")
    for key in value.keys():
        k_str = _strict_str(key, f"{name} key")
        if allowed_keys is not None and k_str not in allowed_keys:
            raise CpuVecPlannerError(f"unknown field {k_str!r} in {name}")
    return value


def _strict_int(value: Any, name: str, *, min_value: int, max_value: int = _MAX_INT_BOUND) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=CpuVecPlannerError)


def _strict_positive_float(value: Any, name: str, *, max_value: float = 1e12) -> float:
    try:
        return _pb.require_finite_float(value, name, positive=True, max_value=max_value, error_cls=CpuVecPlannerError)
    except OverflowError as exc:
        raise CpuVecPlannerError(f"{name} overflows float range") from exc


def _validate_choice(raw: Any, name: str, allowed: Sequence[str] | Mapping[str, Any] | frozenset[str]) -> str:
    val = _strict_str(raw, name)
    if val not in allowed:
        opts = ", ".join(allowed.keys() if isinstance(allowed, Mapping) else allowed)
        raise CpuVecPlannerError(f"unknown {name} {val!r}; expected one of {opts}")
    return val


def _validate_features(arch: str, raw: Any) -> frozenset[str]:
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raise CpuVecPlannerError(f"features must be a sequence or set of str, got {type(raw).__name__}")
    allowed = ARCH_FEATURES[arch]
    normalized: set[str] = set()
    for idx, item in enumerate(raw):
        feat = _strict_str(item, f"features[{idx}]")
        if feat not in allowed:
            raise CpuVecPlannerError(
                f"unknown or unsupported feature {feat!r} for arch {arch!r}; "
                f"expected subset of {', '.join(sorted(allowed))}"
            )
        normalized.add(feat)
    return frozenset(normalized)


def _validate_topology_fields(mapping: Mapping[str, Any], *, require_all: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "label" in mapping:
        out["label"] = _strict_str(mapping["label"], "label")
    if "arch" in mapping:
        out["arch"] = _validate_choice(mapping["arch"], "arch", SUPPORTED_ARCHS)
    if "features" in mapping:
        if "arch" not in out:
            raise CpuVecPlannerError("arch is required when features is specified")
        out["features"] = sorted(_validate_features(out["arch"], mapping["features"]))
    for field, min_val in (("p_cores", 1), ("e_cores", 0), ("smt_threads", 1), ("numa_nodes", 1)):
        if field in mapping:
            out[field] = _strict_int(mapping[field], field, min_value=min_val)
        elif require_all:
            raise CpuVecPlannerError(f"missing required topology field {field!r}")
        else:
            out[field] = _DEFAULT_TOPOLOGY[field]
    for field in ("l2_kib_per_core", "l3_mib", "dram_bw_gbps"):
        if field in mapping:
            out[field] = _strict_positive_float(mapping[field], field, max_value=1e9)
        elif require_all:
            raise CpuVecPlannerError(f"missing required topology field {field!r}")
        else:
            out[field] = _DEFAULT_TOPOLOGY[field]
    if out["numa_nodes"] > out["p_cores"]:
        raise CpuVecPlannerError(f"numa_nodes ({out['numa_nodes']}) cannot exceed p_cores ({out['p_cores']})")
    return out


def _floor_multiple(value: int, mult: int) -> int:
    return max(1, value) if mult <= 1 else max(mult, (value // mult) * mult)


def _estimate_gemm_tile(*, selected_isa: str, quant: str, l2_kib_per_core: float, l3_mib: float, p_cores: int) -> dict[str, Any]:
    qk, block_bytes, act_type = QUANT_GEOMETRY[quant]
    weight_bpe, act_bpe = block_bytes / float(qk), ACT_BYTES_PER_ELEM[act_type]
    mr, nr = ISA_MICROKERNEL_TILE[selected_isa]
    l2_budget = l2_kib_per_core * 1024.0 * _CACHE_UTIL_FRACTION
    l3_share_bytes = (l3_mib * 1024.0 * 1024.0 * _CACHE_UTIL_FRACTION) / float(p_cores)
    nc_cap = max(nr, min(512, _floor_multiple(int(math.sqrt(max(1.0, l2_budget / max(weight_bpe, 1e-6)))), nr)))
    kc = max(1, min(32, int(l2_budget // max(1.0, qk * (nc_cap * weight_bpe + mr * act_bpe))))) * qk
    denom_b, a_micro_bytes = kc * weight_bpe, mr * kc * act_bpe
    rem_for_b = l2_budget - a_micro_bytes
    nc = max(nr, min(512, _floor_multiple(int(rem_for_b // denom_b), nr))) if (rem_for_b > 0.0 and denom_b > 0.0) else nr
    mc = max(mr, min(4096, _floor_multiple(int(l3_share_bytes // max(1.0, kc * act_bpe)), mr)))
    l2_bytes, l3_bytes = kc * nc * weight_bpe + a_micro_bytes, mc * kc * act_bpe
    return {
        "mc": mc, "nc": nc, "kc": kc, "mr": mr, "nr": nr, "qk_align": qk,
        "weight_bytes_per_elem": round(weight_bpe, 6), "activation_bytes_per_elem": round(act_bpe, 6),
        "l2_footprint_kib": round(l2_bytes / 1024.0, 3), "l3_footprint_mib": round(l3_bytes / (1024.0 * 1024.0), 4),
        "fits_l2": l2_bytes <= l2_kib_per_core * 1024.0,
        "fits_l3": l3_bytes <= (l3_mib * 1024.0 * 1024.0) / float(p_cores),
    }


def _kernel_symbol(arch: str, quant: str, op: str, selected_isa: str, kernel_kind: str) -> str:
    act_type = QUANT_GEOMETRY[quant][2]
    if op == "mul_mat_vec":
        return f"ggml_vec_dot_{quant}_{act_type}_{selected_isa}"
    if kernel_kind == "packed_gemm":
        return f"ggml_gemm_{quant}_{arch}_{selected_isa}"
    return f"ggml_{op}_vecdot_{quant}_{act_type}_{selected_isa}"


def select_cpu_quant_kernel(cpu_caps: Mapping[str, Any], quant: str, *, op: str = "mul_mat_vec") -> dict[str, Any]:
    """Select the highest-throughput verified SIMD kernel and detect gaps."""
    caps = _strict_mapping(cpu_caps, "cpu_caps", _TOPOLOGY_ALLOWED_KEYS)
    for req in ("arch", "features"):
        if req not in caps:
            raise CpuVecPlannerError(f"cpu_caps missing required field {req!r}")
    arch = _validate_choice(caps["arch"], "arch", SUPPORTED_ARCHS)
    features = _validate_features(arch, caps["features"])
    topo = _validate_topology_fields(caps, require_all=False)
    valid_quant = _validate_choice(quant, "quant", SUPPORTED_QUANTS)
    valid_op = _validate_choice(op, "op", SUPPORTED_OPS)

    priority = ARCH_PRIORITY[arch][valid_op]
    throughput = ISA_THROUGHPUT[arch][valid_op]
    rank = {isa: idx for idx, isa in enumerate(priority)}
    vec_verified = VERIFIED_VEC_DOT_ISAS[arch][valid_quant]
    gemm_verified = VERIFIED_PACKED_GEMM_ISAS[arch][valid_quant]
    eligible = vec_verified if valid_op == "mul_mat_vec" else (vec_verified | gemm_verified)

    advertised_ordered = [isa for isa in priority if isa in features]
    target_isa = advertised_ordered[0] if advertised_ordered else "scalar"
    selected_isa = next((isa for isa in priority if isa != "scalar" and isa in features and isa in eligible), "scalar")

    if selected_isa == "scalar":
        kernel_kind, packed_gemm_supported = "scalar", False
    elif valid_op == "mul_mat_vec":
        kernel_kind, packed_gemm_supported = "vec_dot", False
    elif selected_isa in gemm_verified:
        kernel_kind, packed_gemm_supported = "packed_gemm", True
    else:
        kernel_kind, packed_gemm_supported = "vec_dot_loop", False

    missing_isas = [isa for isa in advertised_ordered if rank[isa] < rank[selected_isa] and isa not in eligible]
    is_scalar_fallback = selected_isa == "scalar"
    gap_reason = (
        f"no verified {', '.join(missing_isas)} kernel for {arch} {valid_quant} {valid_op}; falling back to {selected_isa}"
        if missing_isas
        else (f"no SIMD features enabled for {arch} {valid_quant} {valid_op}; falling back to scalar" if is_scalar_fallback else None)
    )
    return {
        "schema": SCHEMA, "arch": arch, "quant": valid_quant, "op": valid_op,
        "selected_isa": selected_isa, "target_isa": target_isa,
        "kernel_name": _kernel_symbol(arch, valid_quant, valid_op, selected_isa, kernel_kind),
        "kernel_kind": kernel_kind, "packed_gemm_supported": packed_gemm_supported,
        "relative_throughput": round(throughput[selected_isa], 3),
        "has_coverage_gap": bool(missing_isas) or is_scalar_fallback,
        "is_scalar_fallback": is_scalar_fallback, "missing_isas": missing_isas,
        "potential_speedup": round(max(1.0, throughput[target_isa] / throughput[selected_isa]), 3),
        "gap_reason": gap_reason,
        "tile": _estimate_gemm_tile(
            selected_isa=selected_isa, quant=valid_quant,
            l2_kib_per_core=topo["l2_kib_per_core"], l3_mib=topo["l3_mib"], p_cores=topo["p_cores"],
        ),
    }


def _select_numa_policy(*, numa_nodes: int, workload: str, batch_tokens: int, dram_bw_gbps: float) -> Tuple[str, Optional[list[str]]]:
    if numa_nodes <= 1:
        return "disabled", None
    if workload == "decode" and batch_tokens < 8 and dram_bw_gbps >= 200.0:
        return "isolate", ["numactl", "--cpunodebind=0", "--membind=0"]
    if workload in ("prefill", "encoder") and batch_tokens >= 64:
        return "numactl", ["numactl", "--interleave=all"]
    return "distribute", None


def _estimate_speedup_vs_nproc(
    *, p_cores: int, e_cores: int, smt_threads: int, numa_nodes: int,
    workload: str, threads_decode: int, threads_batch: int, numa_policy: str,
) -> float:
    naive_nproc = p_cores * smt_threads + e_cores
    if workload in ("decode", "moe_offload", "mixed"):
        naive_cost = 1.0 + _BARRIER_ALPHA_DECODE * (naive_nproc - 1)
        planned_cost = 1.0 + _BARRIER_ALPHA_DECODE * (threads_decode - 1)
        if e_cores > 0:
            naive_cost /= _E_CORE_REL_SPEED
        if smt_threads > 1:
            naive_cost /= _SMT_CONTENTION_FACTOR
        if numa_nodes > 1 and numa_policy != "disabled":
            naive_cost *= 1.0 + _NUMA_REMOTE_PENALTY * ((numa_nodes - 1.0) / float(numa_nodes))
    else:
        naive_eff = p_cores * (1.0 + (smt_threads - 1) * 0.12) + e_cores * _E_CORE_REL_SPEED
        if smt_threads > 1:
            naive_eff *= _SMT_CONTENTION_FACTOR / (1.0 + (smt_threads - 1) * 0.12) * 1.15
        planned_eff = p_cores + (max(0, threads_batch - p_cores) * _E_CORE_REL_SPEED)
        naive_cost = (1.0 + _BARRIER_ALPHA_BATCH * (naive_nproc - 1)) / max(1e-6, naive_eff)
        planned_cost = (1.0 + _BARRIER_ALPHA_BATCH * (threads_batch - 1)) / max(1e-6, planned_eff)
        if numa_nodes > 1 and numa_policy != "disabled":
            naive_cost *= 1.0 + (_NUMA_REMOTE_PENALTY * 0.6) * ((numa_nodes - 1.0) / float(numa_nodes))
    return round(max(1.0, naive_cost / max(1e-9, planned_cost)), 3)


def plan_cpu_threadpool(topology: Mapping[str, Any], *, workload: str = "moe_offload", batch_tokens: int = 1) -> dict[str, Any]:
    """Compute P-core-pinned thread counts and NUMA policy."""
    topo = _validate_topology_fields(_strict_mapping(topology, "topology", _TOPOLOGY_ALLOWED_KEYS), require_all=True)
    valid_workload = _validate_choice(workload, "workload", SUPPORTED_WORKLOADS)
    valid_batch = _strict_int(batch_tokens, "batch_tokens", min_value=1)
    p_cores, e_cores, smt_threads, numa_nodes, dram_bw = (
        topo["p_cores"], topo["e_cores"], topo["smt_threads"], topo["numa_nodes"], topo["dram_bw_gbps"],
    )
    use_ecores_batch = e_cores > 0 and (
        valid_workload in ("prefill", "encoder") or (valid_workload in ("mixed", "moe_offload") and valid_batch >= 64)
    )
    threads_batch = p_cores + (e_cores if use_ecores_batch else 0)
    numa_policy, numactl_prefix = _select_numa_policy(
        numa_nodes=numa_nodes, workload=valid_workload, batch_tokens=valid_batch, dram_bw_gbps=dram_bw,
    )
    threads_decode_active = max(1, p_cores // numa_nodes) if numa_policy == "isolate" else p_cores
    threads_per_node = threads_decode_active if numa_policy == "isolate" else max(1, p_cores // numa_nodes)
    cli_flags = ["-t", str(threads_decode_active), "-tb", str(threads_batch)]
    if numa_policy != "disabled":
        cli_flags.extend(["--numa", numa_policy])
    speedup = _estimate_speedup_vs_nproc(
        p_cores=p_cores, e_cores=e_cores, smt_threads=smt_threads, numa_nodes=numa_nodes,
        workload=valid_workload, threads_decode=threads_decode_active, threads_batch=threads_batch, numa_policy=numa_policy,
    )
    numa_note = f"multi-NUMA ({numa_nodes} nodes) -> --numa {numa_policy}" if numa_policy != "disabled" else "single-NUMA host -> NUMA disabled"
    return {
        "schema": SCHEMA, "workload": valid_workload, "batch_tokens": valid_batch,
        "naive_nproc": p_cores * smt_threads + e_cores,
        "threads_decode": threads_decode_active, "threads_batch": threads_batch,
        "p_core_pinned": True, "uses_smt_decode": False, "uses_smt_batch": False,
        "uses_ecores_decode": False, "uses_ecores_batch": use_ecores_batch,
        "numa_nodes": numa_nodes, "numa_policy": numa_policy,
        "threads_per_numa_node": threads_per_node, "numactl_prefix": numactl_prefix,
        "cli_flags": cli_flags, "predicted_speedup_vs_nproc": speedup, "dram_bw_gbps": dram_bw,
        "rationale": f"pin -t={threads_decode_active} strictly to physical P-cores (no SMT, no E-core stragglers); set -tb={threads_batch} ({'P+E cores' if use_ecores_batch else 'P-cores only'}); {numa_note}",
    }


def plan_cpu_backend(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build a complete KE-11 plan from a validated JSON spec dictionary."""
    raw = _strict_mapping(spec, "spec", _SPEC_ALLOWED_KEYS)
    if "schema" in raw and _strict_str(raw["schema"], "schema") != SCHEMA:
        raise CpuVecPlannerError(f"unsupported schema {raw['schema']!r}; expected {SCHEMA!r}")
    if "topology" not in raw:
        raise CpuVecPlannerError("spec missing required field 'topology'")
    topology = _strict_mapping(raw["topology"], "topology", _TOPOLOGY_ALLOWED_KEYS)
    if "cpu_caps" in raw:
        cpu_caps = _strict_mapping(raw["cpu_caps"], "cpu_caps", _TOPOLOGY_ALLOWED_KEYS)
    elif "arch" in topology and "features" in topology:
        cpu_caps = topology
    else:
        raise CpuVecPlannerError("spec requires 'cpu_caps' or arch+features in 'topology'")
    op = _validate_choice(raw["op"], "op", SUPPORTED_OPS) if "op" in raw else "mul_mat_vec"
    workload = _validate_choice(raw["workload"], "workload", SUPPORTED_WORKLOADS) if "workload" in raw else "moe_offload"
    batch_tokens = _strict_int(raw["batch_tokens"], "batch_tokens", min_value=1) if "batch_tokens" in raw else 1
    if "quant" in raw and "quants" in raw:
        raise CpuVecPlannerError("specify only one of 'quant' or 'quants', not both")
    if "quant" in raw:
        quants: Sequence[str] = (_validate_choice(raw["quant"], "quant", SUPPORTED_QUANTS),)
    elif "quants" in raw:
        if not isinstance(raw["quants"], (list, tuple)) or not raw["quants"]:
            raise CpuVecPlannerError("quants must be a non-empty list of quant names")
        quants = tuple(_validate_choice(item, "quant", SUPPORTED_QUANTS) for item in raw["quants"])
    else:
        quants = SUPPORTED_QUANTS
    merged_caps = {**topology, **cpu_caps}
    quant_plans = [select_cpu_quant_kernel(merged_caps, q, op=op) for q in quants]
    gaps = [p for p in quant_plans if p["has_coverage_gap"]]
    return {
        "schema": SCHEMA, "op": op, "workload": workload, "batch_tokens": batch_tokens,
        "quant_plans": quant_plans, "coverage_gap_count": len(gaps),
        "coverage_gaps": [{k: p[k] for k in ("quant", "selected_isa", "target_isa", "missing_isas", "potential_speedup", "gap_reason")} for p in gaps],
        "threadpool_plan": plan_cpu_threadpool(topology, workload=workload, batch_tokens=batch_tokens),
    }


def _load_spec_json(spec_arg: str) -> Mapping[str, Any]:
    path_str = _strict_str(spec_arg, "--spec")
    if path_str == "-":
        raw_bytes = sys.stdin.buffer.read(_MAX_SPEC_BYTES + 1)
    else:
        path = Path(path_str)
        if not path.is_file():
            raise CpuVecPlannerError(f"spec file not found: {path_str}")
        if os.stat(path).st_size > _MAX_SPEC_BYTES:
            raise CpuVecPlannerError(f"spec exceeds {_MAX_SPEC_BYTES} byte limit")
        raw_bytes = path.read_bytes()[: _MAX_SPEC_BYTES + 1]
    if len(raw_bytes) > _MAX_SPEC_BYTES:
        raise CpuVecPlannerError(f"spec exceeds {_MAX_SPEC_BYTES} byte limit")
    data = _pb.loads_strict_json(raw_bytes, reject_duplicates=False, error_cls=CpuVecPlannerError)
    return _strict_mapping(data, "spec")


def _format_human(plan: Mapping[str, Any]) -> str:
    tp = plan["threadpool_plan"]
    lines = [
        f"KE-11 CPU Vectorization & NUMA Plan ({plan['schema']})",
        f"workload={tp['workload']} batch_tokens={tp['batch_tokens']} naive_nproc={tp['naive_nproc']} -t={tp['threads_decode']} -tb={tp['threads_batch']} numa={tp['numa_policy']} speedup={tp['predicted_speedup_vs_nproc']}x",
        f"cli_flags={' '.join(tp['cli_flags'])}",
        f"quants_checked={len(plan['quant_plans'])} coverage_gaps={plan['coverage_gap_count']}",
    ]
    for qp in plan["quant_plans"]:
        t = qp["tile"]
        gap_tag = f" GAP({','.join(qp['missing_isas']) or 'scalar'} {qp['potential_speedup']}x)" if qp["has_coverage_gap"] else ""
        lines.append(f"  {qp['quant']}: {qp['selected_isa']} ({qp['kernel_kind']}) tile=({t['mc']},{t['nc']},{t['kc']}){gap_tag}")
    return "\n".join(lines)


def _sha256_canonical(payload: Mapping[str, Any]) -> str:
    raw = _pb.dumps_strict_json(payload, indent=None, sort_keys=True, ensure_ascii=True).replace(": ", ":").replace(", ", ",")
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _parse_int_safe(raw: str) -> Optional[int]:
    try:
        return int(raw.strip(), 10)
    except (ValueError, OverflowError):
        return None


def _normalize_isa_bucket(arch: str, raw_feats: set[str]) -> Tuple[list[str], list[str]]:
    ext = set(raw_feats)
    for src_f, dst_f, req_arch in (("avx512f", "avx512", "x86_64"), ("sme2", "sme", "arm64"), ("sve2", "sve", "arm64")):
        if arch == req_arch and src_f in ext:
            ext.add(dst_f)
    return sorted(ext & ARCH_FEATURES[arch]), sorted(ext)


def parse_macos_sysctl_isa(text: str) -> dict[str, Any]:
    if type(text) is not str:
        raise CpuVecPlannerError(f"sysctl text must be a str, got {type(text).__name__}")
    raw_feats: set[str] = set()
    saw_arm = saw_x86 = False
    sme_svl_bits = p_cores = e_cores = logical_cpus = 0
    brand = ""
    for line in text.splitlines():
        m = _SYSCTL_LINE_RE.match(line)
        if not m:
            continue
        key_l, val = m.group(1).lower(), m.group(2)
        if key_l == "machdep.cpu.brand_string":
            if val and not _pb.has_control_chars(val):
                brand = val.strip()
        elif key_l in ("hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "hw.ncpu", "hw.optional.arm.sme_max_svl_b"):
            parsed = _parse_int_safe(val)
            if parsed is not None:
                if key_l == "hw.perflevel0.physicalcpu" and parsed > 0:
                    p_cores = parsed
                elif key_l == "hw.perflevel1.physicalcpu" and parsed >= 0:
                    e_cores = parsed
                elif key_l == "hw.ncpu" and parsed > 0:
                    logical_cpus = parsed
                elif key_l == "hw.optional.arm.sme_max_svl_b" and parsed > 0:
                    sme_svl_bits = parsed * 8
        elif key_l == "hw.optional.arm64" and _parse_int_safe(val) == 1:
            saw_arm = True
        else:
            if key_l.startswith(("hw.optional.arm.", "hw.optional.neon")):
                saw_arm = True
            mapped = _MACOS_SYSCTL_MAP.get(key_l)
            if mapped is not None:
                saw_arm = saw_arm or mapped[0] == "arm64"
                saw_x86 = saw_x86 or mapped[0] == "x86_64"
                if _parse_int_safe(val) == 1:
                    raw_feats.add(mapped[1])
    arch = "arm64" if saw_arm or not saw_x86 else "x86_64"
    ke11_feats, ext_feats = _normalize_isa_bucket(arch, raw_feats)
    return {
        "schema": SCHEMA, "source": "macos_sysctl", "arch": arch,
        "features": ke11_feats, "extended_features": ext_feats,
        "sve_vl_bits": 0, "sme_svl_bits": sme_svl_bits, "brand": brand,
        "p_cores": p_cores, "e_cores": e_cores, "logical_cpus": logical_cpus or (p_cores + e_cores),
    }


def parse_linux_cpuinfo_isa(text: str) -> dict[str, Any]:
    if type(text) is not str:
        raise CpuVecPlannerError(f"cpuinfo text must be a str, got {type(text).__name__}")
    raw_feats: set[str] = set()
    saw_arm = saw_x86 = False
    brand, logical_cpus, cur_phys = "", 0, "0"
    physical_ids: set[str] = set()
    core_pairs: set[Tuple[str, str]] = set()
    for line in text.splitlines():
        if ":" not in line:
            continue
        k_norm, val = (p.strip() for p in line.split(":", 1))
        k_l = k_norm.lower()
        if k_l == "processor":
            logical_cpus += 1
        elif k_l == "physical id":
            cur_phys = val
            physical_ids.add(val)
        elif k_l == "core id":
            core_pairs.add((cur_phys, val))
        elif k_l in ("model name", "hardware") and not brand and val and not _pb.has_control_chars(val):
            brand = val
        elif k_norm == "Features":
            saw_arm = True
            raw_feats.update(_LINUX_ARM_FLAG_MAP[t.lower()] for t in val.split() if t.lower() in _LINUX_ARM_FLAG_MAP)
        elif k_norm == "flags":
            saw_x86 = True
            raw_feats.update(_LINUX_X86_FLAG_MAP[t.lower()] for t in val.split() if t.lower() in _LINUX_X86_FLAG_MAP)
    if not (saw_arm or saw_x86):
        raise CpuVecPlannerError("cpuinfo text contains neither 'flags' nor 'Features' lines")
    arch = "x86_64" if saw_x86 else "arm64"
    ke11_feats, ext_feats = _normalize_isa_bucket(arch, raw_feats)
    return {
        "schema": SCHEMA, "source": "linux_cpuinfo", "arch": arch,
        "features": ke11_feats, "extended_features": ext_feats,
        "sve_vl_bits": 0, "sme_svl_bits": 0, "brand": brand,
        "p_cores": len(core_pairs) if core_pairs else logical_cpus, "e_cores": 0,
        "logical_cpus": logical_cpus, "numa_nodes_hint": max(1, len(physical_ids)) if physical_ids else 1,
    }


def detect_host_isa(
    *, sysctl_text: Optional[str] = None, cpuinfo_text: Optional[str] = None,
    platform_system: Optional[str] = None, runner: Optional[Any] = None,
) -> dict[str, Any]:
    if sysctl_text is not None and cpuinfo_text is not None:
        raise CpuVecPlannerError("pass only one of sysctl_text or cpuinfo_text")
    if sysctl_text is not None:
        return parse_macos_sysctl_isa(sysctl_text)
    if cpuinfo_text is not None:
        return parse_linux_cpuinfo_isa(cpuinfo_text)
    sys_name = platform.system() if platform_system is None else _strict_str(platform_system, "platform_system")
    run_fn = subprocess.run if runner is None else runner
    if sys_name == "Darwin":
        cmd = ["sysctl", "hw.optional", "machdep.cpu.brand_string", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "hw.ncpu"]
        proc = run_fn(cmd, capture_output=True, text=True, timeout=10, check=False)
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if proc.returncode != 0 and "hw.optional" not in combined:
            raise CpuVecPlannerError(f"sysctl probe failed (rc={proc.returncode})")
        return parse_macos_sysctl_isa(combined)
    if sys_name == "Linux":
        p = Path("/proc/cpuinfo")
        if not p.is_file():
            raise CpuVecPlannerError("/proc/cpuinfo is not available on this host")
        return parse_linux_cpuinfo_isa(p.read_text(encoding="utf-8", errors="replace"))
    raise CpuVecPlannerError(f"unsupported host OS for live ISA detection: {sys_name!r}")


def parse_ggml_cpu_features(output: str) -> dict[str, Any]:
    if type(output) is not str:
        raise CpuVecPlannerError(f"probe output must be a str, got {type(output).__name__}")
    raw_flags: dict[str, int] = {}
    enabled: set[str] = set()
    sve_vl_bits = 0
    banner_lines: list[str] = []
    for line in output.splitlines():
        has_kv = False
        for m in _GGML_KV_RE.finditer(line):
            name, val = m.group(1), int(m.group(2), 10)
            if name in _GGML_CPU_FLAG_MAP or name == "SVE_CNT" or name in _EXTRA_GGML_KEYS:
                has_kv = True
                raw_flags[name] = val
                if name == "SVE_CNT" and val > 0:
                    sve_vl_bits = val * 8 if val <= 256 else val
                elif val > 0 and name in _GGML_CPU_FLAG_MAP:
                    enabled.add(_GGML_CPU_FLAG_MAP[name])
        if has_kv or ("cpu" in line.lower() and any(k in line.lower() for k in ("available devices", "load_backend", "system_info"))):
            banner_lines.append(line.strip())
    for src_f, dst_f in (("avx512f", "avx512"), ("sme2", "sme"), ("sve2", "sve")):
        if src_f in enabled:
            enabled.add(dst_f)
    return {"features": sorted(enabled), "raw_flags": dict(sorted(raw_flags.items())), "sve_vl_bits": sve_vl_bits, "banner_lines": banner_lines}


def _recommended_cmake_flags_for_missing(arch: str, missing: Sequence[str]) -> list[str]:
    mset = set(missing)
    if arch == "x86_64":
        mapping = (
            (("avx2",), "-DGGML_AVX2=ON"), (("avx_vnni",), "-DGGML_AVX_VNNI=ON"),
            (("avx512", "avx512f"), "-DGGML_AVX512=ON"), (("avx512_vnni",), "-DGGML_AVX512_VNNI=ON"),
            (("avx512_bf16",), "-DGGML_AVX512_BF16=ON"), (("amx",), "-DGGML_AMX_INT8=ON"),
        )
        return [flag for keys, flag in mapping if any(k in mset for k in keys)]
    if not mset:
        return []
    march = ["armv8.2-a", *(f for f in ("dotprod", "fp16", "bf16", "i8mm", "sve", "sve2", "sme", "sme2") if f in mset)]
    flags = [f"-DCMAKE_C_FLAGS=-march={'+'.join(march)}"]
    if mset & {"i8mm", "sme", "sme2"}:
        flags.append("-DGGML_CPU_KLEIDIAI=ON")
    return flags


def probe_live_cpu_isa(
    bench_bin: Path | str, *, host_isa: Optional[Mapping[str, Any]] = None,
    sysctl_text: Optional[str] = None, cpuinfo_text: Optional[str] = None,
    args: Optional[Sequence[str]] = None, timeout_s: float = _PROBE_TIMEOUT_DEFAULT_S,
    runner: Optional[Any] = None,
) -> dict[str, Any]:
    bin_str = _strict_str(str(bench_bin), "bench_bin")
    timeout = _strict_positive_float(timeout_s, "timeout_s", max_value=3600.0)
    if runner is None:
        bp = Path(bin_str)
        if not bp.is_file() or not os.access(bp, os.X_OK):
            raise CpuVecPlannerError(f"probe binary not found or not executable: {bin_str}")
    if host_isa is not None:
        h = dict(_strict_mapping(host_isa, "host_isa"))
        arch = _validate_choice(h.get("arch", "arm64"), "arch", SUPPORTED_ARCHS)
        hw_ke11, hw_ext = _normalize_isa_bucket(arch, {str(f) for f in h.get("extended_features", h.get("features", ()))})
        host_norm: dict[str, Any] = {
            "source": str(h.get("source", "caller")), "arch": arch, "features": hw_ke11,
            "extended_features": hw_ext, "brand": str(h.get("brand", "")),
            "sve_vl_bits": int(h.get("sve_vl_bits", 0)), "sme_svl_bits": int(h.get("sme_svl_bits", 0)),
        }
    else:
        host_norm = detect_host_isa(sysctl_text=sysctl_text, cpuinfo_text=cpuinfo_text, runner=runner)
        arch = host_norm["arch"]
    probe_args: Tuple[str, ...] = (
        (() if "test-backend-ops" in Path(bin_str).name.lower() else ("--list-devices",))
        if args is None
        else tuple(_strict_str(a, "args[]", allow_empty=True) for a in args)
    )
    proc = (subprocess.run if runner is None else runner)([bin_str, *probe_args], capture_output=True, text=True, timeout=timeout, check=False)
    parsed = parse_ggml_cpu_features(f"{proc.stdout or ''}\n{proc.stderr or ''}"[:_MAX_PROBE_OUTPUT_BYTES])
    compiled_set = set(parsed["features"])
    missing_compiled = sorted((set(host_norm["extended_features"]) & set(_EXTENDED_COMPARE_FEATURES[arch])) - compiled_set)
    ke11_caps = {"arch": arch, "features": sorted(compiled_set & ARCH_FEATURES[arch])}
    kernel_gaps = [
        {k: sel[k] for k in ("quant", "selected_isa", "target_isa", "missing_isas", "gap_reason")}
        for q in ("q4_0", "q4_K", "q8_0")
        if (sel := select_cpu_quant_kernel(ke11_caps, q, op="mul_mat_vec"))["has_coverage_gap"]
    ]
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "status": "GAP" if (missing_compiled or proc.returncode != 0) else "PASS",
        "probe_bin": bin_str, "probe_args": list(probe_args), "returncode": int(proc.returncode),
        "host_source": host_norm["source"], "arch": arch, "brand": host_norm.get("brand", ""),
        "host_features": host_norm["features"], "host_extended_features": host_norm["extended_features"],
        "compiled_features": sorted(compiled_set), "missing_compiled_features": missing_compiled,
        "recommended_cmake_flags": _recommended_cmake_flags_for_missing(arch, missing_compiled),
        "kernel_gaps": kernel_gaps, "raw_ggml_flags": parsed["raw_flags"], "banner_lines": parsed["banner_lines"],
    }
    receipt["receipt_sha256"] = _sha256_canonical(receipt)
    return receipt


def _read_text_file(path_arg: str, label: str) -> str:
    path_str = _strict_str(path_arg, label)
    path = Path(path_str)
    if not path.is_file():
        raise CpuVecPlannerError(f"{label} file not found: {path_str}")
    if os.stat(path).st_size > _MAX_SPEC_BYTES:
        raise CpuVecPlannerError(f"{label} exceeds {_MAX_SPEC_BYTES} byte limit")
    return path.read_text(encoding="utf-8", errors="replace")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KE-11 CPU backend vectorization and NUMA threadpool planner")
    p.add_argument("--spec", default=None, help="Path to JSON spec file, or '-' for stdin")
    p.add_argument("--probe-host", action="store_true", help="Detect live host CPU ISA flags")
    p.add_argument("--probe-bin", default=None, help="Path to llama-bench or test-backend-ops to probe active ggml-cpu ISA")
    p.add_argument("--sysctl-file", default=None, help="Fixture file containing macOS sysctl hw.optional output")
    p.add_argument("--cpuinfo-file", default=None, help="Fixture file containing Linux /proc/cpuinfo output")
    p.add_argument("--json", action="store_true", help="Emit strict JSON output")
    return p


def _dispatch(args: argparse.Namespace) -> Any:
    if args.probe_bin is not None or args.probe_host:
        sysctl_text = _read_text_file(args.sysctl_file, "--sysctl-file") if args.sysctl_file else None
        cpuinfo_text = _read_text_file(args.cpuinfo_file, "--cpuinfo-file") if args.cpuinfo_file else None
        result = (
            probe_live_cpu_isa(args.probe_bin, sysctl_text=sysctl_text, cpuinfo_text=cpuinfo_text)
            if args.probe_bin is not None
            else detect_host_isa(sysctl_text=sysctl_text, cpuinfo_text=cpuinfo_text)
        )
        if args.json:
            return result
        if "status" in result:
            return (
                f"KE-11 Live ISA Probe [{result['status']}] arch={result['arch']} "
                f"host={','.join(result['host_extended_features']) or 'none'} "
                f"compiled={','.join(result['compiled_features']) or 'none'} "
                f"missing={','.join(result['missing_compiled_features']) or 'none'}"
            )
        return f"KE-11 Host ISA ({result['source']}) arch={result['arch']} features={','.join(result['extended_features']) or 'none'}"
    if args.spec is None:
        raise CpuVecPlannerError("requires --spec, --probe-host, or --probe-bin")
    plan = plan_cpu_backend(_load_spec_json(args.spec))
    return plan if args.json else _format_human(plan)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _pb.run_planner_cli(
        _build_parser, _dispatch,
        error_cls=(CpuVecPlannerError, OverflowError, ValueError, TypeError, KeyError, OSError),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
