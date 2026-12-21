"""KE-11 CPU backend vectorization and NUMA threadpool planner.

Schema: ``sandrune.cpu_vec_planner_ke11.v1``

Pure Python stdlib planner grounded in ``ggml/src/ggml-cpu/arch/{arm,x86}``
and ``ggml/src/ggml-cpu/amx/mmq.cpp`` kernel coverage:

1. Quant kernel ISA dispatch matrix & coverage gap detector
   (``select_cpu_quant_kernel``) across ARM64 (``neon``, ``dotprod``, ``i8mm``,
   ``sve``, ``sve2``, ``sme``) and x86_64 (``avx2``, ``avx_vnni``, ``avx512``,
   ``avx512_vnni``, ``amx``) for all 14 SandRunes quant types, plus L2/L3-aware
   packed GEMM tile sizing ``(mc, nc, kc)``.
2. NUMA and hybrid P/E-core threadpool planner (``plan_cpu_threadpool``) that
   pins latency-bound decode and MoE-offload threads strictly to physical
   P-cores (no SMT oversubscription, no E-core stragglers), selects
   ``distribute`` / ``isolate`` / ``numactl`` NUMA policies for multi-socket
   hosts, emits ``-t`` / ``-tb`` / ``--numa`` flags, and estimates speedup vs
   naive ``nproc``.

CLI:
    python3 -m tools.sandrune.cpu_vec_planner --spec <path.json|-> [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

SCHEMA = "sandrune.cpu_vec_planner_ke11.v1"

SUPPORTED_ARCHS: Tuple[str, ...] = ("arm64", "x86_64")
SUPPORTED_OPS: Tuple[str, ...] = ("mul_mat_vec", "mul_mat", "mul_mat_id")
SUPPORTED_WORKLOADS: Tuple[str, ...] = (
    "decode",
    "moe_offload",
    "prefill",
    "encoder",
    "mixed",
)
SUPPORTED_QUANTS: Tuple[str, ...] = (
    "q4_0",
    "q8_0",
    "q4_K",
    "q5_K",
    "q6_K",
    "q3_K",
    "q2_K",
    "iq4_nl",
    "iq4_xs",
    "iq2_xs",
    "q1_0",
    "tq1_0",
    "tq2_0",
    "mxfp4",
)

ARM64_FEATURES: Tuple[str, ...] = (
    "neon",
    "dotprod",
    "i8mm",
    "sve",
    "sve2",
    "sme",
)
X86_64_FEATURES: Tuple[str, ...] = (
    "avx2",
    "avx_vnni",
    "avx512",
    "avx512_vnni",
    "amx",
)
ARCH_FEATURES: dict[str, frozenset[str]] = {
    "arm64": frozenset(ARM64_FEATURES),
    "x86_64": frozenset(X86_64_FEATURES),
}

# Verified dispatch priority order (highest throughput first).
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

# Modeled relative compute throughput vs scalar=1.0 for gap speedup estimates.
ISA_THROUGHPUT: dict[str, dict[str, dict[str, float]]] = {
    "arm64": {
        "mul_mat_vec": {
            "scalar": 1.0,
            "neon": 4.0,
            "dotprod": 8.0,
            "sve": 10.0,
            "i8mm": 12.0,
            "sve2": 14.0,
            "sme": 20.0,
        },
        "mul_mat": {
            "scalar": 1.0,
            "neon": 4.0,
            "dotprod": 9.0,
            "sve": 12.0,
            "sve2": 14.0,
            "i8mm": 18.0,
            "sme": 32.0,
        },
        "mul_mat_id": {
            "scalar": 1.0,
            "neon": 4.0,
            "dotprod": 9.0,
            "sve": 12.0,
            "sve2": 14.0,
            "i8mm": 18.0,
            "sme": 32.0,
        },
    },
    "x86_64": {
        "mul_mat_vec": {
            "scalar": 1.0,
            "avx2": 8.0,
            "avx_vnni": 12.0,
            "avx512": 16.0,
            "avx512_vnni": 22.0,
            "amx": 22.0,
        },
        "mul_mat": {
            "scalar": 1.0,
            "avx2": 8.0,
            "avx_vnni": 12.0,
            "avx512": 16.0,
            "avx512_vnni": 24.0,
            "amx": 48.0,
        },
        "mul_mat_id": {
            "scalar": 1.0,
            "avx2": 8.0,
            "avx_vnni": 12.0,
            "avx512": 16.0,
            "avx512_vnni": 24.0,
            "amx": 48.0,
        },
    },
}

# Register microkernel tiles (mr, nr) per ISA tier for packed GEMM sizing.
ISA_MICROKERNEL_TILE: dict[str, Tuple[int, int]] = {
    "scalar": (1, 1),
    "neon": (4, 4),
    "dotprod": (4, 4),
    "sve": (8, 4),
    "sve2": (8, 4),
    "i8mm": (8, 8),
    "sme": (16, 16),
    "avx2": (8, 4),
    "avx_vnni": (8, 4),
    "avx512": (16, 8),
    "avx512_vnni": (16, 8),
    "amx": (16, 16),
}

# Exact block geometry verified against ggml/src/ggml-common.h:
# (qk, block_bytes, act_type).
QUANT_GEOMETRY: dict[str, Tuple[int, int, str]] = {
    "q4_0": (32, 18, "q8_0"),
    "q8_0": (32, 34, "q8_0"),
    "q4_K": (256, 144, "q8_K"),
    "q5_K": (256, 176, "q8_K"),
    "q6_K": (256, 210, "q8_K"),
    "q3_K": (256, 110, "q8_K"),
    "q2_K": (256, 84, "q8_K"),
    "iq4_nl": (32, 18, "q8_0"),
    "iq4_xs": (256, 136, "q8_K"),
    "iq2_xs": (256, 74, "q8_K"),
    "q1_0": (128, 18, "q8_0"),
    "tq1_0": (256, 54, "q8_K"),
    "tq2_0": (256, 66, "q8_K"),
    "mxfp4": (32, 17, "q8_0"),
}

ACT_BYTES_PER_ELEM: dict[str, float] = {
    "q8_0": 34.0 / 32.0,
    "q8_K": 292.0 / 256.0,
}

# Verified SIMD kernel coverage grounded in ggml/src/ggml-cpu:
# - arch/arm/quants.c and arch/arm/repack.cpp (no sve2 or sme kernels yet)
# - arch/x86/quants.c, arch/x86/repack.cpp, and amx/mmq.cpp
_ARM_DOT_FULL = frozenset(("neon", "dotprod", "sve", "i8mm"))
_ARM_DOT_SVE = frozenset(("neon", "dotprod", "sve"))
_ARM_DOT_BASE = frozenset(("neon", "dotprod"))

_ARM_GEMM_FULL = frozenset(("neon", "dotprod", "sve", "i8mm"))
_ARM_GEMM_BASE = frozenset(("neon", "dotprod"))

_X86_DOT_VNNI = frozenset(("avx2", "avx_vnni", "avx512_vnni"))
_X86_DOT_Q1 = frozenset(("avx2", "avx_vnni", "avx512", "avx512_vnni"))
_X86_DOT_BASE = frozenset(("avx2",))

_X86_GEMM_AMX_VNNI = frozenset(("avx2", "avx_vnni", "avx512", "avx512_vnni", "amx"))
_X86_GEMM_AMX_BASE = frozenset(("avx2", "amx"))
_X86_GEMM_REPACK_BASE = frozenset(("avx2", "avx_vnni", "avx512", "avx512_vnni"))

VERIFIED_VEC_DOT_ISAS: dict[str, dict[str, frozenset[str]]] = {
    "arm64": {
        "q4_0": _ARM_DOT_FULL,
        "q8_0": _ARM_DOT_FULL,
        "q4_K": _ARM_DOT_FULL,
        "q5_K": _ARM_DOT_BASE,
        "q6_K": _ARM_DOT_FULL,
        "q3_K": _ARM_DOT_SVE,
        "q2_K": _ARM_DOT_SVE,
        "iq4_nl": _ARM_DOT_BASE,
        "iq4_xs": _ARM_DOT_BASE,
        "iq2_xs": _ARM_DOT_BASE,
        "q1_0": _ARM_DOT_BASE,
        "tq1_0": _ARM_DOT_BASE,
        "tq2_0": _ARM_DOT_BASE,
        "mxfp4": _ARM_DOT_BASE,
    },
    "x86_64": {
        "q4_0": _X86_DOT_VNNI,
        "q8_0": _X86_DOT_VNNI,
        "q4_K": _X86_DOT_BASE,
        "q5_K": _X86_DOT_BASE,
        "q6_K": _X86_DOT_BASE,
        "q3_K": _X86_DOT_BASE,
        "q2_K": _X86_DOT_BASE,
        "iq4_nl": _X86_DOT_BASE,
        "iq4_xs": _X86_DOT_BASE,
        "iq2_xs": _X86_DOT_BASE,
        "q1_0": _X86_DOT_Q1,
        "tq1_0": _X86_DOT_BASE,
        "tq2_0": _X86_DOT_BASE,
        "mxfp4": _X86_DOT_BASE,
    },
}

VERIFIED_PACKED_GEMM_ISAS: dict[str, dict[str, frozenset[str]]] = {
    "arm64": {
        "q4_0": _ARM_GEMM_FULL,
        "q8_0": _ARM_GEMM_FULL,
        "q4_K": _ARM_GEMM_FULL,
        "q5_K": _ARM_GEMM_BASE,
        "q6_K": _ARM_GEMM_FULL,
        "q3_K": frozenset(),
        "q2_K": frozenset(),
        "iq4_nl": _ARM_GEMM_BASE,
        "iq4_xs": frozenset(),
        "iq2_xs": frozenset(),
        "q1_0": _ARM_GEMM_BASE,
        "tq1_0": frozenset(),
        "tq2_0": frozenset(),
        "mxfp4": _ARM_GEMM_BASE,
    },
    "x86_64": {
        "q4_0": _X86_GEMM_AMX_VNNI,
        "q8_0": _X86_GEMM_AMX_VNNI,
        "q4_K": _X86_GEMM_AMX_VNNI,
        "q5_K": _X86_GEMM_AMX_BASE,
        "q6_K": _X86_GEMM_AMX_BASE,
        "q3_K": frozenset(),
        "q2_K": _X86_GEMM_REPACK_BASE,
        "iq4_nl": _X86_GEMM_REPACK_BASE,
        "iq4_xs": _X86_GEMM_AMX_BASE,
        "iq2_xs": frozenset(),
        "q1_0": frozenset(),
        "tq1_0": frozenset(),
        "tq2_0": frozenset(),
        "mxfp4": _X86_GEMM_REPACK_BASE,
    },
}

_DEFAULT_TOPOLOGY = {
    "p_cores": 8,
    "e_cores": 0,
    "smt_threads": 1,
    "numa_nodes": 1,
    "l2_kib_per_core": 1024.0,
    "l3_mib": 16.0,
    "dram_bw_gbps": 100.0,
}

_TOPOLOGY_ALLOWED_KEYS = frozenset(
    {
        "label",
        "arch",
        "features",
        "p_cores",
        "e_cores",
        "smt_threads",
        "numa_nodes",
        "l2_kib_per_core",
        "l3_mib",
        "dram_bw_gbps",
    }
)

_SPEC_ALLOWED_KEYS = frozenset(
    {
        "schema",
        "cpu_caps",
        "topology",
        "quant",
        "quants",
        "op",
        "workload",
        "batch_tokens",
    }
)

_MAX_INT_BOUND = 1_000_000_000
_MAX_SPEC_BYTES = 1024 * 1024

# Performance model constants for NUMA and hybrid P/E-core step time estimates.
_E_CORE_REL_SPEED = 0.42
_SMT_CONTENTION_FACTOR = 0.72
_BARRIER_ALPHA_DECODE = 0.015
_BARRIER_ALPHA_BATCH = 0.004
_NUMA_REMOTE_PENALTY = 0.35
_CACHE_UTIL_FRACTION = 0.75


class CpuVecPlannerError(ValueError):
    """Fail-closed validation or planning error for KE-11."""


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _reject_json_constant(token: str) -> Any:
    raise CpuVecPlannerError(f"non-finite JSON constant rejected: {token}")


def _strict_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise CpuVecPlannerError(f"{name} must be a str, got {type(value).__name__}")
    if _has_control_chars(value):
        raise CpuVecPlannerError(f"{name} must not contain control characters")
    if not allow_empty and not value.strip():
        raise CpuVecPlannerError(f"{name} must be a non-empty str")
    return value


def _strict_mapping(value: Any, name: str, allowed_keys: Optional[frozenset[str]] = None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CpuVecPlannerError(f"{name} must be a mapping, got {type(value).__name__}")
    for key in value.keys():
        k_str = _strict_str(key, f"{name} key")
        if allowed_keys is not None and k_str not in allowed_keys:
            raise CpuVecPlannerError(f"unknown field {k_str!r} in {name}")
    return value


def _strict_int(value: Any, name: str, *, min_value: int, max_value: int = _MAX_INT_BOUND) -> int:
    if type(value) is not int:
        raise CpuVecPlannerError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise CpuVecPlannerError(f"{name} must be >= {min_value}, got {value}")
    if value > max_value:
        raise CpuVecPlannerError(f"{name} exceeds maximum bound {max_value}")
    return value


def _strict_positive_float(value: Any, name: str, *, max_value: float = 1e12) -> float:
    if type(value) not in (int, float):
        raise CpuVecPlannerError(f"{name} must be int or float, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise CpuVecPlannerError(f"{name} overflows float range") from exc
    if not math.isfinite(fval):
        raise CpuVecPlannerError(f"{name} must be finite, got {value!r}")
    if fval <= 0.0:
        raise CpuVecPlannerError(f"{name} must be > 0, got {fval!r}")
    if fval > max_value:
        raise CpuVecPlannerError(f"{name} exceeds maximum bound {max_value:g}, got {fval!r}")
    return fval


def _validate_arch(raw: Any) -> str:
    arch = _strict_str(raw, "arch")
    if arch not in ARCH_FEATURES:
        raise CpuVecPlannerError(
            f"unknown arch {arch!r}; expected one of {', '.join(SUPPORTED_ARCHS)}"
        )
    return arch


def _validate_op(raw: Any) -> str:
    op = _strict_str(raw, "op")
    if op not in SUPPORTED_OPS:
        raise CpuVecPlannerError(
            f"unknown op {op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
        )
    return op


def _validate_quant(raw: Any) -> str:
    quant = _strict_str(raw, "quant")
    if quant not in QUANT_GEOMETRY:
        raise CpuVecPlannerError(
            f"unknown quant {quant!r}; expected one of {', '.join(SUPPORTED_QUANTS)}"
        )
    return quant


def _validate_workload(raw: Any) -> str:
    workload = _strict_str(raw, "workload")
    if workload not in SUPPORTED_WORKLOADS:
        raise CpuVecPlannerError(
            f"unknown workload {workload!r}; expected one of {', '.join(SUPPORTED_WORKLOADS)}"
        )
    return workload


def _validate_features(arch: str, raw: Any) -> frozenset[str]:
    if isinstance(raw, (str, bytes, Mapping)):
        raise CpuVecPlannerError(f"features must be a sequence or set of str, got {type(raw).__name__}")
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
        out["arch"] = _validate_arch(mapping["arch"])
    if "features" in mapping:
        if "arch" not in out:
            raise CpuVecPlannerError("arch is required when features is specified")
        out["features"] = sorted(_validate_features(out["arch"], mapping["features"]))

    int_specs = (
        ("p_cores", 1),
        ("e_cores", 0),
        ("smt_threads", 1),
        ("numa_nodes", 1),
    )
    for field, min_val in int_specs:
        if field in mapping:
            out[field] = _strict_int(mapping[field], field, min_value=min_val)
        elif require_all:
            raise CpuVecPlannerError(f"missing required topology field {field!r}")
        else:
            out[field] = _DEFAULT_TOPOLOGY[field]

    float_specs = ("l2_kib_per_core", "l3_mib", "dram_bw_gbps")
    for field in float_specs:
        if field in mapping:
            out[field] = _strict_positive_float(mapping[field], field, max_value=1e9)
        elif require_all:
            raise CpuVecPlannerError(f"missing required topology field {field!r}")
        else:
            out[field] = _DEFAULT_TOPOLOGY[field]

    if out["numa_nodes"] > out["p_cores"]:
        raise CpuVecPlannerError(
            f"numa_nodes ({out['numa_nodes']}) cannot exceed p_cores ({out['p_cores']})"
        )
    return out


def _floor_multiple(value: int, mult: int) -> int:
    if mult <= 1:
        return max(1, value)
    return max(mult, (value // mult) * mult)


def _estimate_gemm_tile(
    *,
    selected_isa: str,
    quant: str,
    l2_kib_per_core: float,
    l3_mib: float,
    p_cores: int,
) -> dict[str, Any]:
    qk, block_bytes, act_type = QUANT_GEOMETRY[quant]
    weight_bpe = block_bytes / float(qk)
    act_bpe = ACT_BYTES_PER_ELEM[act_type]
    mr, nr = ISA_MICROKERNEL_TILE[selected_isa]

    l2_budget = l2_kib_per_core * 1024.0 * _CACHE_UTIL_FRACTION
    l3_share_bytes = (l3_mib * 1024.0 * 1024.0 * _CACHE_UTIL_FRACTION) / float(p_cores)

    # Size kc as a multiple of qk so packed B panel and A micro-panel fit in L2.
    # Start from a balanced nc target that scales smoothly with L2 capacity.
    nc_cap = max(nr, min(512, _floor_multiple(int(math.sqrt(max(1.0, l2_budget / max(weight_bpe, 1e-6)))), nr)))
    if nc_cap < nr:
        nc_cap = nr

    # Try kc candidates from up to 32*qk down to qk so large L2 caches scale cleanly.
    max_kc_blocks = max(1, min(32, int(l2_budget // max(1.0, qk * (nc_cap * weight_bpe + mr * act_bpe)))))
    kc = max_kc_blocks * qk
    # Refine nc to fill remaining L2 budget cleanly while staying aligned to nr.
    denom_b = kc * weight_bpe
    a_micro_bytes = mr * kc * act_bpe
    rem_for_b = l2_budget - a_micro_bytes
    if rem_for_b > 0.0 and denom_b > 0.0:
        nc_fit = int(rem_for_b // denom_b)
        nc = max(nr, min(512, _floor_multiple(nc_fit, nr)))
    else:
        nc = nr

    # Size mc so the packed A macro-panel (mc * kc * act_bpe) fits per-core L3 share.
    mc_raw = int(l3_share_bytes // max(1.0, kc * act_bpe))
    mc = max(mr, min(4096, _floor_multiple(mc_raw, mr)))

    l2_footprint_bytes = kc * nc * weight_bpe + mr * kc * act_bpe
    l3_footprint_bytes = mc * kc * act_bpe
    return {
        "mc": mc,
        "nc": nc,
        "kc": kc,
        "mr": mr,
        "nr": nr,
        "qk_align": qk,
        "weight_bytes_per_elem": round(weight_bpe, 6),
        "activation_bytes_per_elem": round(act_bpe, 6),
        "l2_footprint_kib": round(l2_footprint_bytes / 1024.0, 3),
        "l3_footprint_mib": round(l3_footprint_bytes / (1024.0 * 1024.0), 4),
        "fits_l2": l2_footprint_bytes <= l2_kib_per_core * 1024.0,
        "fits_l3": l3_footprint_bytes <= (l3_mib * 1024.0 * 1024.0) / float(p_cores),
    }


def _kernel_symbol(arch: str, quant: str, op: str, selected_isa: str, kernel_kind: str) -> str:
    act_type = QUANT_GEOMETRY[quant][2]
    if op == "mul_mat_vec":
        return f"ggml_vec_dot_{quant}_{act_type}_{selected_isa}"
    if kernel_kind == "packed_gemm":
        return f"ggml_gemm_{quant}_{arch}_{selected_isa}"
    if op == "mul_mat_id":
        return f"ggml_mul_mat_id_vecdot_{quant}_{act_type}_{selected_isa}"
    return f"ggml_mul_mat_vecdot_{quant}_{act_type}_{selected_isa}"


def select_cpu_quant_kernel(
    cpu_caps: Mapping[str, Any],
    quant: str,
    *,
    op: str = "mul_mat_vec",
) -> dict[str, Any]:
    """Select the highest-throughput verified SIMD kernel and detect gaps.

    Parameters
    ----------
    cpu_caps:
        Mapping containing ``arch`` (``"arm64"`` or ``"x86_64"``), ``features``
        (sequence/set of ISA feature names valid for ``arch``), and optional
        cache/topology fields (``l2_kib_per_core``, ``l3_mib``, ``p_cores``).
    quant:
        One of ``SUPPORTED_QUANTS``.
    op:
        One of ``"mul_mat_vec"``, ``"mul_mat"``, or ``"mul_mat_id"``.
    """
    caps = _strict_mapping(cpu_caps, "cpu_caps", _TOPOLOGY_ALLOWED_KEYS)
    if "arch" not in caps:
        raise CpuVecPlannerError("cpu_caps missing required field 'arch'")
    if "features" not in caps:
        raise CpuVecPlannerError("cpu_caps missing required field 'features'")

    arch = _validate_arch(caps["arch"])
    features = _validate_features(arch, caps["features"])
    topo = _validate_topology_fields(caps, require_all=False)
    valid_quant = _validate_quant(quant)
    valid_op = _validate_op(op)

    priority = ARCH_PRIORITY[arch][valid_op]
    throughput = ISA_THROUGHPUT[arch][valid_op]
    rank = {isa: idx for idx, isa in enumerate(priority)}

    vec_verified = VERIFIED_VEC_DOT_ISAS[arch][valid_quant]
    gemm_verified = VERIFIED_PACKED_GEMM_ISAS[arch][valid_quant]

    if valid_op == "mul_mat_vec":
        eligible = vec_verified
    else:
        eligible = vec_verified | gemm_verified

    # Highest-tier ISA advertised by the CPU (for this arch/op).
    advertised_ordered = [isa for isa in priority if isa in features]
    target_isa = advertised_ordered[0] if advertised_ordered else "scalar"

    # Highest-tier verified ISA that the CPU actually supports.
    selected_isa = "scalar"
    for isa in priority:
        if isa == "scalar":
            break
        if isa in features and isa in eligible:
            selected_isa = isa
            break

    if selected_isa == "scalar":
        kernel_kind = "scalar"
        packed_gemm_supported = False
    elif valid_op == "mul_mat_vec":
        kernel_kind = "vec_dot"
        packed_gemm_supported = False
    elif selected_isa in gemm_verified:
        kernel_kind = "packed_gemm"
        packed_gemm_supported = True
    else:
        kernel_kind = "vec_dot_loop"
        packed_gemm_supported = False

    missing_isas = [
        isa
        for isa in advertised_ordered
        if rank[isa] < rank[selected_isa] and isa not in eligible
    ]
    is_scalar_fallback = selected_isa == "scalar"
    has_coverage_gap = bool(missing_isas) or is_scalar_fallback

    sel_tput = throughput[selected_isa]
    tgt_tput = throughput[target_isa]
    potential_speedup = round(max(1.0, tgt_tput / sel_tput), 3)

    if missing_isas:
        missing_str = ", ".join(missing_isas)
        gap_reason = (
            f"no verified {missing_str} kernel for {arch} {valid_quant} {valid_op}; "
            f"falling back to {selected_isa}"
        )
    elif is_scalar_fallback:
        gap_reason = (
            f"no SIMD features enabled for {arch} {valid_quant} {valid_op}; "
            "falling back to scalar"
        )
    else:
        gap_reason = None

    tile = _estimate_gemm_tile(
        selected_isa=selected_isa,
        quant=valid_quant,
        l2_kib_per_core=topo["l2_kib_per_core"],
        l3_mib=topo["l3_mib"],
        p_cores=topo["p_cores"],
    )

    return {
        "schema": SCHEMA,
        "arch": arch,
        "quant": valid_quant,
        "op": valid_op,
        "selected_isa": selected_isa,
        "target_isa": target_isa,
        "kernel_name": _kernel_symbol(arch, valid_quant, valid_op, selected_isa, kernel_kind),
        "kernel_kind": kernel_kind,
        "packed_gemm_supported": packed_gemm_supported,
        "relative_throughput": round(sel_tput, 3),
        "has_coverage_gap": has_coverage_gap,
        "is_scalar_fallback": is_scalar_fallback,
        "missing_isas": missing_isas,
        "potential_speedup": potential_speedup,
        "gap_reason": gap_reason,
        "tile": tile,
    }


def _select_numa_policy(
    *,
    numa_nodes: int,
    workload: str,
    batch_tokens: int,
    dram_bw_gbps: float,
) -> Tuple[str, Optional[list[str]]]:
    if numa_nodes <= 1:
        return "disabled", None
    if workload == "decode" and batch_tokens < 8 and dram_bw_gbps >= 200.0:
        return "isolate", ["numactl", "--cpunodebind=0", "--membind=0"]
    if workload in ("prefill", "encoder") and batch_tokens >= 64:
        return "numactl", ["numactl", "--interleave=all"]
    return "distribute", None


def _estimate_speedup_vs_nproc(
    *,
    p_cores: int,
    e_cores: int,
    smt_threads: int,
    numa_nodes: int,
    workload: str,
    threads_decode: int,
    threads_batch: int,
    numa_policy: str,
) -> float:
    naive_nproc = p_cores * smt_threads + e_cores
    is_latency = workload in ("decode", "moe_offload", "mixed")

    if is_latency:
        planned_t = threads_decode
        barrier_alpha = _BARRIER_ALPHA_DECODE
        naive_cost = 1.0 + barrier_alpha * (naive_nproc - 1)
        planned_cost = 1.0 + barrier_alpha * (planned_t - 1)
        if e_cores > 0:
            # Barrier-synchronized decode waits on the slowest E-core straggler.
            naive_cost *= 1.0 / _E_CORE_REL_SPEED
        if smt_threads > 1:
            naive_cost *= 1.0 / _SMT_CONTENTION_FACTOR
        if numa_nodes > 1 and numa_policy != "disabled":
            remote_frac = (numa_nodes - 1.0) / float(numa_nodes)
            naive_cost *= 1.0 + _NUMA_REMOTE_PENALTY * remote_frac
    else:
        planned_t = threads_batch
        barrier_alpha = _BARRIER_ALPHA_BATCH
        naive_eff = p_cores * (1.0 + (smt_threads - 1) * 0.12) + e_cores * _E_CORE_REL_SPEED
        if smt_threads > 1:
            naive_eff *= _SMT_CONTENTION_FACTOR / (1.0 + (smt_threads - 1) * 0.12) * 1.15
        planned_eff = p_cores + (max(0, planned_t - p_cores) * _E_CORE_REL_SPEED)
        naive_cost = (1.0 + barrier_alpha * (naive_nproc - 1)) / max(1e-6, naive_eff)
        planned_cost = (1.0 + barrier_alpha * (planned_t - 1)) / max(1e-6, planned_eff)
        if numa_nodes > 1 and numa_policy != "disabled":
            remote_frac = (numa_nodes - 1.0) / float(numa_nodes)
            naive_cost *= 1.0 + (_NUMA_REMOTE_PENALTY * 0.6) * remote_frac

    return round(max(1.0, naive_cost / max(1e-9, planned_cost)), 3)


def plan_cpu_threadpool(
    topology: Mapping[str, Any],
    *,
    workload: str = "moe_offload",
    batch_tokens: int = 1,
) -> dict[str, Any]:
    """Compute P-core-pinned thread counts and NUMA policy.

    Latency-bound decode and MoE-offload threads (``-t``) are always pinned
    strictly to physical P-cores, never oversubscribing SMT siblings or
    scheduling E-core stragglers.
    """
    raw = _strict_mapping(topology, "topology", _TOPOLOGY_ALLOWED_KEYS)
    topo = _validate_topology_fields(raw, require_all=True)
    valid_workload = _validate_workload(workload)
    valid_batch = _strict_int(batch_tokens, "batch_tokens", min_value=1)

    p_cores = topo["p_cores"]
    e_cores = topo["e_cores"]
    smt_threads = topo["smt_threads"]
    numa_nodes = topo["numa_nodes"]
    dram_bw_gbps = topo["dram_bw_gbps"]

    naive_nproc = p_cores * smt_threads + e_cores
    threads_decode = p_cores

    # Never oversubscribe SMT siblings. Include E-cores only for compute-heavy
    # batch execution (prefill/encoder, or large-batch mixed/moe_offload).
    use_ecores_batch = e_cores > 0 and (
        valid_workload in ("prefill", "encoder")
        or (valid_workload in ("mixed", "moe_offload") and valid_batch >= 64)
    )
    threads_batch = p_cores + (e_cores if use_ecores_batch else 0)

    numa_policy, numactl_prefix = _select_numa_policy(
        numa_nodes=numa_nodes,
        workload=valid_workload,
        batch_tokens=valid_batch,
        dram_bw_gbps=dram_bw_gbps,
    )

    if numa_policy == "isolate":
        threads_decode_active = max(1, p_cores // numa_nodes)
        threads_per_numa_node = threads_decode_active
    else:
        threads_decode_active = threads_decode
        threads_per_numa_node = max(1, threads_decode // numa_nodes)

    cli_flags = ["-t", str(threads_decode_active), "-tb", str(threads_batch)]
    if numa_policy != "disabled":
        cli_flags.extend(["--numa", numa_policy])

    speedup = _estimate_speedup_vs_nproc(
        p_cores=p_cores,
        e_cores=e_cores,
        smt_threads=smt_threads,
        numa_nodes=numa_nodes,
        workload=valid_workload,
        threads_decode=threads_decode_active,
        threads_batch=threads_batch,
        numa_policy=numa_policy,
    )

    rationale_parts = [
        f"pin -t={threads_decode_active} strictly to physical P-cores (no SMT, no E-core stragglers)",
        f"set -tb={threads_batch} ({'P+E cores' if use_ecores_batch else 'P-cores only'})",
    ]
    if numa_policy != "disabled":
        rationale_parts.append(f"multi-NUMA ({numa_nodes} nodes) -> --numa {numa_policy}")
    else:
        rationale_parts.append("single-NUMA host -> NUMA disabled")

    return {
        "schema": SCHEMA,
        "workload": valid_workload,
        "batch_tokens": valid_batch,
        "naive_nproc": naive_nproc,
        "threads_decode": threads_decode_active,
        "threads_batch": threads_batch,
        "p_core_pinned": True,
        "uses_smt_decode": False,
        "uses_smt_batch": False,
        "uses_ecores_decode": False,
        "uses_ecores_batch": use_ecores_batch,
        "numa_nodes": numa_nodes,
        "numa_policy": numa_policy,
        "threads_per_numa_node": threads_per_numa_node,
        "numactl_prefix": numactl_prefix,
        "cli_flags": cli_flags,
        "predicted_speedup_vs_nproc": speedup,
        "dram_bw_gbps": dram_bw_gbps,
        "rationale": "; ".join(rationale_parts),
    }


def plan_cpu_backend(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build a complete KE-11 plan from a validated JSON spec dictionary."""
    raw = _strict_mapping(spec, "spec", _SPEC_ALLOWED_KEYS)
    if "schema" in raw:
        schema = _strict_str(raw["schema"], "schema")
        if schema != SCHEMA:
            raise CpuVecPlannerError(f"unsupported schema {schema!r}; expected {SCHEMA!r}")

    if "topology" not in raw:
        raise CpuVecPlannerError("spec missing required field 'topology'")
    topology = _strict_mapping(raw["topology"], "topology", _TOPOLOGY_ALLOWED_KEYS)

    if "cpu_caps" in raw:
        cpu_caps = _strict_mapping(raw["cpu_caps"], "cpu_caps", _TOPOLOGY_ALLOWED_KEYS)
    elif "arch" in topology and "features" in topology:
        cpu_caps = topology
    else:
        raise CpuVecPlannerError("spec requires 'cpu_caps' or arch+features in 'topology'")

    op = _validate_op(raw["op"]) if "op" in raw else "mul_mat_vec"
    workload = _validate_workload(raw["workload"]) if "workload" in raw else "moe_offload"
    batch_tokens = _strict_int(raw["batch_tokens"], "batch_tokens", min_value=1) if "batch_tokens" in raw else 1

    if "quant" in raw and "quants" in raw:
        raise CpuVecPlannerError("specify only one of 'quant' or 'quants', not both")
    if "quant" in raw:
        quants: Sequence[str] = (_validate_quant(raw["quant"]),)
    elif "quants" in raw:
        q_raw = raw["quants"]
        if not isinstance(q_raw, (list, tuple)) or not q_raw:
            raise CpuVecPlannerError("quants must be a non-empty list of quant names")
        quants = tuple(_validate_quant(item) for item in q_raw)
    else:
        quants = SUPPORTED_QUANTS

    # Propagate topology cache sizing if cpu_caps omitted it.
    merged_caps: dict[str, Any] = dict(topology)
    merged_caps.update(cpu_caps)

    quant_plans = [
        select_cpu_quant_kernel(merged_caps, q, op=op)
        for q in quants
    ]
    coverage_gaps = [p for p in quant_plans if p["has_coverage_gap"]]
    threadpool_plan = plan_cpu_threadpool(
        topology,
        workload=workload,
        batch_tokens=batch_tokens,
    )

    return {
        "schema": SCHEMA,
        "op": op,
        "workload": workload,
        "batch_tokens": batch_tokens,
        "quant_plans": quant_plans,
        "coverage_gap_count": len(coverage_gaps),
        "coverage_gaps": [
            {
                "quant": p["quant"],
                "selected_isa": p["selected_isa"],
                "target_isa": p["target_isa"],
                "missing_isas": p["missing_isas"],
                "potential_speedup": p["potential_speedup"],
                "gap_reason": p["gap_reason"],
            }
            for p in coverage_gaps
        ],
        "threadpool_plan": threadpool_plan,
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
        with path.open("rb") as fh:
            raw_bytes = fh.read(_MAX_SPEC_BYTES + 1)
    if len(raw_bytes) > _MAX_SPEC_BYTES:
        raise CpuVecPlannerError(f"spec exceeds {_MAX_SPEC_BYTES} byte limit")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CpuVecPlannerError(f"spec must be valid UTF-8: {exc}") from exc
    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise CpuVecPlannerError(f"invalid JSON spec: {exc}") from exc
    return _strict_mapping(data, "spec")


def _format_human(plan: Mapping[str, Any]) -> str:
    tp = plan["threadpool_plan"]
    lines = [
        f"KE-11 CPU Vectorization & NUMA Plan ({plan['schema']})",
        f"workload={tp['workload']} batch_tokens={tp['batch_tokens']} "
        f"naive_nproc={tp['naive_nproc']} -t={tp['threads_decode']} "
        f"-tb={tp['threads_batch']} numa={tp['numa_policy']} "
        f"speedup={tp['predicted_speedup_vs_nproc']}x",
        f"cli_flags={' '.join(tp['cli_flags'])}",
        f"quants_checked={len(plan['quant_plans'])} coverage_gaps={plan['coverage_gap_count']}",
    ]
    for qp in plan["quant_plans"]:
        tile = qp["tile"]
        gap_tag = f" GAP({','.join(qp['missing_isas']) or 'scalar'} {qp['potential_speedup']}x)" if qp["has_coverage_gap"] else ""
        lines.append(
            f"  {qp['quant']}: {qp['selected_isa']} ({qp['kernel_kind']}) "
            f"tile=({tile['mc']},{tile['nc']},{tile['kc']}){gap_tag}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="KE-11 CPU backend vectorization and NUMA threadpool planner"
    )
    parser.add_argument("--spec", required=True, help="Path to JSON spec file, or '-' for stdin")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON output")
    args = parser.parse_args(argv)

    try:
        spec = _load_spec_json(args.spec)
        plan = plan_cpu_backend(spec)
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False))
        else:
            print(_format_human(plan))
        return 0
    except (CpuVecPlannerError, OverflowError, ValueError, TypeError, KeyError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
