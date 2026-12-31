#!/usr/bin/env python3
"""Shared Backend Planning Probe, Model Graph Analyzer, and Execution Trace Differ.

Closes Astra B6 and M5 by modeling Vulkan submission-batching, fusion
eligibility (matching ggml_vk_can_fuse_loop_ctrl_tanh contiguity checks), and
scoped source-level invariant verification against real ggml-vulkan.cpp
assignments, critical sections, and submission loops.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any

SCHEMA = "sandrune.ratchet.planning_probe.v1"


@dataclass(frozen=True)
class DeviceCapabilityProfile:
    device_id: str
    vendor: str
    arch: str
    coopmat: bool
    integer_dot_product: bool
    subgroup_size: int
    shmem_limit_bytes: int
    shmem_2wg_bytes: int
    max_regs_no_spill: int
    bw_gbs: float
    compute_tflops: float
    min_split_gflops: float = 16.0
    gdn_cache_fusion_opt_in: bool = False


FROZEN_PROFILES: dict[str, DeviceCapabilityProfile] = {
    "m1pro_hk_0x6f": DeviceCapabilityProfile(
        device_id="m1pro_hk_0x6f", vendor="apple", arch="agx_g13s",
        coopmat=True, integer_dot_product=False, subgroup_size=32,
        shmem_limit_bytes=32768, shmem_2wg_bytes=16384, max_regs_no_spill=128,
        bw_gbs=166.9, compute_tflops=2.70,
    ),
    "m4_metal": DeviceCapabilityProfile(
        device_id="m4_metal", vendor="apple", arch="apple9",
        coopmat=True, integer_dot_product=False, subgroup_size=32,
        shmem_limit_bytes=32768, shmem_2wg_bytes=16384, max_regs_no_spill=128,
        bw_gbs=120.0, compute_tflops=4.20,
    ),
    "steamdeck_rdna2": DeviceCapabilityProfile(
        device_id="steamdeck_rdna2", vendor="amd", arch="rdna2_vangogh",
        coopmat=False, integer_dot_product=True, subgroup_size=64,
        shmem_limit_bytes=65536, shmem_2wg_bytes=32768, max_regs_no_spill=128,
        bw_gbs=84.1, compute_tflops=2.51,
    ),
    "rtx2060_maxq": DeviceCapabilityProfile(
        device_id="rtx2060_maxq", vendor="nvidia", arch="turing_sm75",
        coopmat=True, integer_dot_product=True, subgroup_size=32,
        shmem_limit_bytes=49152, shmem_2wg_bytes=24576, max_regs_no_spill=128,
        bw_gbs=247.12, compute_tflops=11.86,
    ),
    "intel_gen9": DeviceCapabilityProfile(
        device_id="intel_gen9", vendor="intel", arch="gen9_gt2",
        coopmat=False, integer_dot_product=False, subgroup_size=16,
        shmem_limit_bytes=32768, shmem_2wg_bytes=16384, max_regs_no_spill=128,
        bw_gbs=32.0, compute_tflops=0.288,
    ),
}


@dataclass(frozen=True)
class GraphNodeDesc:
    op: str
    m: int = 1
    n: int = 1
    k: int = 1
    quant: str = "f16"
    strided: bool = False
    fused_label: str = ""
    explicit_flops: int | None = None


def estimate_vk_node_flops(node: GraphNodeDesc, *, include_gdn_flops: bool = False) -> int:
    """Mirror ggml_vk_get_node_flops() submission accounting (including the GDN regression guard)."""
    op = node.op.upper()
    if node.explicit_flops is not None:
        return max(0, int(node.explicit_flops))
    if op in ("MUL_MAT", "MUL_MAT_ID"):
        return 2 * max(1, node.m) * max(1, node.n) * max(1, node.k)
    if op == "FLASH_ATTN_EXT":
        return 4 * max(1, node.m) * max(1, node.n) * max(1, node.k)
    if op == "GATED_DELTA_NET":
        # Historical regression: counting GDN in ggml_vk_get_node_flops() inflated submits 10 -> 908.
        return (64 * max(1, node.m) * max(1, node.n) * max(1, node.k)) if include_gdn_flops else 0
    return 0


def simulate_vulkan_submission_plan(
    nodes: list[GraphNodeDesc],
    profile: DeviceCapabilityProfile,
    *,
    initial_flops_per_submit: int = 2_000_000_000,
    include_gdn_flops: bool = False,
    enable_gdn_cache_fusion: bool = False,
    allow_strided_loop_ctrl_tanh: bool = False,
) -> dict[str, Any]:
    """Replay the Vulkan submission-batching and fusion planner against a graph descriptor.

    Matches ggml_vk_can_fuse_loop_ctrl_tanh() at ggml-vulkan.cpp:27347:
    non-contiguous strided tensors are NOT fused into LOOP_CTRL_TANH unless
    explicitly enabled (`allow_strided_loop_ctrl_tanh=True`).
    """
    flops_per_submit = max(0, int(initial_flops_per_submit))
    submit_count = 0
    batch_flops = 0
    submitted_nodes = 0
    total_flops = 0
    cont_copies = 0
    fused_counts: dict[str, int] = {}

    def _flush() -> None:
        nonlocal batch_flops, submit_count, flops_per_submit, submitted_nodes
        batch_flops = 0
        if submit_count < 3:
            flops_per_submit *= 2
        submit_count += 1
        submitted_nodes = 0

    for node in nodes:
        nf = estimate_vk_node_flops(node, include_gdn_flops=include_gdn_flops)
        total_flops += nf
        if flops_per_submit != 0 and submitted_nodes > 0 and batch_flops + nf >= flops_per_submit:
            _flush()
        batch_flops += nf
        submitted_nodes += 1

        op = node.op.upper()
        if op == "CONT":
            cont_copies += 1
        if node.fused_label == "LOOP_CTRL_TANH":
            if node.strided and not allow_strided_loop_ctrl_tanh:
                # Non-contiguous view rejected by ggml_is_contiguous(t) -> falls back to CONT / unfused.
                cont_copies += 1
            else:
                fused_counts["LOOP_CTRL_TANH"] = fused_counts.get("LOOP_CTRL_TANH", 0) + 1
        elif node.fused_label:
            fused_counts[node.fused_label] = fused_counts.get(node.fused_label, 0) + 1
        if op == "GATED_DELTA_NET" and enable_gdn_cache_fusion:
            fused_counts["GDN_CACHE"] = fused_counts.get("GDN_CACHE", 0) + 1

    if submitted_nodes > 0:
        _flush()

    return {
        "schema": SCHEMA,
        "device_id": profile.device_id,
        "n_nodes": len(nodes),
        "total_flops": total_flops,
        "submit_count": submit_count,
        "cont_copy_count": cont_copies,
        "fused_counts": fused_counts,
        "gdn_cache_fusion_enabled": bool(enable_gdn_cache_fusion),
    }


def _strip_cpp_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def inspect_vulkan_source_text(src: str, *, source_path: str = "<memory>") -> dict[str, Any]:
    """Scoped static verification of critical ggml-vulkan.cpp invariants."""
    clean = _strip_cpp_comments(src)
    violations: list[str] = []

    # 1a. GDN must not be inside ggml_vk_get_node_flops().
    m_flops = re.search(r"uint64_t\s+ggml_vk_get_node_flops\s*\([^)]*\)\s*\{(.{1,4000}?)\n\}", clean, re.DOTALL)
    if not m_flops:
        violations.append("ggml_vk_get_node_flops function body not found")
    elif "GGML_OP_GATED_DELTA_NET" in m_flops.group(1):
        violations.append("GGML_OP_GATED_DELTA_NET present inside ggml_vk_get_node_flops (908-submit regression)")

    # 1b. Submission loop call site must not add GDN FLOPs directly into node_flops / batch_flops.
    m_sub = re.search(
        r"auto\s+node_flops\s*=\s*ggml_vk_get_node_flops\s*\([^)]*\)\s*;(.{0,900}?)batch_flops\s*\+=\s*node_flops",
        clean,
        re.DOTALL,
    )
    if not m_sub:
        violations.append("submission-loop node_flops accounting block not found")
    elif "GGML_OP_GATED_DELTA_NET" in m_sub.group(1):
        violations.append("GGML_OP_GATED_DELTA_NET added directly at submission accounting site")

    # 2. GDN cache fusion assignment must remain env-gated opt-in (never forced true).
    m_gdn_env = re.search(
        r'const\s+char\s*\*\s*(\w+)\s*=\s*getenv\s*\(\s*"GGML_VK_ENABLE_FUSE_GDN_CACHE"\s*\)\s*;\s*'
        r"device->enable_gdn_cache_fusion\s*=\s*([^;]+);",
        clean,
        re.DOTALL,
    )
    if not m_gdn_env:
        violations.append("device->enable_gdn_cache_fusion is not assigned directly from getenv(\"GGML_VK_ENABLE_FUSE_GDN_CACHE\")")
    else:
        env_var, rhs = m_gdn_env.group(1), m_gdn_env.group(2)
        if env_var not in rhs or re.search(r"\btrue\b", rhs):
            violations.append(f"device->enable_gdn_cache_fusion appears forced on: {rhs.strip()}")
    # Also ensure no secondary assignment forces enable_gdn_cache_fusion = true anywhere else.
    if re.search(r"enable_gdn_cache_fusion\s*=\s*true\b", clean):
        violations.append("unconditional enable_gdn_cache_fusion = true assignment detected")

    # 3a. createComputePipeline must execute inside a lock_guard on pipeline_cache_mutex.
    m_pipe_create = re.search(
        r"try\s*\{([^}]{0,600}?createComputePipeline\s*\(\s*device->pipeline_cache[^}]{0,400}?)\}",
        clean,
        re.DOTALL,
    )
    if not m_pipe_create:
        violations.append("createComputePipeline(device->pipeline_cache, ...) block not found")
    else:
        blk = m_pipe_create.group(1)
        lock_pos = blk.find("pipeline_cache_mutex")
        create_pos = blk.find("createComputePipeline")
        if lock_pos < 0 or lock_pos > create_pos or "lock_guard" not in blk[:create_pos]:
            violations.append("createComputePipeline is not guarded by std::lock_guard(device->pipeline_cache_mutex)")

    # 3b. Pipeline cache save function must lock pipeline_cache_mutex, atomically rename, then update saved_gen.
    m_save = re.search(
        r"std::lock_guard<std::mutex>\s+\w+\s*\(\s*dev->pipeline_cache_mutex\s*\)\s*;(.{1,9000}?)dev->pipeline_cache_saved_gen\s*=\s*gen\s*;",
        clean,
        re.DOTALL,
    )
    if not m_save:
        violations.append("pipeline cache save critical section (lock -> rename -> pipeline_cache_saved_gen = gen) missing")
    else:
        save_body = m_save.group(1)
        if "std::filesystem::rename(tmp_path, dev->pipeline_cache_path" not in save_body:
            violations.append("POSIX atomic std::filesystem::rename(tmp_path, dev->pipeline_cache_path, ...) missing from save path")

    # 4. Mobile/PowerVR GATED_DELTA_NET device-support guard must remain defined and enforced
    #    at both GDN pipeline creation and ggml_vk_supports_op(GGML_OP_GATED_DELTA_NET).
    if not re.search(r"bool\s+ggml_vk_gated_delta_net_device_supported\s*\(", clean):
        violations.append("ggml_vk_gated_delta_net_device_supported definition missing")
    if "for (uint32_t si = 0; ggml_vk_gated_delta_net_device_supported(device)" not in clean:
        violations.append("GDN pipeline creation loop is not gated by ggml_vk_gated_delta_net_device_supported(device)")
    if not re.search(
        r"case\s+GGML_OP_GATED_DELTA_NET\s*:\s*\{[^}]{0,400}?if\s*\(\s*!\s*ggml_vk_gated_delta_net_device_supported\s*\(\s*device\s*\)\s*\)",
        clean,
        re.DOTALL,
    ):
        violations.append("GGML_OP_GATED_DELTA_NET supports_op is not gated by ggml_vk_gated_delta_net_device_supported(device)")

    return {
        "ok": len(violations) == 0,
        "status": "OBSERVED",
        "source_path": source_path,
        "violations": violations,
    }


def inspect_vulkan_source_invariants(repo_root: Path) -> dict[str, Any]:
    """Static check against real ggml-vulkan.cpp invariants that caused past regressions."""
    vk_cpp = repo_root / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    if not vk_cpp.is_file():
        return {"ok": False, "status": "MISSING_SOURCE", "violations": ["ggml-vulkan.cpp not found"]}
    src = vk_cpp.read_text(encoding="utf-8", errors="ignore")
    return inspect_vulkan_source_text(src, source_path=str(vk_cpp))


def diff_execution_traces(baseline: dict[str, Any], candidate: dict[str, Any], *, max_submit_ratio: float = 1.15) -> dict[str, Any]:
    """Compare two real or planned execution traces and fail closed on submit/copy/fusion cliffs."""
    if isinstance(max_submit_ratio, bool) or not isinstance(max_submit_ratio, (int, float)) or not math.isfinite(float(max_submit_ratio)) or float(max_submit_ratio) < 1.0:
        raise ValueError(f"max_submit_ratio must be finite >= 1.0, got {max_submit_ratio!r}")

    errors: list[str] = []
    b_sub = int(baseline.get("submit_count", 0))
    c_sub = int(candidate.get("submit_count", 0))
    if b_sub <= 0 or c_sub <= 0:
        errors.append(f"invalid submit_count baseline={b_sub} candidate={c_sub}")
    elif c_sub > b_sub * float(max_submit_ratio) + 1e-12:
        errors.append(
            f"submit_count regression: baseline={b_sub} -> candidate={c_sub} "
            f"(ratio={c_sub / b_sub:.2f}x > {max_submit_ratio:.2f}x)"
        )

    b_cont = int(baseline.get("cont_copy_count", 0))
    c_cont = int(candidate.get("cont_copy_count", 0))
    if c_cont > b_cont:
        errors.append(f"materialized CONT copy regression: baseline={b_cont} -> candidate={c_cont}")

    b_fused = baseline.get("fused_counts") or {}
    c_fused = candidate.get("fused_counts") or {}
    for k, bv in b_fused.items():
        cv = int(c_fused.get(k, 0))
        if cv < int(bv):
            errors.append(f"fusion count drop for {k}: baseline={bv} -> candidate={cv}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "submit_ratio": (c_sub / b_sub) if b_sub > 0 else float("nan"),
        "cont_delta": c_cont - b_cont,
    }


def build_canonical_topology(arch: str, *, n_tokens: int = 512) -> list[GraphNodeDesc]:
    """Construct canonical architecture graph descriptors for planning-probe replay."""
    if arch == "hybrid_gdn":
        nodes: list[GraphNodeDesc] = []
        for _ in range(36):
            nodes.append(GraphNodeDesc("MUL_MAT", 4096, n_tokens, 4096, "q4_K"))
            nodes.append(GraphNodeDesc("GATED_DELTA_NET", 4096, n_tokens, 4096, "f32", explicit_flops=None))
            nodes.append(GraphNodeDesc("MUL_MAT", 11008, n_tokens, 4096, "q4_K"))
        return nodes
    if arch == "loop_inkling2":
        # Contiguous F32 offset views are eligible for ggml_vk_can_fuse_loop_ctrl_tanh();
        # non-contiguous strided views are rejected at ggml-vulkan.cpp:27347.
        return [
            GraphNodeDesc("MUL_MAT_ID", 2048, n_tokens, 2048, "q2_0", strided=False, fused_label="LOOP_CTRL_TANH")
            for _ in range(24)
        ]
    if arch == "loop_inkling2_strided":
        return [
            GraphNodeDesc("MUL_MAT_ID", 2048, n_tokens, 2048, "q2_0", strided=True, fused_label="LOOP_CTRL_TANH")
            for _ in range(24)
        ]
    return [
        GraphNodeDesc("MUL_MAT", 4096, n_tokens, 4096, "q8_0")
        for _ in range(32)
    ]


def serialize_profiles() -> dict[str, dict[str, Any]]:
    return {k: asdict(v) for k, v in FROZEN_PROFILES.items()}
