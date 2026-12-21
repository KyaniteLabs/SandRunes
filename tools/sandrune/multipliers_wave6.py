#!/usr/bin/env python3
"""Wave 6 unified executable harness for remaining SandRunes compute multipliers.

Covers 20 executable IDs directly here and registers the 3 companion modules:
  - tools/sandrune/asahi_udmabuf_probe.py (TP-07, TP-09)
  - tools/sandrune/engram_quant_bench.py  (MO-07)

All 23 IDs are registered in MULTIPLIER_REGISTRY with explicit honest
classification:
  - SILICON_VERIFIED
  - RUNTIME_WIRED
  - EXECUTABLE_TOOL
  - HW_KERNEL_GATED

Stdlib-only Python. Fail-closed validation. Zero fabricated speedups.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import heapq
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from asahi_udmabuf_probe import probe_host as _probe_asahi_host  # noqa: E402
from engram_quant_bench import (  # noqa: E402
    build_synthetic_engram_table as _build_engram_table,
    quantize_and_measure_table as _bench_engram_table,
)
from moe_capacity_flow import solve_moe_min_cost_flow  # noqa: E402

VALID_CLASSIFICATIONS = (
    "SILICON_VERIFIED",
    "RUNTIME_WIRED",
    "EXECUTABLE_TOOL",
    "HW_KERNEL_GATED",
)

EXPECTED_WAVE6_IDS = (
    # Companion probes / benches (3)
    "TP-07",
    "TP-09",
    "MO-07",
    # Speculative (4)
    "SP-06",
    "SP-10",
    "SP-11",
    "SP-12",
    # KV & Allocator (4)
    "KV-06",
    "KV-09",
    "KV-10",
    "KV-12",
    # MoE & Hybrid (3)
    "MO-06",
    "MO-09",
    "MO-10",
    # Quant & Vocab (2)
    "QT-08",
    "QT-09",
    # Kernel & Bare-Metal (7)
    "KE-04",
    "KE-07",
    "KE-08",
    "KE-09",
    "KE-10",
    "KE-12",
    "TP-11",
)


class MultiplierError(ValueError):
    """Fail-closed validation or execution error for Wave 6 multipliers."""


@dataclass(frozen=True)
class MultiplierEntry:
    id: str
    family: str
    title: str
    classification: str
    module: str
    runner: str
    evidence_basis: str


MULTIPLIER_REGISTRY: dict[str, MultiplierEntry] = {
    "TP-07": MultiplierEntry(
        id="TP-07",
        family="TP",
        title="Zero-copy external memory (Plan B: CONFIG_UDMABUF + dma-buf)",
        classification="HW_KERNEL_GATED",
        module="tools/sandrune/asahi_udmabuf_probe.py",
        runner="probe_host",
        evidence_basis="Live /dev/udmabuf + /proc/config.gz + vulkaninfo probe; blocked on kernel userptr/udmabuf.",
    ),
    "TP-09": MultiplierEntry(
        id="TP-09",
        family="TP",
        title="OS memory and cache hints (16 KiB Asahi pages, THP, memory priority)",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/asahi_udmabuf_probe.py",
        runner="probe_host",
        evidence_basis="Live page-size, THP sysfs, and VK_EXT_memory_priority advisory probe.",
    ),
    "MO-07": MultiplierEntry(
        id="MO-07",
        family="MO",
        title="Engram loader acceleration (.keng Q8_0 / Q4_sym quant & batch bench)",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/engram_quant_bench.py",
        runner="quantize_and_measure_table",
        evidence_basis="Exact KengPreambleV1 parser + Q8_0/Q4_sym block quantizers + live lookup micro-bench.",
    ),
    "SP-06": MultiplierEntry(
        id="SP-06",
        family="SP",
        title="Batched multi-slot speculative verify bucket planner",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="plan_batched_verify_buckets",
        evidence_basis="Deterministic draft-length bucketing minimizing padding waste and straggler delta.",
    ),
    "SP-10": MultiplierEntry(
        id="SP-10",
        family="SP",
        title="Copy-on-write KV rollback watermark verifier",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="verify_cow_kv_rollback",
        evidence_basis="Refcounted CoW block-table rollback verifier with leak and fingerprint invariants.",
    ),
    "SP-11": MultiplierEntry(
        id="SP-11",
        family="SP",
        title="Draft-aware ubatch and graph replay autotuner",
        classification="RUNTIME_WIRED",
        module="tools/sandrune/multipliers_wave6.py",
        runner="autotune_draft_ubatch",
        evidence_basis="Wires existing --spec-draft-n-ubatch llama-bench sweep; dry_plan when binary absent.",
    ),
    "SP-12": MultiplierEntry(
        id="SP-12",
        family="SP",
        title="GPU-resident verification sampling eligibility checker",
        classification="RUNTIME_WIRED",
        module="tools/sandrune/multipliers_wave6.py",
        runner="check_gpu_verify_sampling_eligibility",
        evidence_basis="Audits common/arg.cpp --spec-draft-backend-sampling and sampler chain eligibility.",
    ),
    "KV-06": MultiplierEntry(
        id="KV-06",
        family="KV",
        title="Paged KV host/NVMe swap budget & LRU eviction simulator",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="simulate_paged_kv_swap",
        evidence_basis="3-tier LRU paged KV cache simulator with disjointness and capacity invariants.",
    ),
    "KV-09": MultiplierEntry(
        id="KV-09",
        family="KV",
        title="FlashAttention quantized-KV coverage matrix & autotune probe",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="audit_flash_attn_coverage",
        evidence_basis="Parses vulkan-shaders-gen.cpp FlashAttention variants; optional test-backend-ops runner.",
    ),
    "KV-10": MultiplierEntry(
        id="KV-10",
        family="KV",
        title="All-quant KV dequant-transpose coverage auditor",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="audit_dequant_transpose_coverage",
        evidence_basis="Parses vulkan-shaders-gen.cpp and dequant_transpose.comp for exact covered vs missing KV types.",
    ),
    "KV-12": MultiplierEntry(
        id="KV-12",
        family="KV",
        title="Shared target/draft buffer-reuse memory estimator",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="estimate_shared_buffer_reuse",
        evidence_basis="Exact aligned peak memory model for shared compute buffers, in-place norms, and scratch arenas.",
    ),
    "MO-06": MultiplierEntry(
        id="MO-06",
        family="MO",
        title="Routing load-balance capacity-flow solver & schedule tuner",
        classification="RUNTIME_WIRED",
        module="tools/sandrune/multipliers_wave6.py",
        runner="tune_moe_load_balance",
        evidence_basis="Uses tools/sandrune/moe_capacity_flow.py dual-certified solver; emits MINICPM5_LAYER_K_SCHEDULE and repulsion beta.",
    ),
    "MO-09": MultiplierEntry(
        id="MO-09",
        family="MO",
        title="GDN recurrent-state chunk-size & SRAM tuner",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="tune_gdn_chunk_size",
        evidence_basis="Analytical SRAM/WY-FLOP/tail scorer aligned with gdn_chunk_oracle.py chunk-16.",
    ),
    "MO-10": MultiplierEntry(
        id="MO-10",
        family="MO",
        title="SSM/Mamba2 conv+scan kernel coverage auditor",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="audit_ssm_kernel_coverage",
        evidence_basis="Scans vulkan-shaders-gen.cpp for ssm_conv/ssm_scan/gated_delta_net; optional test-backend-ops runner.",
    ),
    "QT-08": MultiplierEntry(
        id="QT-08",
        family="QT",
        title="Quantized aux-op (GET_ROWS, ARGSORT, CPY) coverage auditor",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="audit_quant_aux_ops",
        evidence_basis="Scans vulkan-shaders-gen.cpp for get_rows/argsort/topk_argsort/cpy; optional test-backend-ops runner.",
    ),
    "QT-09": MultiplierEntry(
        id="QT-09",
        family="QT",
        title="Lossless rare-token vocab remapping (d2t/t2d) builder & verifier",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="build_lossless_d2t_vocab_map",
        evidence_basis="Builds exact d2t/t2d maps with required-token preservation and round-trip verification.",
    ),
    "KE-04": MultiplierEntry(
        id="KE-04",
        family="KE",
        title="Graph-concurrency overlap & sync2 barrier analyzer",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="analyze_graph_concurrency",
        evidence_basis="Exact DAG critical-path, parallel-level, and minimal barrier-scope analyzer.",
    ),
    "KE-07": MultiplierEntry(
        id="KE-07",
        family="KE",
        title="Shader specialization & compiler flag auditor",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="audit_shader_spec_and_flags",
        evidence_basis="Scans ggml-vulkan.cpp and vulkan-shaders-gen.cpp for specialization constants and compiler flags.",
    ),
    "KE-08": MultiplierEntry(
        id="KE-08",
        family="KE",
        title="Redundant-copy/view/dequant graph pass analyzer",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="analyze_redundant_graph_ops",
        evidence_basis="Deterministic dead-node, duplicate-DEQUANT, redundant-CPY, and in-place fusion analyzer.",
    ),
    "KE-09": MultiplierEntry(
        id="KE-09",
        family="KE",
        title="Scratch-arena interval-packing & alias-safety checker",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="check_scratch_arena_aliasing",
        evidence_basis="Aligned interval packing with exhaustive pairwise temporal non-overlap proof.",
    ),
    "KE-10": MultiplierEntry(
        id="KE-10",
        family="KE",
        title="Host per-token overhead micro-profiler (sampling + detok)",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="profile_host_per_token_overhead",
        evidence_basis="Live perf_counter_ns breakdown of top-k sampling and detokenization latency.",
    ),
    "KE-12": MultiplierEntry(
        id="KE-12",
        family="KE",
        title="Bare-metal freestanding kernel & SIMD/GPU coverage auditor",
        classification="EXECUTABLE_TOOL",
        module="tools/sandrune/multipliers_wave6.py",
        runner="audit_baremetal_targets",
        evidence_basis="Parses baremetal/Makefile, core/quant.c, arch/, kernels/, and gpu/ directly from repo.",
    ),
    "TP-11": MultiplierEntry(
        id="TP-11",
        family="TP",
        title="AOT VkPipelineCache prewarm runner (llama-bench -p 1 -n 1)",
        classification="RUNTIME_WIRED",
        module="tools/sandrune/multipliers_wave6.py",
        runner="prewarm_pipeline_cache",
        evidence_basis="Invokes llama-bench -p 1 -n 1 with SANDRUNE_PIPELINE_CACHE and verifies resulting cache file.",
    ),
}


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MultiplierError(f"{name} must be an int, got {type(value).__name__}: {value!r}")
    if min_value is not None and value < min_value:
        raise MultiplierError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise MultiplierError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_pos_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MultiplierError(f"{name} must be a real number, got {value!r}")
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise MultiplierError(f"{name} must be finite and > 0, got {value!r}")
    return f


def _reject_control_chars(text: str, name: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise MultiplierError(f"{name} contains disallowed control characters")
    return text


def _align_up(size: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise MultiplierError(f"alignment must be a positive power of two, got {alignment}")
    if size < 0:
        raise MultiplierError(f"size must be >= 0, got {size}")
    return (size + alignment - 1) & ~(alignment - 1)


def _read_text_safe(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _run_test_backend_ops(
    test_bin: str | Path,
    ops: Sequence[str],
    *,
    backend: str = "Vulkan0",
    timeout_s: float = 120.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, Any]]:
    run_fn = runner or subprocess.run
    bin_str = _reject_control_chars(str(test_bin), "test_backend_ops_bin")
    results: list[dict[str, Any]] = []
    for op in ops:
        cmd = [bin_str, "test", "-b", backend, "-o", op]
        try:
            proc = run_fn(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            results.append(
                {
                    "op": op,
                    "backend": backend,
                    "returncode": proc.returncode,
                    "passed": proc.returncode == 0,
                    "stdout_tail": (proc.stdout or "")[-600:],
                    "stderr_tail": (proc.stderr or "")[-400:],
                }
            )
        except (OSError, subprocess.SubprocessError) as exc:
            results.append(
                {
                    "op": op,
                    "backend": backend,
                    "returncode": -1,
                    "passed": False,
                    "error": str(exc),
                }
            )
    return results


# ---------------------------------------------------------------------------
# Speculative: SP-06, SP-10, SP-11, SP-12
# ---------------------------------------------------------------------------

def plan_batched_verify_buckets(
    requests: Sequence[Mapping[str, Any]],
    *,
    max_batch_tokens: int = 64,
    pad_multiple: int = 8,
    max_len_delta: int = 2,
) -> dict[str, Any]:
    """SP-06: Group concurrent verify requests into aligned, bounded-delta buckets."""
    max_bt = _require_int(max_batch_tokens, "max_batch_tokens", min_value=1)
    pad_m = _require_int(pad_multiple, "pad_multiple", min_value=1)
    delta_cap = _require_int(max_len_delta, "max_len_delta", min_value=0)
    if not requests:
        return {
            "id": "SP-06",
            "classification": "EXECUTABLE_TOOL",
            "bucket_count": 0,
            "total_requests": 0,
            "total_real_tokens": 0,
            "total_padded_tokens": 0,
            "padding_efficiency": 1.0,
            "buckets": [],
        }

    norm_reqs: list[tuple[int, str, int]] = []
    seen_ids: set[str] = set()
    for idx, req in enumerate(requests):
        rid = _reject_control_chars(str(req.get("request_id", f"req-{idx}")), "request_id")
        if rid in seen_ids:
            raise MultiplierError(f"duplicate request_id: {rid}")
        seen_ids.add(rid)
        draft_len = _require_int(req.get("draft_len", 0), f"requests[{idx}].draft_len", min_value=0)
        verify_tokens = draft_len + 1  # draft tokens + 1 target bonus token
        if verify_tokens > max_bt:
            raise MultiplierError(
                f"request {rid} requires {verify_tokens} verify tokens > max_batch_tokens={max_bt}"
            )
        norm_reqs.append((verify_tokens, rid, draft_len))

    # Sort ascending by verify length so adjacent items minimize straggler delta.
    norm_reqs.sort(key=lambda item: (item[0], item[1]))
    buckets: list[dict[str, Any]] = []
    cur: list[tuple[int, str, int]] = []

    def _flush(items: list[tuple[int, str, int]]) -> None:
        if not items:
            return
        max_len = max(x[0] for x in items)
        min_len = min(x[0] for x in items)
        aligned_slot = ((max_len + pad_m - 1) // pad_m) * pad_m
        real_sum = sum(x[0] for x in items)
        padded_sum = aligned_slot * len(items)
        buckets.append(
            {
                "bucket_index": len(buckets),
                "request_ids": [x[1] for x in items],
                "verify_lens": [x[0] for x in items],
                "min_verify_len": min_len,
                "max_verify_len": max_len,
                "padded_len_per_slot": aligned_slot,
                "real_tokens": real_sum,
                "padded_tokens": padded_sum,
                "efficiency": round(real_sum / float(padded_sum), 4),
            }
        )

    for item in norm_reqs:
        if not cur:
            cur = [item]
            continue
        new_min = min(cur[0][0], item[0])
        new_max = max(cur[-1][0], item[0])
        aligned_slot = ((new_max + pad_m - 1) // pad_m) * pad_m
        new_padded_batch = aligned_slot * (len(cur) + 1)
        if (new_max - new_min) <= delta_cap and new_padded_batch <= max_bt:
            cur.append(item)
        else:
            _flush(cur)
            cur = [item]
    _flush(cur)

    total_real = sum(b["real_tokens"] for b in buckets)
    total_padded = sum(b["padded_tokens"] for b in buckets)
    return {
        "id": "SP-06",
        "classification": "EXECUTABLE_TOOL",
        "bucket_count": len(buckets),
        "total_requests": len(norm_reqs),
        "total_real_tokens": total_real,
        "total_padded_tokens": total_padded,
        "padding_efficiency": round(total_real / float(total_padded), 4) if total_padded else 1.0,
        "buckets": buckets,
    }


def verify_cow_kv_rollback(
    committed_len: int,
    draft_tokens: int,
    accepted_count: int,
    *,
    block_size: int = 16,
    policy_fingerprint: str = "f16",
) -> dict[str, Any]:
    """SP-10: Verify copy-on-write KV snapshot and rejected-suffix rollback invariants."""
    c_len = _require_int(committed_len, "committed_len", min_value=0)
    d_len = _require_int(draft_tokens, "draft_tokens", min_value=0)
    acc = _require_int(accepted_count, "accepted_count", min_value=0, max_value=d_len)
    blk_sz = _require_int(block_size, "block_size", min_value=1)
    fp = _reject_control_chars(str(policy_fingerprint), "policy_fingerprint")
    if not fp:
        raise MultiplierError("policy_fingerprint must be non-empty")

    next_blk_id = 0
    refcounts: dict[int, int] = {}
    block_payload: dict[int, list[str]] = {}

    def _alloc_block(seed_data: list[str] | None = None) -> int:
        nonlocal next_blk_id
        bid = next_blk_id
        next_blk_id += 1
        refcounts[bid] = 1
        block_payload[bid] = list(seed_data) if seed_data is not None else []
        return bid

    # Build committed prefix blocks (shared baseline snapshot).
    committed_blocks: list[int] = []
    for pos in range(c_len):
        if pos % blk_sz == 0:
            committed_blocks.append(_alloc_block())
        block_payload[committed_blocks[-1]].append(f"C{pos}")

    snapshot_blocks = list(committed_blocks)
    snapshot_payload_copy = {bid: list(block_payload[bid]) for bid in snapshot_blocks}
    snapshot_fingerprint = fp
    for bid in snapshot_blocks:
        refcounts[bid] += 1  # snapshot pin

    # Speculative write with CoW on partial trailing block.
    active_blocks = list(committed_blocks)
    cow_copies = 0
    draft_new_blocks = 0
    for i in range(d_len):
        pos = c_len + i
        if pos % blk_sz == 0:
            bid = _alloc_block()
            active_blocks.append(bid)
            draft_new_blocks += 1
        else:
            tail = active_blocks[-1]
            if refcounts[tail] > 1:
                cloned = _alloc_block(block_payload[tail])
                refcounts[tail] -= 1
                active_blocks[-1] = cloned
                cow_copies += 1
        block_payload[active_blocks[-1]].append(f"D{i}")

    # Accept prefix of length `accepted_count` and discard rejected suffix.
    final_len = c_len + acc
    keep_num_blocks = (final_len + blk_sz - 1) // blk_sz if final_len > 0 else 0
    kept_blocks = active_blocks[:keep_num_blocks]
    rejected_blocks = active_blocks[keep_num_blocks:]

    freed_blocks = 0
    for bid in rejected_blocks:
        refcounts[bid] -= 1
        if refcounts[bid] == 0:
            del refcounts[bid]
            del block_payload[bid]
            freed_blocks += 1

    # Trim partially rejected trailing block in place (no shared mutation).
    if kept_blocks:
        tail_keep = final_len % blk_sz
        if tail_keep != 0:
            block_payload[kept_blocks[-1]] = block_payload[kept_blocks[-1]][:tail_keep]

    # Verify snapshot prefix immutability & fingerprint preservation.
    prefix_intact = all(block_payload.get(bid) == snapshot_payload_copy[bid] for bid in snapshot_blocks)
    if not prefix_intact:
        raise MultiplierError("CoW invariant violation: committed snapshot block was mutated")

    # Release snapshot pin.
    for bid in snapshot_blocks:
        refcounts[bid] -= 1
        if refcounts[bid] == 0:
            del refcounts[bid]
            del block_payload[bid]
            freed_blocks += 1

    # Leak check: remaining blocks must match kept_blocks exactly.
    leaked = sorted(set(refcounts.keys()) - set(kept_blocks))
    if leaked:
        raise MultiplierError(f"CoW invariant violation: leaked blocks {leaked}")
    if any(v != 1 for v in refcounts.values()):
        raise MultiplierError(f"CoW invariant violation: unexpected refcounts {refcounts}")

    reconstructed = [tok for bid in kept_blocks for tok in block_payload[bid]]
    expected_tokens = [f"C{p}" for p in range(c_len)] + [f"D{i}" for i in range(acc)]
    if reconstructed != expected_tokens:
        raise MultiplierError("CoW invariant violation: accepted KV token sequence mismatch")

    return {
        "id": "SP-10",
        "classification": "EXECUTABLE_TOOL",
        "committed_len": c_len,
        "draft_tokens": d_len,
        "accepted_count": acc,
        "rejected_count": d_len - acc,
        "final_len": final_len,
        "block_size": blk_sz,
        "cow_copies": cow_copies,
        "draft_new_blocks": draft_new_blocks,
        "freed_blocks": freed_blocks,
        "live_blocks": len(kept_blocks),
        "leaked_blocks": 0,
        "prefix_intact": True,
        "policy_fingerprint": snapshot_fingerprint,
        "fingerprint_preserved": True,
        "verified": True,
    }


_BENCH_TPS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*t/s")


def autotune_draft_ubatch(
    *,
    llama_bench_bin: str | Path | None = None,
    model_path: str | Path | None = None,
    candidate_ubatches: Sequence[int] = (1, 2, 4, 8, 16),
    verify_lens: Sequence[int] = (4, 8, 12, 16),
    env: Mapping[str, str] | None = None,
    timeout_s: float = 120.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """SP-11: Plan or execute --spec-draft-n-ubatch sweep via llama-bench."""
    cands = [_require_int(u, "candidate_ubatch", min_value=1, max_value=4096) for u in candidate_ubatches]
    vlens = [_require_int(v, "verify_len", min_value=1, max_value=4096) for v in verify_lens]
    if not cands:
        raise MultiplierError("candidate_ubatches must be non-empty")

    # Flag odd verify lengths that risk narrow-tile/FA fallback outside aligned buckets.
    replay_templates = [
        {
            "verify_len": v,
            "recommended_ubatch": min((c for c in cands if c >= v), default=max(cands)),
            "aligned_to_4": (v % 4 == 0),
        }
        for v in vlens
    ]

    if llama_bench_bin is None or model_path is None:
        return {
            "id": "SP-11",
            "classification": "RUNTIME_WIRED",
            "status": "dry_plan",
            "measured": False,
            "best_ubatch": None,
            "replay_templates": replay_templates,
            "planned_commands": [
                ["llama-bench", "-m", "<model.gguf>", "-ub", str(u), "-p", "32", "-n", "16", "-r", "1"]
                for u in cands
            ],
            "note": "No llama-bench binary/model supplied; returning dry plan without fabricated timings.",
        }

    bin_str = _reject_control_chars(str(llama_bench_bin), "llama_bench_bin")
    mdl_str = _reject_control_chars(str(model_path), "model_path")
    run_env = dict(os.environ)
    if env:
        run_env.update(env)
    run_fn = runner or subprocess.run

    trials: list[dict[str, Any]] = []
    best_ubatch: int | None = None
    best_tps = -1.0

    for u in cands:
        cmd = [bin_str, "-m", mdl_str, "-ub", str(u), "-p", "32", "-n", "16", "-r", "1"]
        proc = run_fn(cmd, capture_output=True, text=True, env=run_env, timeout=timeout_s, check=False)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        tps: float | None = None
        if proc.returncode == 0:
            matches = _BENCH_TPS_RE.findall(combined)
            if matches:
                tps = float(matches[-1])
        trials.append(
            {
                "ubatch": u,
                "returncode": proc.returncode,
                "measured_tps": tps,
                "cmd": cmd,
            }
        )
        if tps is not None and tps > best_tps:
            best_tps = tps
            best_ubatch = u

    return {
        "id": "SP-11",
        "classification": "RUNTIME_WIRED",
        "status": "measured" if best_ubatch is not None else "failed",
        "measured": best_ubatch is not None,
        "best_ubatch": best_ubatch,
        "best_tps": best_tps if best_ubatch is not None else None,
        "trials": trials,
        "replay_templates": replay_templates,
    }


def check_gpu_verify_sampling_eligibility(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
    backend: str = "vulkan",
    sampling_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """SP-12: Audit backend-sampling flags and request eligibility without host sync."""
    arg_cpp = Path(repo_root) / "common" / "arg.cpp"
    text = _read_text_safe(arg_cpp)
    has_spec_bs = "--spec-draft-backend-sampling" in text
    has_no_spec_bs = "--no-spec-draft-backend-sampling" in text
    has_bs = "--backend-sampling" in text

    params = dict(sampling_params or {})
    blockers: list[str] = []
    backend_norm = backend.strip().lower()
    if backend_norm not in ("vulkan", "metal", "cuda", "rocm", "hip"):
        blockers.append(f"backend '{backend_norm}' lacks audited GPU verify-sampling path")
    if not (has_spec_bs and has_bs):
        blockers.append("common/arg.cpp missing --spec-draft-backend-sampling or --backend-sampling")
    if params.get("grammar") or params.get("json_schema"):
        blockers.append("grammar/json_schema constraints force host-side token masking")
    if params.get("logit_bias"):
        blockers.append("arbitrary logit_bias map requires host sync unless uploaded")
    if params.get("dry_multiplier", 0.0) and float(params["dry_multiplier"]) > 0.0:
        blockers.append("DRY repetition sampler is host-side")
    if params.get("mirostat", 0):
        blockers.append("mirostat feedback loop requires host sync")

    eligible = len(blockers) == 0
    return {
        "id": "SP-12",
        "classification": "RUNTIME_WIRED",
        "backend": backend_norm,
        "arg_cpp_present": arg_cpp.is_file(),
        "flags": {
            "backend_sampling": has_bs,
            "spec_draft_backend_sampling": has_spec_bs,
            "no_spec_draft_backend_sampling": has_no_spec_bs,
        },
        "eligible": eligible,
        "blockers": blockers,
    }


# ---------------------------------------------------------------------------
# KV & Allocator: KV-06, KV-09, KV-10, KV-12
# ---------------------------------------------------------------------------

def simulate_paged_kv_swap(
    access_sequence: Sequence[int],
    *,
    capacity_gpu_blocks: int,
    capacity_host_blocks: int,
    block_bytes: int,
    host_bw_gbps: float = 12.0,
    nvme_bw_gbps: float = 3.5,
) -> dict[str, Any]:
    """KV-06: Deterministic 3-tier LRU paged KV cache simulator (GPU -> Host -> NVMe)."""
    cap_gpu = _require_int(capacity_gpu_blocks, "capacity_gpu_blocks", min_value=1)
    cap_host = _require_int(capacity_host_blocks, "capacity_host_blocks", min_value=0)
    blk_bytes = _require_int(block_bytes, "block_bytes", min_value=1)
    h_bw = _require_pos_float(host_bw_gbps, "host_bw_gbps")
    n_bw = _require_pos_float(nvme_bw_gbps, "nvme_bw_gbps")

    gpu_lru: list[int] = []
    host_lru: list[int] = []
    nvme_set: set[int] = set()

    hits_gpu = 0
    hits_host = 0
    hits_nvme = 0
    misses_cold = 0
    evict_to_host = 0
    evict_to_nvme = 0
    bytes_host_xfer = 0
    bytes_nvme_xfer = 0
    peak_gpu = 0

    def _evict_gpu_one() -> None:
        nonlocal evict_to_host, evict_to_nvme, bytes_host_xfer, bytes_nvme_xfer
        victim = gpu_lru.pop(0)
        if cap_host > 0:
            if len(host_lru) >= cap_host:
                h_victim = host_lru.pop(0)
                nvme_set.add(h_victim)
                evict_to_nvme += 1
                bytes_nvme_xfer += blk_bytes
            host_lru.append(victim)
            evict_to_host += 1
            bytes_host_xfer += blk_bytes
        else:
            nvme_set.add(victim)
            evict_to_nvme += 1
            bytes_nvme_xfer += blk_bytes

    for raw_bid in access_sequence:
        bid = _require_int(raw_bid, "block_id", min_value=0)
        if bid in gpu_lru:
            hits_gpu += 1
            gpu_lru.remove(bid)
            gpu_lru.append(bid)
        elif bid in host_lru:
            hits_host += 1
            host_lru.remove(bid)
            bytes_host_xfer += blk_bytes
            if len(gpu_lru) >= cap_gpu:
                _evict_gpu_one()
            gpu_lru.append(bid)
        elif bid in nvme_set:
            hits_nvme += 1
            nvme_set.remove(bid)
            bytes_nvme_xfer += blk_bytes
            if len(gpu_lru) >= cap_gpu:
                _evict_gpu_one()
            gpu_lru.append(bid)
        else:
            misses_cold += 1
            if len(gpu_lru) >= cap_gpu:
                _evict_gpu_one()
            gpu_lru.append(bid)

        if len(gpu_lru) > peak_gpu:
            peak_gpu = len(gpu_lru)
        # Disjointness & capacity invariants.
        if len(gpu_lru) > cap_gpu or len(host_lru) > cap_host:
            raise MultiplierError("paged KV simulator capacity invariant violated")
        if (set(gpu_lru) & set(host_lru)) or (set(gpu_lru) & nvme_set) or (set(host_lru) & nvme_set):
            raise MultiplierError("paged KV simulator tier disjointness invariant violated")

    est_host_ms = (bytes_host_xfer / (h_bw * 1e9)) * 1e3
    est_nvme_ms = (bytes_nvme_xfer / (n_bw * 1e9)) * 1e3
    return {
        "id": "KV-06",
        "classification": "EXECUTABLE_TOOL",
        "model_kind": "analytical_simulator",
        "total_accesses": len(access_sequence),
        "hits_gpu": hits_gpu,
        "hits_host": hits_host,
        "hits_nvme": hits_nvme,
        "misses_cold": misses_cold,
        "evictions_to_host": evict_to_host,
        "evictions_to_nvme": evict_to_nvme,
        "peak_gpu_blocks": peak_gpu,
        "bytes_swapped_host": bytes_host_xfer,
        "bytes_swapped_nvme": bytes_nvme_xfer,
        "estimated_swap_ms": round(est_host_ms + est_nvme_ms, 6),
        "invariants_ok": True,
    }


def audit_flash_attn_coverage(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
    test_backend_ops_bin: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """KV-09: Audit Vulkan FlashAttention shaders and optionally run test-backend-ops."""
    shaders_dir = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
    gen_cpp = shaders_dir / "vulkan-shaders-gen.cpp"
    fa_files = sorted(p.name for p in shaders_dir.glob("flash_attn*.comp")) if shaders_dir.is_dir() else []
    gen_text = _read_text_safe(gen_cpp)

    variants = {
        "cm1": "flash_attn_cm1.comp" in gen_text,
        "cm1_flip": "flash_attn_cm1_flip.comp" in gen_text,
        "cm2": "flash_attn_cm2.comp" in gen_text,
        "decode_phase_1": "flash_attn_decode_phase_1.comp" in gen_text,
        "decode_phase_2": "flash_attn_decode_phase_2.comp" in gen_text,
        "prefill": "flash_attn_prefill.comp" in gen_text,
        "sparse_compact": "flash_attn_sparse_compact.comp" in gen_text,
        "split_k_reduce": "flash_attn_split_k_reduce.comp" in gen_text,
        "mask_opt": "flash_attn_mask_opt.comp" in gen_text,
        "kv_rows_copy": "flash_attn_kv_rows_copy.comp" in gen_text,
    }
    covered = sum(1 for v in variants.values() if v)
    out: dict[str, Any] = {
        "id": "KV-09",
        "classification": "EXECUTABLE_TOOL",
        "shader_files": fa_files,
        "variant_matrix": variants,
        "variants_covered": covered,
        "variants_total": len(variants),
    }
    if test_backend_ops_bin is not None:
        out["backend_ops_results"] = _run_test_backend_ops(
            test_backend_ops_bin, ("FLASH_ATTN_EXT",), runner=runner
        )
    return out


_DEQUANT_TRANSPOSE_TYPES_TARGET = (
    "q8_0",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "iq4_nl",
    "iq4_xs",
    "sph3_kv",
    "sph2_kv",
    "q4_K",
)


def audit_dequant_transpose_coverage(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """KV-10: Enumerate KV types with fused dequant_*_transpose Vulkan shaders."""
    gen_cpp = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "vulkan-shaders-gen.cpp"
    text = _read_text_safe(gen_cpp)

    covered: set[str] = set()
    # Pattern 1: explicit loop `for (std::string t : {"q4_0", "iq4_nl", ...})`
    m_loop = re.search(
        r'for\s*\(\s*std::string\s+t\s*:\s*\{([^}]+)\}\s*\)\s*\{[^}]*dequant_transpose\.comp',
        text,
        re.DOTALL,
    )
    if m_loop:
        for tok in re.findall(r'"([^"]+)"', m_loop.group(1)):
            covered.add(tok)
    # Pattern 2: `if (tname == "q8_0") { ... DEQUANT_TRANSPOSE ... }`
    for m_if in re.finditer(r'tname\s*==\s*"([^"]+)"\s*\)\s*\{[^;]*DEQUANT_TRANSPOSE', text, re.DOTALL):
        covered.add(m_if.group(1))

    missing = [t for t in _DEQUANT_TRANSPOSE_TYPES_TARGET if t not in covered]
    return {
        "id": "KV-10",
        "classification": "EXECUTABLE_TOOL",
        "gen_cpp_present": gen_cpp.is_file(),
        "covered_types": sorted(covered),
        "missing_types": missing,
        "coverage_ratio": round(
            sum(1 for t in _DEQUANT_TRANSPOSE_TYPES_TARGET if t in covered)
            / float(len(_DEQUANT_TRANSPOSE_TYPES_TARGET)),
            4,
        ),
    }


def estimate_shared_buffer_reuse(
    target_compute_bytes: int,
    draft_compute_bytes: int,
    *,
    rms_norm_in_place_bytes: int = 0,
    scratch_arena_shapes: Sequence[int] | None = None,
    alignment: int = 256,
) -> dict[str, Any]:
    """KV-12: Aligned peak memory comparison for shared target/draft compute buffers."""
    tgt = _require_int(target_compute_bytes, "target_compute_bytes", min_value=0)
    drf = _require_int(draft_compute_bytes, "draft_compute_bytes", min_value=0)
    rms = _require_int(rms_norm_in_place_bytes, "rms_norm_in_place_bytes", min_value=0)
    align = _require_int(alignment, "alignment", min_value=1)

    tgt_a = _align_up(tgt, align)
    drf_a = _align_up(drf, align)
    rms_a = _align_up(rms, align)

    arena_sum = 0
    arena_max = 0
    for idx, sz in enumerate(scratch_arena_shapes or ()):
        s = _align_up(_require_int(sz, f"scratch_arena_shapes[{idx}]", min_value=0), align)
        arena_sum += s
        if s > arena_max:
            arena_max = s

    separate_bytes = tgt_a + drf_a + rms_a + arena_sum
    shared_bytes = max(tgt_a, drf_a) + arena_max
    saved_bytes = separate_bytes - shared_bytes
    pct = (saved_bytes / float(separate_bytes) * 100.0) if separate_bytes > 0 else 0.0
    return {
        "id": "KV-12",
        "classification": "EXECUTABLE_TOOL",
        "model_kind": "analytical_estimator",
        "alignment_bytes": align,
        "separate_peak_bytes": separate_bytes,
        "shared_peak_bytes": shared_bytes,
        "saved_bytes": saved_bytes,
        "saved_pct": round(pct, 2),
        "target_aligned_bytes": tgt_a,
        "draft_aligned_bytes": drf_a,
        "arena_naive_sum_bytes": arena_sum,
        "arena_shared_hwm_bytes": arena_max,
    }


# ---------------------------------------------------------------------------
# MoE & Hybrid: MO-06, MO-09, MO-10
# ---------------------------------------------------------------------------

def _histogram_imbalance(counts: Sequence[int]) -> tuple[float, float]:
    """Return (max_to_mean, cv) for a non-negative integer routing histogram."""
    if not counts:
        return 1.0, 0.0
    total = sum(counts)
    if total == 0:
        return 1.0, 0.0
    mean = total / float(len(counts))
    mx = max(counts)
    var = sum((c - mean) ** 2 for c in counts) / float(len(counts))
    cv = math.sqrt(var) / mean
    return mx / mean, cv


def tune_moe_load_balance(
    layer_histograms: Sequence[Sequence[int]],
    *,
    base_k: int,
    min_k: int = 1,
    max_k: int | None = None,
    capacity_factor: float = 1.25,
    num_tokens_per_step: int = 8,
) -> dict[str, Any]:
    """MO-06: Tune MINICPM5_LAYER_K_SCHEDULE and repulsion beta via moe_capacity_flow."""
    if not layer_histograms:
        raise MultiplierError("layer_histograms must be non-empty")
    bk = _require_int(base_k, "base_k", min_value=1, max_value=1024)
    mn_k = _require_int(min_k, "min_k", min_value=1, max_value=bk)
    mx_k = _require_int(max_k if max_k is not None else bk, "max_k", min_value=bk, max_value=1024)
    cap_fac = _require_pos_float(capacity_factor, "capacity_factor")
    n_tok = _require_int(num_tokens_per_step, "num_tokens_per_step", min_value=1, max_value=64)

    k_schedule: list[int] = []
    layer_reports: list[dict[str, Any]] = []
    max_imbalance = 1.0
    all_feasible = True

    for l_idx, hist in enumerate(layer_histograms):
        if not hist:
            raise MultiplierError(f"layer_histograms[{l_idx}] must be non-empty")
        counts = [_require_int(c, f"layer_histograms[{l_idx}][{e}]", min_value=0) for e, c in enumerate(hist)]
        n_exp = len(counts)
        eff_k = min(mx_k, max(mn_k, bk))
        if eff_k > n_exp:
            eff_k = n_exp
        m2m, cv = _histogram_imbalance(counts)
        if m2m > max_imbalance:
            max_imbalance = m2m

        # Construct representative candidate scores from empirical histogram frequency.
        total = max(1, sum(counts))
        probs = [c / float(total) for c in counts]
        cap_per_exp = max(1, int(math.ceil((n_tok * eff_k / float(n_exp)) * cap_fac)))
        candidates: list[list[tuple[int, float]]] = []
        top_cands = sorted(range(n_exp), key=lambda e: (-probs[e], e))
        for t in range(n_tok):
            row = [(e, probs[e] + 1e-6 * ((e + t) % n_exp)) for e in top_cands[: min(n_exp, eff_k + 2)]]
            candidates.append(row)

        sol = solve_moe_min_cost_flow(
            num_experts=n_exp,
            capacities=[cap_per_exp] * n_exp,
            candidates=candidates,
            top_k=eff_k,
            verify=True,
        )
        if not sol.feasible:
            all_feasible = False

        # Adjust layer k downward by 1 when extreme skew makes tail stragglers expensive,
        # or upward by 1 when routing is nearly uniform and headroom exists.
        if m2m >= 2.2 and eff_k > mn_k:
            tuned_k = eff_k - 1
        elif m2m <= 1.25 and eff_k < min(mx_k, n_exp):
            tuned_k = eff_k + 1
        else:
            tuned_k = eff_k

        k_schedule.append(tuned_k)
        layer_reports.append(
            {
                "layer": l_idx,
                "num_experts": n_exp,
                "max_to_mean": round(m2m, 4),
                "cv": round(cv, 4),
                "capacity_per_expert": cap_per_exp,
                "flow_feasible": sol.feasible,
                "flow_certified": bool(sol.certificate and sol.certificate.verified),
                "dropped_slots": sol.dropped_slots,
                "tuned_k": tuned_k,
            }
        )

    # Bounded loop repulsion beta recommendation in [0.0, 100.0].
    repulsion_beta = 0.0
    if max_imbalance > 1.5:
        repulsion_beta = min(100.0, round((max_imbalance - 1.5) * 0.5, 4))

    return {
        "id": "MO-06",
        "classification": "RUNTIME_WIRED",
        "all_layers_feasible": all_feasible,
        "max_imbalance_ratio": round(max_imbalance, 4),
        "MINICPM5_LAYER_K_SCHEDULE": ",".join(str(k) for k in k_schedule),
        "MINICPM5_LOOP_REPULSION_BETA": repulsion_beta,
        "layers": layer_reports,
    }


def tune_gdn_chunk_size(
    seq_len: int,
    state_dim: int,
    *,
    candidate_chunks: Sequence[int] = (8, 16, 32, 64),
    state_dtype_bytes: int = 2,
    sram_budget_bytes: int = 32768,
) -> dict[str, Any]:
    """MO-09: Analytical GDN/KDA chunk-size scorer matching AGX 0x6f chunk-16 layout."""
    slen = _require_int(seq_len, "seq_len", min_value=1)
    sdim = _require_int(state_dim, "state_dim", min_value=8)
    sbytes = _require_int(state_dtype_bytes, "state_dtype_bytes", min_value=1, max_value=4)
    sram = _require_int(sram_budget_bytes, "sram_budget_bytes", min_value=1024)
    if not candidate_chunks:
        raise MultiplierError("candidate_chunks must be non-empty")

    scored: list[dict[str, Any]] = []
    for raw_c in candidate_chunks:
        c = _require_int(raw_c, "chunk_size", min_value=1, max_value=512)
        # Working set: chunk Q/K/V tiles + L x L triangular matrix (FP32) + state slice.
        tile_qkv_bytes = 3 * c * sdim * sbytes
        tri_bytes = c * c * 4
        working_bytes = tile_qkv_bytes + tri_bytes
        fits_sram = working_bytes <= sram
        n_chunks = (slen + c - 1) // c
        padded_tokens = n_chunks * c
        tail_efficiency = slen / float(padded_tokens)
        # State I/O amortized over chunk length C; WY solve cost scales with C^2.
        state_io_per_tok = (2.0 * sdim * sdim * sbytes) / float(c)
        agx_8x8_aligned = (c % 8 == 0) and (c <= 16 or c % 16 == 0)
        # Deterministic composite rank key (lower is better; infeasible SRAM pushed last).
        score = state_io_per_tok / max(0.1, tail_efficiency) + (0.0 if agx_8x8_aligned else 512.0)
        scored.append(
            {
                "chunk_size": c,
                "working_set_bytes": working_bytes,
                "fits_sram": fits_sram,
                "num_chunks": n_chunks,
                "tail_efficiency": round(tail_efficiency, 4),
                "state_io_bytes_per_token": round(state_io_per_tok, 2),
                "agx_8x8_aligned": agx_8x8_aligned,
                "rank_score": round(score, 2),
            }
        )

    scored.sort(key=lambda item: (0 if item["fits_sram"] else 1, item["rank_score"]))
    winner = scored[0]["chunk_size"] if scored[0]["fits_sram"] else None
    state_bytes_f32 = sdim * sdim * 4
    state_bytes_cur = sdim * sdim * sbytes
    return {
        "id": "MO-09",
        "classification": "EXECUTABLE_TOOL",
        "model_kind": "analytical_tuner",
        "seq_len": slen,
        "state_dim": sdim,
        "sram_budget_bytes": sram,
        "state_dtype_bytes": sbytes,
        "state_compression_vs_f32": round(state_bytes_f32 / float(state_bytes_cur), 4),
        "recommended_chunk_size": winner,
        "candidates": scored,
    }


def audit_ssm_kernel_coverage(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
    test_backend_ops_bin: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """MO-10: Audit Vulkan SSM/Mamba2/GDN kernels and optionally run test-backend-ops."""
    shaders_dir = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
    gen_cpp = shaders_dir / "vulkan-shaders-gen.cpp"
    vk_cpp = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
    gen_text = _read_text_safe(gen_cpp)
    vk_text = _read_text_safe(vk_cpp)

    ssm_files = sorted(
        p.name for p in shaders_dir.glob("*.comp")
        if p.name.startswith("ssm_") or p.name.startswith("gated_delta_net")
    ) if shaders_dir.is_dir() else []

    features = {
        "ssm_conv_f32": "ssm_conv_f32" in gen_text,
        "ssm_conv_state_f32": "ssm_conv_state_f32" in gen_text,
        "ssm_conv_silu_fusion": "ssm_conv_silu" in vk_text or "ssm_conv_silu" in gen_text,
        "ssm_scan_f32": "ssm_scan_f32" in gen_text,
        "ssm_scan_subgroup_f32": "ssm_scan_subgroup_f32" in gen_text,
        "ssm_scan_prefill_f32": "ssm_scan_prefill_f32" in gen_text,
        "ssm_scan_cm2": "ssm_scan_cm2.comp" in gen_text,
        "gated_delta_net_f32": "gated_delta_net_f32" in gen_text,
        "gated_delta_net_cm": "gated_delta_net_cm.comp" in gen_text,
        "gated_delta_net_cm2": "gated_delta_net_cm2.comp" in gen_text,
        "gated_delta_net_prologue": "gated_delta_net_prologue.comp" in gen_text,
    }
    out: dict[str, Any] = {
        "id": "MO-10",
        "classification": "EXECUTABLE_TOOL",
        "shader_files": ssm_files,
        "features": features,
        "features_present": sum(1 for v in features.values() if v),
        "features_total": len(features),
    }
    if test_backend_ops_bin is not None:
        out["backend_ops_results"] = _run_test_backend_ops(
            test_backend_ops_bin, ("SSM_CONV", "SSM_SCAN"), runner=runner
        )
    return out


# ---------------------------------------------------------------------------
# Quant & Vocab: QT-08, QT-09
# ---------------------------------------------------------------------------

def audit_quant_aux_ops(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
    test_backend_ops_bin: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """QT-08: Audit Vulkan GET_ROWS, ARGSORT, TOPK_ARGSORT, and CPY aux-op coverage."""
    shaders_dir = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
    gen_cpp = shaders_dir / "vulkan-shaders-gen.cpp"
    gen_text = _read_text_safe(gen_cpp)

    sb_get_rows = sorted(set(re.findall(r'"(get_rows_[a-z0-9_]+)"', gen_text)))
    aux_flags = {
        "get_rows_quant_comp": (shaders_dir / "get_rows_quant.comp").is_file(),
        "get_rows_i32": "get_rows_i32" in gen_text,
        "argsort_comp": (shaders_dir / "argsort.comp").is_file(),
        "argsort_large_comp": (shaders_dir / "argsort_large.comp").is_file(),
        "topk_argsort_comp": (shaders_dir / "topk_argsort.comp").is_file(),
        "cpy_comp": (shaders_dir / "copy.comp").is_file() or (shaders_dir / "cpy.comp").is_file(),
    }
    out: dict[str, Any] = {
        "id": "QT-08",
        "classification": "EXECUTABLE_TOOL",
        "aux_shaders": aux_flags,
        "explicit_get_rows_variants": sb_get_rows,
        "explicit_get_rows_count": len(sb_get_rows),
    }
    if test_backend_ops_bin is not None:
        out["backend_ops_results"] = _run_test_backend_ops(
            test_backend_ops_bin, ("GET_ROWS", "ARGSORT", "CPY"), runner=runner
        )
    return out


def build_lossless_d2t_vocab_map(
    token_counts: Mapping[int, int] | Sequence[int],
    vocab_size: int,
    *,
    active_ids: Sequence[int] | None = None,
    min_count: int = 1,
    hidden_dim: int = 4096,
    dtype_bytes: int = 2,
) -> dict[str, Any]:
    """QT-09: Build lossless compact d2t/t2d rare-token vocabulary remap."""
    vsize = _require_int(vocab_size, "vocab_size", min_value=1)
    mc = _require_int(min_count, "min_count", min_value=0)
    hdim = _require_int(hidden_dim, "hidden_dim", min_value=1)
    dbytes = _require_int(dtype_bytes, "dtype_bytes", min_value=1)

    counts: dict[int, int] = {}
    if isinstance(token_counts, Mapping):
        for k, v in token_counts.items():
            tid = _require_int(k, "token_id", min_value=0, max_value=vsize - 1)
            cnt = _require_int(v, f"token_counts[{tid}]", min_value=0)
            counts[tid] = cnt
    elif isinstance(token_counts, (str, bytes, bytearray)) or not isinstance(token_counts, Sequence):
        raise MultiplierError("token_counts must be a mapping or sequence of ints")
    else:
        if len(token_counts) > vsize:
            raise MultiplierError(f"token_counts length {len(token_counts)} exceeds vocab_size {vsize}")
        for tid, v in enumerate(token_counts):
            counts[tid] = _require_int(v, f"token_counts[{tid}]", min_value=0)

    required: set[int] = set()
    for raw_id in (active_ids or ()):
        required.add(_require_int(raw_id, "active_id", min_value=0, max_value=vsize - 1))

    kept: set[int] = set(required)
    for tid, cnt in counts.items():
        if cnt >= mc:
            kept.add(tid)

    if not kept:
        raise MultiplierError("d2t vocab map would be empty; lower min_count or provide active_ids")

    # Sort descending by count, tie-break ascending by token id for determinism.
    d2t = sorted(kept, key=lambda tid: (-counts.get(tid, 0), tid))
    t2d = [-1] * vsize
    for compact_idx, orig_id in enumerate(d2t):
        t2d[orig_id] = compact_idx

    full_bytes = vsize * hdim * dbytes
    compact_bytes = len(d2t) * hdim * dbytes
    saved_bytes = full_bytes - compact_bytes
    return {
        "id": "QT-09",
        "classification": "EXECUTABLE_TOOL",
        "vocab_size": vsize,
        "compact_vocab_size": len(d2t),
        "pruned_tokens": vsize - len(d2t),
        "d2t": d2t,
        "t2d": t2d,
        "full_head_bytes": full_bytes,
        "compact_head_bytes": compact_bytes,
        "saved_head_bytes": saved_bytes,
        "compression_ratio": round(full_bytes / float(compact_bytes), 4),
    }


def verify_d2t_roundtrip(mapping: Mapping[str, Any], tokens: Sequence[int]) -> dict[str, Any]:
    """QT-09: Verify exact lossless encode/decode round-trip over a token sequence."""
    d2t = mapping["d2t"]
    t2d = mapping["t2d"]
    vsize = int(mapping["vocab_size"])
    if len(t2d) != vsize:
        raise MultiplierError("t2d length does not match vocab_size")
    if len(set(d2t)) != len(d2t):
        raise MultiplierError("d2t contains duplicate original token IDs")

    for idx, tok in enumerate(tokens):
        tid = _require_int(tok, f"tokens[{idx}]", min_value=0, max_value=vsize - 1)
        compact = t2d[tid]
        if compact < 0 or compact >= len(d2t):
            raise MultiplierError(f"lossless violation: token {tid} at index {idx} is unmapped (pruned)")
        restored = d2t[compact]
        if restored != tid:
            raise MultiplierError(f"round-trip mismatch at index {idx}: {tid} -> {compact} -> {restored}")

    return {
        "verified": True,
        "checked_tokens": len(tokens),
        "compact_vocab_size": len(d2t),
    }


# ---------------------------------------------------------------------------
# Kernel & Bare-Metal: KE-04, KE-07, KE-08, KE-09, KE-10, KE-12, TP-11
# ---------------------------------------------------------------------------

def analyze_graph_concurrency(nodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """KE-04: Topological level scheduling, critical-path, and sync2 barrier analysis."""
    if not nodes:
        return {
            "id": "KE-04",
            "classification": "EXECUTABLE_TOOL",
            "node_count": 0,
            "serial_cost_us": 0.0,
            "critical_path_us": 0.0,
            "theoretical_overlap_ratio": 1.0,
            "parallel_levels": [],
            "independent_pairs": [],
            "global_barriers_before": 0,
            "scoped_edges_after": 0,
        }

    by_id: dict[str, Mapping[str, Any]] = {}
    costs: dict[str, float] = {}
    deps: dict[str, list[str]] = {}
    adj: dict[str, list[str]] = {}
    indeg: dict[str, int] = {}

    for idx, node in enumerate(nodes):
        nid = _reject_control_chars(str(node.get("id", "")), f"nodes[{idx}].id")
        if not nid:
            raise MultiplierError(f"nodes[{idx}].id must be non-empty")
        if nid in by_id:
            raise MultiplierError(f"duplicate graph node id: {nid}")
        by_id[nid] = node
        costs[nid] = _require_pos_float(node.get("cost_us", 1.0), f"nodes[{nid}].cost_us")
        deps[nid] = [str(d) for d in node.get("deps", ())]
        adj[nid] = []
        indeg[nid] = 0

    for nid, dlist in deps.items():
        for d in dlist:
            if d not in by_id:
                raise MultiplierError(f"node '{nid}' depends on unknown node '{d}'")
            adj[d].append(nid)
            indeg[nid] += 1

    q: deque[str] = deque(sorted(nid for nid, deg in indeg.items() if deg == 0))
    order: list[str] = []
    earliest_start: dict[str, float] = {nid: 0.0 for nid in by_id}
    level: dict[str, int] = {nid: 0 for nid in by_id}

    while q:
        u = q.popleft()
        order.append(u)
        u_end = earliest_start[u] + costs[u]
        for v in adj[u]:
            if u_end > earliest_start[v]:
                earliest_start[v] = u_end
            if level[u] + 1 > level[v]:
                level[v] = level[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) != len(by_id):
        raise MultiplierError("graph contains a cycle; topological scheduling refused")

    levels_map: dict[int, list[str]] = {}
    for nid in order:
        levels_map.setdefault(level[nid], []).append(nid)
    parallel_levels = [sorted(levels_map[k]) for k in sorted(levels_map)]
    independent_pairs = [
        {"level": lv_idx, "nodes": grp}
        for lv_idx, grp in enumerate(parallel_levels)
        if len(grp) > 1
    ]
    serial_cost = sum(costs.values())
    critical_path = max(earliest_start[nid] + costs[nid] for nid in by_id)
    scoped_edges = sum(len(dlist) for dlist in deps.values())
    return {
        "id": "KE-04",
        "classification": "EXECUTABLE_TOOL",
        "node_count": len(by_id),
        "serial_cost_us": round(serial_cost, 3),
        "critical_path_us": round(critical_path, 3),
        "theoretical_overlap_ratio": round(serial_cost / critical_path, 4),
        "parallel_levels": parallel_levels,
        "independent_pairs": independent_pairs,
        "global_barriers_before": max(0, len(by_id) - 1),
        "scoped_edges_after": scoped_edges,
    }


def audit_shader_spec_and_flags(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """KE-07: Audit specialization constants, compiler flags, and push descriptors in Vulkan backend."""
    vk_cpp = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
    gen_cpp = Path(repo_root) / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "vulkan-shaders-gen.cpp"
    vk_text = _read_text_safe(vk_cpp)
    gen_text = _read_text_safe(gen_cpp)

    spec_const_calls = len(re.findall(r"ggml_vk_create_pipeline\s*\(", vk_text))
    glsl_spec_ids = len(re.findall(r"constant_id\s*=", gen_text))
    push_desc_refs = len(re.findall(r"VK_KHR_push_descriptor|push_descriptor", vk_text))
    robust_buf_refs = len(re.findall(r"robustBufferAccess", vk_text))
    opt_flags = sorted(set(re.findall(r"(-O[0-3s]|--target-env=[^\s\"',]+)", gen_text)))

    return {
        "id": "KE-07",
        "classification": "EXECUTABLE_TOOL",
        "vk_cpp_present": vk_cpp.is_file(),
        "gen_cpp_present": gen_cpp.is_file(),
        "pipeline_creation_callsites": spec_const_calls,
        "glsl_constant_id_refs_in_gen": glsl_spec_ids,
        "push_descriptor_refs": push_desc_refs,
        "robust_buffer_access_refs": robust_buf_refs,
        "detected_compiler_flags": opt_flags,
    }


def analyze_redundant_graph_ops(
    nodes: Sequence[Mapping[str, Any]],
    outputs: Sequence[str],
) -> dict[str, Any]:
    """KE-08: Detect dead nodes, duplicate DEQUANTs, redundant CPY chains, and in-place ops."""
    if not nodes:
        return {
            "id": "KE-08",
            "classification": "EXECUTABLE_TOOL",
            "input_nodes": 0,
            "dead_nodes": [],
            "duplicate_dequants": [],
            "redundant_copies": [],
            "inplace_candidates": [],
            "estimated_eliminated_nodes": 0,
        }

    by_id: dict[str, Mapping[str, Any]] = {}
    consumers: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        nid = _reject_control_chars(str(n.get("id", "")), f"nodes[{idx}].id")
        if not nid or nid in by_id:
            raise MultiplierError(f"invalid or duplicate node id: {nid!r}")
        by_id[nid] = n
        consumers[nid] = 0

    for nid, n in by_id.items():
        for src in n.get("inputs", ()):
            src_s = str(src)
            if src_s in consumers:
                consumers[src_s] += 1

    # Reachability backward from outputs.
    live: set[str] = set()
    stack = [str(o) for o in outputs]
    for o in stack:
        if o not in by_id:
            raise MultiplierError(f"output node '{o}' not found in graph")
    while stack:
        cur = stack.pop()
        if cur in live:
            continue
        live.add(cur)
        for src in by_id[cur].get("inputs", ()):
            s = str(src)
            if s in by_id and s not in live:
                stack.append(s)

    dead_nodes = sorted(set(by_id.keys()) - live)
    seen_dequant: dict[tuple[str, str], str] = {}
    dup_dequants: list[dict[str, str]] = []
    redundant_copies: list[str] = []
    inplace_candidates: list[str] = []

    for nid in sorted(live):
        n = by_id[nid]
        op = str(n.get("op", "")).upper()
        inputs = [str(x) for x in n.get("inputs", ())]
        if op == "DEQUANT" and inputs:
            key = (inputs[0], str(n.get("dst_dtype", "f16")))
            if key in seen_dequant:
                dup_dequants.append({"duplicate": nid, "reuse": seen_dequant[key]})
            else:
                seen_dequant[key] = nid
        if op in ("CPY", "CONT") and len(inputs) == 1:
            inp_node = by_id.get(inputs[0])
            if inp_node and str(inp_node.get("op", "")).upper() in ("CPY", "CONT"):
                redundant_copies.append(nid)
        if op in ("ADD", "MUL", "RMS_NORM", "SILU", "RELU") and inputs:
            primary = inputs[0]
            if primary in by_id and consumers.get(primary, 0) == 1:
                inplace_candidates.append(nid)

    eliminated = len(set(dead_nodes) | {d["duplicate"] for d in dup_dequants} | set(redundant_copies))
    return {
        "id": "KE-08",
        "classification": "EXECUTABLE_TOOL",
        "input_nodes": len(by_id),
        "dead_nodes": dead_nodes,
        "duplicate_dequants": dup_dequants,
        "redundant_copies": redundant_copies,
        "inplace_candidates": inplace_candidates,
        "estimated_eliminated_nodes": eliminated,
    }


def check_scratch_arena_aliasing(
    allocations: Sequence[Mapping[str, Any]],
    *,
    alignment: int = 256,
) -> dict[str, Any]:
    """KE-09: Aligned interval-packing scratch arena with exhaustive overlap proof."""
    align = _require_int(alignment, "alignment", min_value=1)
    if not allocations:
        return {
            "id": "KE-09",
            "classification": "EXECUTABLE_TOOL",
            "allocation_count": 0,
            "naive_sum_bytes": 0,
            "arena_peak_bytes": 0,
            "saved_bytes": 0,
            "placements": [],
            "overlap_proof_checked_pairs": 0,
            "alias_safe": True,
        }

    items: list[tuple[int, int, int, str]] = []
    seen_names: set[str] = set()
    for idx, alloc in enumerate(allocations):
        name = _reject_control_chars(str(alloc.get("name", f"t{idx}")), f"allocations[{idx}].name")
        if name in seen_names:
            raise MultiplierError(f"duplicate allocation name: {name}")
        seen_names.add(name)
        start = _require_int(alloc.get("start_step"), f"allocations[{name}].start_step", min_value=0)
        end = _require_int(alloc.get("end_step"), f"allocations[{name}].end_step", min_value=start)
        size = _align_up(_require_int(alloc.get("size_bytes"), f"allocations[{name}].size_bytes", min_value=1), align)
        items.append((start, end, size, name))

    # Greedy lifetime interval packing sorted by (start, -size, name).
    items.sort(key=lambda x: (x[0], -x[2], x[3]))
    active: list[tuple[int, int, int, str]] = []  # (end, offset, size, name) via min-heap on end
    free_blocks: list[tuple[int, int]] = []  # (offset, size)
    placements: dict[str, tuple[int, int, int, int]] = {}
    peak = 0

    for start, end, size, name in items:
        # Expire allocations that ended strictly before `start`.
        while active and active[0][0] < start:
            _e, f_off, f_sz, _fn = heapq.heappop(active)
            free_blocks.append((f_off, f_sz))
        # Coalesce adjacent free blocks.
        if free_blocks:
            free_blocks.sort()
            merged: list[tuple[int, int]] = [free_blocks[0]]
            for off, sz in free_blocks[1:]:
                p_off, p_sz = merged[-1]
                if p_off + p_sz == off:
                    merged[-1] = (p_off, p_sz + sz)
                else:
                    merged.append((off, sz))
            free_blocks = merged

        chosen_idx = -1
        for i, (f_off, f_sz) in enumerate(free_blocks):
            if f_sz >= size:
                chosen_idx = i
                break
        if chosen_idx >= 0:
            off, f_sz = free_blocks.pop(chosen_idx)
            if f_sz > size:
                free_blocks.append((off + size, f_sz - size))
        else:
            off = _align_up(peak, align)

        if off + size > peak:
            peak = off + size
        placements[name] = (off, size, start, end)
        heapq.heappush(active, (end, off, size, name))

    # Exhaustive pairwise temporal-overlap vs spatial-overlap proof.
    names = sorted(placements.keys())
    checked_pairs = 0
    for i in range(len(names)):
        off_a, sz_a, s_a, e_a = placements[names[i]]
        for j in range(i + 1, len(names)):
            off_b, sz_b, s_b, e_b = placements[names[j]]
            time_overlap = (s_a <= e_b) and (s_b <= e_a)
            checked_pairs += 1
            if time_overlap:
                space_overlap = (off_a < off_b + sz_b) and (off_b < off_a + sz_a)
                if space_overlap:
                    raise MultiplierError(
                        f"scratch arena aliasing bug: '{names[i]}' and '{names[j]}' overlap in time and space"
                    )

    naive_sum = sum(x[2] for x in items)
    return {
        "id": "KE-09",
        "classification": "EXECUTABLE_TOOL",
        "allocation_count": len(items),
        "alignment_bytes": align,
        "naive_sum_bytes": naive_sum,
        "arena_peak_bytes": peak,
        "saved_bytes": naive_sum - peak,
        "saved_pct": round(((naive_sum - peak) / float(naive_sum)) * 100.0, 2) if naive_sum else 0.0,
        "placements": [
            {"name": n, "offset": placements[n][0], "size_bytes": placements[n][1], "start_step": placements[n][2], "end_step": placements[n][3]}
            for n in names
        ],
        "overlap_proof_checked_pairs": checked_pairs,
        "alias_safe": True,
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def profile_host_per_token_overhead(
    *,
    iters: int = 200,
    vocab_size: int = 512,
    top_k: int = 16,
    seed: int = 11,
) -> dict[str, Any]:
    """KE-10: Live perf_counter_ns breakdown of host sampling + detokenization."""
    n_it = _require_int(iters, "iters", min_value=5, max_value=20000)
    vsize = _require_int(vocab_size, "vocab_size", min_value=16, max_value=16384)
    k = _require_int(top_k, "top_k", min_value=1, max_value=vsize)

    rng = random.Random(seed)
    logits = [rng.gauss(0.0, 2.0) for _ in range(vsize)]
    pieces = [f"tok{i}" for i in range(vsize)]

    sample_us: list[float] = []
    detok_us: list[float] = []
    total_us: list[float] = []
    last_text = ""

    for _ in range(n_it):
        t0 = time.perf_counter_ns()
        # Top-k + temperature softmax selection.
        top_pairs = heapq.nlargest(k, enumerate(logits), key=lambda x: x[1])
        mx = top_pairs[0][1]
        exps = [math.exp(val - mx) for _, val in top_pairs]
        z = sum(exps)
        pick = rng.random() * z
        acc = 0.0
        tok_id = top_pairs[0][0]
        for (tid, _), w in zip(top_pairs, exps):
            acc += w
            if acc >= pick:
                tok_id = tid
                break
        t1 = time.perf_counter_ns()
        last_text = pieces[tok_id].encode("utf-8").decode("utf-8")
        t2 = time.perf_counter_ns()

        s_u = max(0.001, (t1 - t0) / 1e3)
        d_u = max(0.001, (t2 - t1) / 1e3)
        sample_us.append(s_u)
        detok_us.append(d_u)
        total_us.append(s_u + d_u)

    if not last_text:
        raise MultiplierError("detokenization produced empty piece")

    sample_us.sort()
    detok_us.sort()
    total_us.sort()
    mean_tot = sum(total_us) / float(len(total_us))
    # Reference budget: 30 t/s == 33,333.3 us/token.
    share_30tps = (mean_tot / (1e6 / 30.0)) * 100.0
    return {
        "id": "KE-10",
        "classification": "EXECUTABLE_TOOL",
        "measurement_note": "Live pure-Python host sampling+detok micro-profile.",
        "iters": n_it,
        "vocab_size": vsize,
        "top_k": k,
        "sampling_p50_us": round(_percentile(sample_us, 50.0), 3),
        "sampling_p95_us": round(_percentile(sample_us, 95.0), 3),
        "detok_p50_us": round(_percentile(detok_us, 50.0), 3),
        "total_mean_us": round(mean_tot, 3),
        "total_p50_us": round(_percentile(total_us, 50.0), 3),
        "total_p95_us": round(_percentile(total_us, 95.0), 3),
        "total_p99_us": round(_percentile(total_us, 99.0), 3),
        "host_share_of_30tps_pct": round(share_30tps, 4),
    }


_BAREMETAL_DESIRED_QUANTS = (
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q1_0",
    "tq1_0",
    "tq2_0",
    "q2_K",
    "q3_K",
    "q4_K",
    "q5_K",
    "q6_K",
    "iq4_nl",
)


def audit_baremetal_targets(
    *,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """KE-12: Audit baremetal/ freestanding CPU quants, SIMD arches, and GPU drivers."""
    bm_root = Path(repo_root) / "baremetal"
    quant_c = bm_root / "core" / "quant.c"
    makefile = bm_root / "Makefile"
    q_text = _read_text_safe(quant_c)
    mk_text = _read_text_safe(makefile)

    covered_quants: list[str] = []
    missing_quants: list[str] = []
    for qt in _BAREMETAL_DESIRED_QUANTS:
        pat = rf"bm_(?:dot|dequant|quantize_row)_{re.escape(qt)}(?:_|\b)"
        if re.search(pat, q_text):
            covered_quants.append(qt)
        else:
            missing_quants.append(qt)

    simd_files = sorted(str(p.relative_to(bm_root)) for p in bm_root.glob("**/*.c") if "avx" in p.name or "neon" in p.name or "sve" in p.name) if bm_root.is_dir() else []
    gpu_files = sorted(str(p.relative_to(bm_root)) for p in (bm_root / "gpu").glob("*.c")) if (bm_root / "gpu").is_dir() else []
    arches = sorted(p.name for p in (bm_root / "arch").iterdir() if p.is_dir()) if (bm_root / "arch").is_dir() else []

    return {
        "id": "KE-12",
        "classification": "EXECUTABLE_TOOL",
        "baremetal_present": bm_root.is_dir(),
        "makefile_present": makefile.is_file(),
        "supports_steamdeck_target": "BM_TARGET=steamdeck" in mk_text or "steamdeck" in mk_text,
        "arches": arches,
        "simd_files": simd_files,
        "gpu_driver_files": gpu_files,
        "covered_quants": covered_quants,
        "missing_quants": missing_quants,
        "quant_coverage_ratio": round(len(covered_quants) / float(len(_BAREMETAL_DESIRED_QUANTS)), 4),
    }


def prewarm_pipeline_cache(
    llama_bench_bin: str | Path,
    model_path: str | Path,
    *,
    cache_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 120.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """TP-11: Execute AOT VkPipelineCache prewarm via llama-bench -p 1 -n 1."""
    bin_str = _reject_control_chars(str(llama_bench_bin), "llama_bench_bin")
    mdl_str = _reject_control_chars(str(model_path), "model_path")
    if not bin_str or not mdl_str:
        raise MultiplierError("llama_bench_bin and model_path must be non-empty")

    if cache_path is None:
        xdg = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        target_cache = Path(xdg) / "sandrune" / "vk_pipeline_cache_prewarm.bin"
    else:
        target_cache = Path(_reject_control_chars(str(cache_path), "cache_path"))

    if target_cache.is_symlink():
        raise MultiplierError(f"refusing symlink cache path: {target_cache}")
    target_cache.parent.mkdir(parents=True, exist_ok=True)

    run_env = dict(os.environ)
    if env:
        run_env.update(env)
    run_env["SANDRUNE_PIPELINE_CACHE"] = str(target_cache)

    cmd = [bin_str, "-m", mdl_str, "-p", "1", "-n", "1", "-r", "1"]
    run_fn = runner or subprocess.run
    t0 = time.perf_counter_ns()
    proc = run_fn(cmd, capture_output=True, text=True, env=run_env, timeout=timeout_s, check=False)
    elapsed_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)

    if proc.returncode != 0:
        raise MultiplierError(
            f"TP-11 prewarm failed (exit {proc.returncode}): {(proc.stderr or proc.stdout or '')[:300]}"
        )

    cache_exists = target_cache.is_file() and not target_cache.is_symlink()
    cache_bytes = target_cache.stat().st_size if cache_exists else 0
    return {
        "id": "TP-11",
        "classification": "RUNTIME_WIRED",
        "cmd": cmd,
        "cache_path": str(target_cache),
        "cache_exists": cache_exists,
        "cache_bytes": cache_bytes,
        "elapsed_ms": elapsed_ms,
        "returncode": proc.returncode,
    }


def verify_registry_mece() -> dict[str, Any]:
    """Verify MULTIPLIER_REGISTRY covers all 23 Wave 6 IDs with zero gaps or extras."""
    reg_keys = set(MULTIPLIER_REGISTRY.keys())
    exp_keys = set(EXPECTED_WAVE6_IDS)
    missing = sorted(exp_keys - reg_keys)
    extra = sorted(reg_keys - exp_keys)
    bad_cls = [
        eid for eid, entry in MULTIPLIER_REGISTRY.items()
        if entry.classification not in VALID_CLASSIFICATIONS
    ]
    return {
        "total_registered": len(reg_keys),
        "expected": len(exp_keys),
        "missing": missing,
        "extra": extra,
        "invalid_classifications": bad_cls,
        "mece_ok": (not missing and not extra and not bad_cls and len(EXPECTED_WAVE6_IDS) == 23),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 6 unified executable harness for 23 remaining SandRunes compute multipliers."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all 23 registered Wave 6 multipliers.")
    p_list.add_argument("--json", action="store_true")

    p_audit = sub.add_parser("audit-repo", help="Run all repo-grounded static audits (SP-12, KV-09, KV-10, MO-10, QT-08, KE-07, KE-12).")
    p_audit.add_argument("--repo-root", type=Path, default=_DEFAULT_REPO_ROOT)
    p_audit.add_argument("--json", action="store_true")

    p_tp07 = sub.add_parser("tp07-tp09", help="Run live TP-07/TP-09 udmabuf + page-size + Vulkan probe.")
    p_tp07.add_argument("--json", action="store_true")

    p_mo07 = sub.add_parser("mo07", help="Run MO-07 Engram Q8_0/Q4_sym bench.")
    p_mo07.add_argument("--rows", type=int, default=64)
    p_mo07.add_argument("--dim", type=int, default=64)
    p_mo07.add_argument("--batches", type=int, default=10)
    p_mo07.add_argument("--json", action="store_true")

    p_ke10 = sub.add_parser("ke10", help="Run KE-10 live host per-token overhead profiler.")
    p_ke10.add_argument("--iters", type=int, default=200)
    p_ke10.add_argument("--json", action="store_true")

    p_tp11 = sub.add_parser("tp11", help="Run TP-11 AOT VkPipelineCache prewarm via llama-bench -p 1 -n 1.")
    p_tp11.add_argument("--llama-bench", required=True)
    p_tp11.add_argument("--model", required=True)
    p_tp11.add_argument("--cache-path", default=None)
    p_tp11.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.command == "list":
        payload = {
            "mece": verify_registry_mece(),
            "entries": [asdict(MULTIPLIER_REGISTRY[k]) for k in EXPECTED_WAVE6_IDS],
        }
    elif args.command == "audit-repo":
        root = args.repo_root
        payload = {
            "SP-12": check_gpu_verify_sampling_eligibility(repo_root=root),
            "KV-09": audit_flash_attn_coverage(repo_root=root),
            "KV-10": audit_dequant_transpose_coverage(repo_root=root),
            "MO-10": audit_ssm_kernel_coverage(repo_root=root),
            "QT-08": audit_quant_aux_ops(repo_root=root),
            "KE-07": audit_shader_spec_and_flags(repo_root=root),
            "KE-12": audit_baremetal_targets(repo_root=root),
        }
    elif args.command == "tp07-tp09":
        payload = _probe_asahi_host()
    elif args.command == "mo07":
        table = _build_engram_table(args.rows, args.dim)
        payload = _bench_engram_table(table, num_batches=args.batches)
    elif args.command == "ke10":
        payload = profile_host_per_token_overhead(iters=args.iters)
    elif args.command == "tp11":
        payload = prewarm_pipeline_cache(args.llama_bench, args.model, cache_path=args.cache_path)
    else:
        raise MultiplierError(f"unknown command: {args.command}")

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
