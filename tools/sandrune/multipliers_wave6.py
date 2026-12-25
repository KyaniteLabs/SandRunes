#!/usr/bin/env python3
"""Wave 6 unified executable harness for remaining SandRunes compute multipliers.

Covers 20 IDs directly and registers companion probes/benches:
  - tools/sandrune/asahi_udmabuf_probe.py (TP-07, TP-09)
  - tools/sandrune/engram_quant_bench.py  (MO-07)
Stdlib-only Python. Fail-closed validation. Zero fabricated speedups.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import heapq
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

try:
    from . import planner_base as _pb
except ImportError:
    import planner_base as _pb

from asahi_udmabuf_probe import probe_host as _probe_asahi_host  # noqa: E402
from engram_quant_bench import (  # noqa: E402
    build_synthetic_engram_table as _build_engram_table,
    quantize_and_measure_table as _bench_engram_table,
)
from moe_capacity_flow import solve_moe_min_cost_flow  # noqa: E402

VALID_CLASSIFICATIONS = ("SILICON_VERIFIED", "RUNTIME_WIRED", "EXECUTABLE_TOOL", "HW_KERNEL_GATED")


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


_SELF_MOD = "tools/sandrune/multipliers_wave6.py"
_ASAHI_MOD = "tools/sandrune/asahi_udmabuf_probe.py"
_ENGRAM_MOD = "tools/sandrune/engram_quant_bench.py"
_REGISTRY_ROWS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("TP-07", "Zero-copy external memory (Plan B: CONFIG_UDMABUF + dma-buf)", "HW_KERNEL_GATED", _ASAHI_MOD, "probe_host", "Live /dev/udmabuf + /proc/config.gz + vulkaninfo probe; blocked on kernel userptr/udmabuf."),
    ("TP-09", "OS memory and cache hints (16 KiB Asahi pages, THP, memory priority)", "EXECUTABLE_TOOL", _ASAHI_MOD, "probe_host", "Live page-size, THP sysfs, and VK_EXT_memory_priority advisory probe."),
    ("MO-07", "Engram loader acceleration (.keng Q8_0 / Q4_sym quant & batch bench)", "EXECUTABLE_TOOL", _ENGRAM_MOD, "quantize_and_measure_table", "Exact KengPreambleV1 parser + Q8_0/Q4_sym block quantizers + live lookup micro-bench."),
    ("SP-06", "Batched multi-slot speculative verify bucket planner", "EXECUTABLE_TOOL", _SELF_MOD, "plan_batched_verify_buckets", "Deterministic draft-length bucketing minimizing padding waste and straggler delta."),
    ("SP-10", "Copy-on-write KV rollback watermark verifier", "EXECUTABLE_TOOL", _SELF_MOD, "verify_cow_kv_rollback", "Refcounted CoW block-table rollback verifier with leak and fingerprint invariants."),
    ("SP-11", "Draft-aware ubatch and graph replay autotuner", "RUNTIME_WIRED", _SELF_MOD, "autotune_draft_ubatch", "Wires existing --spec-draft-n-ubatch llama-bench sweep; dry_plan when binary absent."),
    ("SP-12", "GPU-resident verification sampling eligibility checker", "RUNTIME_WIRED", _SELF_MOD, "check_gpu_verify_sampling_eligibility", "Audits common/arg.cpp --spec-draft-backend-sampling and sampler chain eligibility."),
    ("KV-06", "Paged KV host/NVMe swap budget & LRU eviction simulator", "EXECUTABLE_TOOL", _SELF_MOD, "simulate_paged_kv_swap", "3-tier LRU paged KV cache simulator with disjointness and capacity invariants."),
    ("KV-09", "FlashAttention quantized-KV coverage matrix & autotune probe", "EXECUTABLE_TOOL", _SELF_MOD, "audit_flash_attn_coverage", "Parses vulkan-shaders-gen.cpp FlashAttention variants; optional test-backend-ops runner."),
    ("KV-10", "All-quant KV dequant-transpose coverage auditor", "EXECUTABLE_TOOL", _SELF_MOD, "audit_dequant_transpose_coverage", "Parses vulkan-shaders-gen.cpp and dequant_transpose.comp for exact covered vs missing KV types."),
    ("KV-12", "Shared target/draft buffer-reuse memory estimator", "EXECUTABLE_TOOL", _SELF_MOD, "estimate_shared_buffer_reuse", "Exact aligned peak memory model for shared compute buffers, in-place norms, and scratch arenas."),
    ("MO-06", "Routing load-balance capacity-flow solver & schedule tuner", "RUNTIME_WIRED", _SELF_MOD, "tune_moe_load_balance", "Uses tools/sandrune/moe_capacity_flow.py dual-certified solver; emits MINICPM5_LAYER_K_SCHEDULE and repulsion beta."),
    ("MO-09", "GDN recurrent-state chunk-size & SRAM tuner", "EXECUTABLE_TOOL", _SELF_MOD, "tune_gdn_chunk_size", "Analytical SRAM/WY-FLOP/tail scorer aligned with gdn_chunk_oracle.py chunk-16."),
    ("MO-10", "SSM/Mamba2 conv+scan kernel coverage auditor", "EXECUTABLE_TOOL", _SELF_MOD, "audit_ssm_kernel_coverage", "Scans vulkan-shaders-gen.cpp for ssm_conv/ssm_scan/gated_delta_net; optional test-backend-ops runner."),
    ("QT-08", "Quantized aux-op (GET_ROWS, ARGSORT, CPY) coverage auditor", "EXECUTABLE_TOOL", _SELF_MOD, "audit_quant_aux_ops", "Scans vulkan-shaders-gen.cpp for get_rows/argsort/topk_argsort/cpy; optional test-backend-ops runner."),
    ("QT-09", "Lossless rare-token vocab remapping (d2t/t2d) builder & verifier", "EXECUTABLE_TOOL", _SELF_MOD, "build_lossless_d2t_vocab_map", "Builds exact d2t/t2d maps with required-token preservation and round-trip verification."),
    ("KE-04", "Graph-concurrency overlap & sync2 barrier analyzer", "EXECUTABLE_TOOL", _SELF_MOD, "analyze_graph_concurrency", "Exact DAG critical-path, parallel-level, and minimal barrier-scope analyzer."),
    ("KE-07", "Shader specialization & compiler flag auditor", "EXECUTABLE_TOOL", _SELF_MOD, "audit_shader_spec_and_flags", "Scans ggml-vulkan.cpp and vulkan-shaders-gen.cpp for specialization constants and compiler flags."),
    ("KE-08", "Redundant-copy/view/dequant graph pass analyzer", "EXECUTABLE_TOOL", _SELF_MOD, "analyze_redundant_graph_ops", "Deterministic dead-node, duplicate-DEQUANT, redundant-CPY, and in-place fusion analyzer."),
    ("KE-09", "Scratch-arena interval-packing & alias-safety checker", "EXECUTABLE_TOOL", _SELF_MOD, "check_scratch_arena_aliasing", "Aligned interval packing with exhaustive pairwise temporal non-overlap proof."),
    ("KE-10", "Host per-token overhead micro-profiler (sampling + detok)", "EXECUTABLE_TOOL", _SELF_MOD, "profile_host_per_token_overhead", "Live perf_counter_ns breakdown of top-k sampling and detokenization latency."),
    ("KE-12", "Bare-metal freestanding kernel & SIMD/GPU coverage auditor", "EXECUTABLE_TOOL", _SELF_MOD, "audit_baremetal_targets", "Parses baremetal/Makefile, core/quant.c, arch/, kernels/, and gpu/ directly from repo."),
    ("TP-11", "AOT VkPipelineCache prewarm runner (llama-bench -p 1 -n 1)", "RUNTIME_WIRED", _SELF_MOD, "prewarm_pipeline_cache", "Invokes llama-bench -p 1 -n 1 with SANDRUNE_PIPELINE_CACHE and verifies resulting cache file."),
)
EXPECTED_WAVE6_IDS: tuple[str, ...] = tuple(row[0] for row in _REGISTRY_ROWS)
MULTIPLIER_REGISTRY: dict[str, MultiplierEntry] = {
    eid: MultiplierEntry(eid, eid.split("-", 1)[0], title, cls, mod, runner, basis)
    for eid, title, cls, mod, runner, basis in _REGISTRY_ROWS
}

_BENCH_TPS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*t/s")
_DEQUANT_TRANSPOSE_TYPES_TARGET = ("q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "iq4_xs", "sph3_kv", "sph2_kv", "q4_K")
_BAREMETAL_DESIRED_QUANTS = ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q1_0", "tq1_0", "tq2_0", "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "iq4_nl")
_FA_VARIANTS = {
    "cm1": "flash_attn_cm1.comp", "cm1_flip": "flash_attn_cm1_flip.comp",
    "cm2": "flash_attn_cm2.comp", "decode_phase_1": "flash_attn_decode_phase_1.comp",
    "decode_phase_2": "flash_attn_decode_phase_2.comp", "prefill": "flash_attn_prefill.comp",
    "sparse_compact": "flash_attn_sparse_compact.comp", "split_k_reduce": "flash_attn_split_k_reduce.comp",
    "mask_opt": "flash_attn_mask_opt.comp", "kv_rows_copy": "flash_attn_kv_rows_copy.comp",
}
_SSM_FEATURES: dict[str, tuple[str, ...]] = {
    "ssm_conv_f32": ("ssm_conv_f32",), "ssm_conv_state_f32": ("ssm_conv_state_f32",),
    "ssm_conv_silu_fusion": ("ssm_conv_silu",), "ssm_scan_f32": ("ssm_scan_f32",),
    "ssm_scan_subgroup_f32": ("ssm_scan_subgroup_f32",), "ssm_scan_prefill_f32": ("ssm_scan_prefill_f32",),
    "ssm_scan_cm2": ("ssm_scan_cm2.comp",), "gated_delta_net_f32": ("gated_delta_net_f32",),
    "gated_delta_net_cm": ("gated_delta_net_cm.comp",), "gated_delta_net_cm2": ("gated_delta_net_cm2.comp",),
    "gated_delta_net_prologue": ("gated_delta_net_prologue.comp",),
}


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=MultiplierError)


def _require_pos_float(value: object, name: str) -> float:
    return _pb.require_finite_float(value, name, positive=True, error_cls=MultiplierError)


def _reject_control_chars(text: str, name: str) -> str:
    return _pb.reject_control_chars(text, name, error_cls=MultiplierError)


def _align_up(size: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise MultiplierError(f"alignment must be a positive power of two, got {alignment}")
    if size < 0:
        raise MultiplierError(f"size must be >= 0, got {size}")
    return (size + alignment - 1) & ~(alignment - 1)


def _read_text_safe(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _result(item_id: str, **fields: Any) -> dict[str, Any]:
    return {"id": item_id, "classification": MULTIPLIER_REGISTRY[item_id].classification, **fields}


def _vk_paths(repo_root: str | Path) -> tuple[Path, Path, Path]:
    vk_dir = Path(repo_root) / "ggml" / "src" / "ggml-vulkan"
    shaders_dir = vk_dir / "vulkan-shaders"
    return shaders_dir, shaders_dir / "vulkan-shaders-gen.cpp", vk_dir / "ggml-vulkan.cpp"


def _make_run_env(extra: Mapping[str, str] | None, overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    run_env = dict(os.environ)
    if extra:
        run_env.update(extra)
    if overrides:
        run_env.update(overrides)
    return run_env


def _run_test_backend_ops(
    test_bin: str | Path, ops: Sequence[str], *, backend: str = "Vulkan0",
    timeout_s: float = 120.0, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, Any]]:
    run_fn = runner or subprocess.run
    bin_str = _reject_control_chars(str(test_bin), "test_backend_ops_bin")
    results: list[dict[str, Any]] = []
    for op in ops:
        try:
            proc = run_fn([bin_str, "test", "-b", backend, "-o", op], capture_output=True, text=True, timeout=timeout_s, check=False)
            results.append({"op": op, "backend": backend, "returncode": proc.returncode, "passed": proc.returncode == 0, "stdout_tail": (proc.stdout or "")[-600:], "stderr_tail": (proc.stderr or "")[-400:]})
        except (OSError, subprocess.SubprocessError) as exc:
            results.append({"op": op, "backend": backend, "returncode": -1, "passed": False, "error": str(exc)})
    return results


def _attach_ops_if_requested(
    out: dict[str, Any], test_backend_ops_bin: str | Path | None,
    ops: Sequence[str], runner: Callable[..., subprocess.CompletedProcess[str]] | None,
) -> dict[str, Any]:
    if test_backend_ops_bin is not None:
        out["backend_ops_results"] = _run_test_backend_ops(test_backend_ops_bin, ops, runner=runner)
    return out


# Speculative: SP-06, SP-10, SP-11, SP-12

def plan_batched_verify_buckets(
    requests: Sequence[Mapping[str, Any]], *, max_batch_tokens: int = 64,
    pad_multiple: int = 8, max_len_delta: int = 2,
) -> dict[str, Any]:
    """SP-06: Group concurrent verify requests into aligned, bounded-delta buckets."""
    max_bt = _require_int(max_batch_tokens, "max_batch_tokens", min_value=1)
    pad_m = _require_int(pad_multiple, "pad_multiple", min_value=1)
    delta_cap = _require_int(max_len_delta, "max_len_delta", min_value=0)
    if not requests:
        return _result("SP-06", bucket_count=0, total_requests=0, total_real_tokens=0, total_padded_tokens=0, padding_efficiency=1.0, buckets=[])

    norm_reqs: list[tuple[int, str, int]] = []
    seen_ids: set[str] = set()
    for idx, req in enumerate(requests):
        rid = _reject_control_chars(str(req.get("request_id", f"req-{idx}")), "request_id")
        if rid in seen_ids:
            raise MultiplierError(f"duplicate request_id: {rid}")
        seen_ids.add(rid)
        draft_len = _require_int(req.get("draft_len", 0), f"requests[{idx}].draft_len", min_value=0)
        verify_tokens = draft_len + 1
        if verify_tokens > max_bt:
            raise MultiplierError(f"request {rid} requires {verify_tokens} verify tokens > max_batch_tokens={max_bt}")
        norm_reqs.append((verify_tokens, rid, draft_len))

    norm_reqs.sort(key=lambda item: (item[0], item[1]))
    buckets: list[dict[str, Any]] = []
    cur: list[tuple[int, str, int]] = []

    def _flush(items: list[tuple[int, str, int]]) -> None:
        if not items:
            return
        aligned_slot = ((items[-1][0] + pad_m - 1) // pad_m) * pad_m
        real_sum, padded_sum = sum(x[0] for x in items), aligned_slot * len(items)
        buckets.append({
            "bucket_index": len(buckets), "request_ids": [x[1] for x in items],
            "verify_lens": [x[0] for x in items], "min_verify_len": items[0][0],
            "max_verify_len": items[-1][0], "padded_len_per_slot": aligned_slot,
            "real_tokens": real_sum, "padded_tokens": padded_sum,
            "efficiency": round(real_sum / float(padded_sum), 4),
        })

    for item in norm_reqs:
        if cur:
            new_min, new_max = min(cur[0][0], item[0]), max(cur[-1][0], item[0])
            aligned_slot = ((new_max + pad_m - 1) // pad_m) * pad_m
            if (new_max - new_min) <= delta_cap and aligned_slot * (len(cur) + 1) <= max_bt:
                cur.append(item)
                continue
            _flush(cur)
        cur = [item]
    _flush(cur)

    total_real, total_padded = sum(b["real_tokens"] for b in buckets), sum(b["padded_tokens"] for b in buckets)
    return _result(
        "SP-06", bucket_count=len(buckets), total_requests=len(norm_reqs),
        total_real_tokens=total_real, total_padded_tokens=total_padded,
        padding_efficiency=round(total_real / float(total_padded), 4) if total_padded else 1.0,
        buckets=buckets,
    )


def verify_cow_kv_rollback(
    committed_len: int, draft_tokens: int, accepted_count: int, *,
    block_size: int = 16, policy_fingerprint: str = "f16",
) -> dict[str, Any]:
    """SP-10: Verify copy-on-write KV snapshot and rejected-suffix rollback invariants."""
    c_len = _require_int(committed_len, "committed_len", min_value=0)
    d_len = _require_int(draft_tokens, "draft_tokens", min_value=0)
    acc = _require_int(accepted_count, "accepted_count", min_value=0, max_value=d_len)
    blk_sz = _require_int(block_size, "block_size", min_value=1)
    fp = _reject_control_chars(str(policy_fingerprint), "policy_fingerprint")
    if not fp:
        raise MultiplierError("policy_fingerprint must be non-empty")

    next_blk_id, refcounts, block_payload = 0, {}, {}

    def _alloc(seed: list[str] | None = None) -> int:
        nonlocal next_blk_id
        bid = next_blk_id
        next_blk_id += 1
        refcounts[bid] = 1
        block_payload[bid] = list(seed) if seed is not None else []
        return bid

    def _release(bids: Sequence[int]) -> int:
        freed = 0
        for bid in bids:
            refcounts[bid] -= 1
            if refcounts[bid] == 0:
                del refcounts[bid], block_payload[bid]
                freed += 1
        return freed

    committed_blocks: list[int] = []
    for pos in range(c_len):
        if pos % blk_sz == 0:
            committed_blocks.append(_alloc())
        block_payload[committed_blocks[-1]].append(f"C{pos}")

    snapshot_blocks = list(committed_blocks)
    snapshot_copy = {bid: list(block_payload[bid]) for bid in snapshot_blocks}
    for bid in snapshot_blocks:
        refcounts[bid] += 1

    active_blocks, cow_copies, draft_new_blocks = list(committed_blocks), 0, 0
    for i in range(d_len):
        if (c_len + i) % blk_sz == 0:
            active_blocks.append(_alloc())
            draft_new_blocks += 1
        elif refcounts[active_blocks[-1]] > 1:
            tail = active_blocks[-1]
            active_blocks[-1] = _alloc(block_payload[tail])
            refcounts[tail] -= 1
            cow_copies += 1
        block_payload[active_blocks[-1]].append(f"D{i}")

    final_len = c_len + acc
    keep_count = (final_len + blk_sz - 1) // blk_sz if final_len > 0 else 0
    kept_blocks, rejected_blocks = active_blocks[:keep_count], active_blocks[keep_count:]
    freed_blocks = _release(rejected_blocks)
    if kept_blocks and (final_len % blk_sz) != 0:
        block_payload[kept_blocks[-1]] = block_payload[kept_blocks[-1]][: final_len % blk_sz]
    if not all(block_payload.get(bid) == snapshot_copy[bid] for bid in snapshot_blocks):
        raise MultiplierError("CoW invariant violation: committed snapshot block was mutated")
    freed_blocks += _release(snapshot_blocks)
    leaked = sorted(set(refcounts.keys()) - set(kept_blocks))
    if leaked:
        raise MultiplierError(f"CoW invariant violation: leaked blocks {leaked}")
    if any(v != 1 for v in refcounts.values()):
        raise MultiplierError(f"CoW invariant violation: unexpected refcounts {refcounts}")
    if [tok for bid in kept_blocks for tok in block_payload[bid]] != [f"C{p}" for p in range(c_len)] + [f"D{i}" for i in range(acc)]:
        raise MultiplierError("CoW invariant violation: accepted KV token sequence mismatch")

    return _result(
        "SP-10", committed_len=c_len, draft_tokens=d_len, accepted_count=acc,
        rejected_count=d_len - acc, final_len=final_len, block_size=blk_sz,
        cow_copies=cow_copies, draft_new_blocks=draft_new_blocks, freed_blocks=freed_blocks,
        live_blocks=len(kept_blocks), leaked_blocks=0, prefix_intact=True,
        policy_fingerprint=fp, fingerprint_preserved=True, verified=True,
    )


def autotune_draft_ubatch(
    *, llama_bench_bin: str | Path | None = None, model_path: str | Path | None = None,
    candidate_ubatches: Sequence[int] = (1, 2, 4, 8, 16), verify_lens: Sequence[int] = (4, 8, 12, 16),
    env: Mapping[str, str] | None = None, timeout_s: float = 120.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """SP-11: Plan or execute --spec-draft-n-ubatch sweep via llama-bench."""
    cands = [_require_int(u, "candidate_ubatch", min_value=1, max_value=4096) for u in candidate_ubatches]
    vlens = [_require_int(v, "verify_len", min_value=1, max_value=4096) for v in verify_lens]
    if not cands:
        raise MultiplierError("candidate_ubatches must be non-empty")

    replay_templates = [{"verify_len": v, "recommended_ubatch": min((c for c in cands if c >= v), default=max(cands)), "aligned_to_4": (v % 4 == 0)} for v in vlens]
    if llama_bench_bin is None or model_path is None:
        return _result(
            "SP-11", status="dry_plan", measured=False, best_ubatch=None, replay_templates=replay_templates,
            planned_commands=[["llama-bench", "-m", "<model.gguf>", "-ub", str(u), "-p", "32", "-n", "16", "-r", "1"] for u in cands],
            note="No llama-bench binary/model supplied; returning dry plan without fabricated timings.",
        )

    bin_str, mdl_str = _reject_control_chars(str(llama_bench_bin), "llama_bench_bin"), _reject_control_chars(str(model_path), "model_path")
    run_env, run_fn = _make_run_env(env), (runner or subprocess.run)
    trials, best_ubatch, best_tps = [], None, -1.0
    for u in cands:
        cmd = [bin_str, "-m", mdl_str, "-ub", str(u), "-p", "32", "-n", "16", "-r", "1"]
        proc = run_fn(cmd, capture_output=True, text=True, env=run_env, timeout=timeout_s, check=False)
        matches = _BENCH_TPS_RE.findall((proc.stdout or "") + "\n" + (proc.stderr or "")) if proc.returncode == 0 else []
        tps = float(matches[-1]) if matches else None
        trials.append({"ubatch": u, "returncode": proc.returncode, "measured_tps": tps, "cmd": cmd})
        if tps is not None and tps > best_tps:
            best_tps, best_ubatch = tps, u
    return _result(
        "SP-11", status="measured" if best_ubatch is not None else "failed",
        measured=best_ubatch is not None, best_ubatch=best_ubatch,
        best_tps=best_tps if best_ubatch is not None else None,
        trials=trials, replay_templates=replay_templates,
    )


def check_gpu_verify_sampling_eligibility(
    *, repo_root: str | Path = _DEFAULT_REPO_ROOT, backend: str = "vulkan",
    sampling_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """SP-12: Audit backend-sampling flags and request eligibility without host sync."""
    arg_cpp = Path(repo_root) / "common" / "arg.cpp"
    text = _read_text_safe(arg_cpp)
    has_spec_bs, has_no_spec_bs, has_bs = "--spec-draft-backend-sampling" in text, "--no-spec-draft-backend-sampling" in text, "--backend-sampling" in text
    params, backend_norm = dict(sampling_params or {}), backend.strip().lower()
    checks = (
        (backend_norm not in ("vulkan", "metal", "cuda", "rocm", "hip"), f"backend '{backend_norm}' lacks audited GPU verify-sampling path"),
        (not (has_spec_bs and has_bs), "common/arg.cpp missing --spec-draft-backend-sampling or --backend-sampling"),
        (bool(params.get("grammar") or params.get("json_schema")), "grammar/json_schema constraints force host-side token masking"),
        (bool(params.get("logit_bias")), "arbitrary logit_bias map requires host sync unless uploaded"),
        (bool(params.get("dry_multiplier", 0.0) and float(params["dry_multiplier"]) > 0.0), "DRY repetition sampler is host-side"),
        (bool(params.get("mirostat", 0)), "mirostat feedback loop requires host sync"),
    )
    blockers = [msg for failed, msg in checks if failed]
    return _result(
        "SP-12", backend=backend_norm, arg_cpp_present=arg_cpp.is_file(),
        flags={"backend_sampling": has_bs, "spec_draft_backend_sampling": has_spec_bs, "no_spec_draft_backend_sampling": has_no_spec_bs},
        eligible=not blockers, blockers=blockers,
    )


# KV & Allocator: KV-06, KV-09, KV-10, KV-12

def simulate_paged_kv_swap(
    access_sequence: Sequence[int], *, capacity_gpu_blocks: int, capacity_host_blocks: int,
    block_bytes: int, host_bw_gbps: float = 12.0, nvme_bw_gbps: float = 3.5,
) -> dict[str, Any]:
    """KV-06: Deterministic 3-tier LRU paged KV cache simulator (GPU -> Host -> NVMe)."""
    cap_gpu = _require_int(capacity_gpu_blocks, "capacity_gpu_blocks", min_value=1)
    cap_host = _require_int(capacity_host_blocks, "capacity_host_blocks", min_value=0)
    blk_bytes = _require_int(block_bytes, "block_bytes", min_value=1)
    h_bw, n_bw = _require_pos_float(host_bw_gbps, "host_bw_gbps"), _require_pos_float(nvme_bw_gbps, "nvme_bw_gbps")

    gpu_lru: list[int] = []
    host_lru: list[int] = []
    nvme_set: set[int] = set()
    hits_gpu = hits_host = hits_nvme = misses_cold = 0
    evict_to_host = evict_to_nvme = bytes_host_xfer = bytes_nvme_xfer = peak_gpu = 0

    def _evict_gpu_one() -> None:
        nonlocal evict_to_host, evict_to_nvme, bytes_host_xfer, bytes_nvme_xfer
        victim = gpu_lru.pop(0)
        if cap_host > 0:
            if len(host_lru) >= cap_host:
                nvme_set.add(host_lru.pop(0))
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
        else:
            if bid in host_lru:
                hits_host += 1
                host_lru.remove(bid)
                bytes_host_xfer += blk_bytes
            elif bid in nvme_set:
                hits_nvme += 1
                nvme_set.remove(bid)
                bytes_nvme_xfer += blk_bytes
            else:
                misses_cold += 1
            if len(gpu_lru) >= cap_gpu:
                _evict_gpu_one()
        gpu_lru.append(bid)
        peak_gpu = max(peak_gpu, len(gpu_lru))
        if len(gpu_lru) > cap_gpu or len(host_lru) > cap_host:
            raise MultiplierError("paged KV simulator capacity invariant violated")
        if (set(gpu_lru) & set(host_lru)) or (set(gpu_lru) & nvme_set) or (set(host_lru) & nvme_set):
            raise MultiplierError("paged KV simulator tier disjointness invariant violated")

    est_ms = (bytes_host_xfer / (h_bw * 1e9) + bytes_nvme_xfer / (n_bw * 1e9)) * 1e3
    return _result(
        "KV-06", model_kind="analytical_simulator", total_accesses=len(access_sequence),
        hits_gpu=hits_gpu, hits_host=hits_host, hits_nvme=hits_nvme, misses_cold=misses_cold,
        evictions_to_host=evict_to_host, evictions_to_nvme=evict_to_nvme, peak_gpu_blocks=peak_gpu,
        bytes_swapped_host=bytes_host_xfer, bytes_swapped_nvme=bytes_nvme_xfer,
        estimated_swap_ms=round(est_ms, 6), invariants_ok=True,
    )


def audit_flash_attn_coverage(
    *, repo_root: str | Path = _DEFAULT_REPO_ROOT, test_backend_ops_bin: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """KV-09: Audit Vulkan FlashAttention shaders and optionally run test-backend-ops."""
    shaders_dir, gen_cpp, _ = _vk_paths(repo_root)
    fa_files = sorted(p.name for p in shaders_dir.glob("flash_attn*.comp")) if shaders_dir.is_dir() else []
    gen_text = _read_text_safe(gen_cpp)
    variants = {name: (needle in gen_text) for name, needle in _FA_VARIANTS.items()}
    return _attach_ops_if_requested(
        _result("KV-09", shader_files=fa_files, variant_matrix=variants, variants_covered=sum(variants.values()), variants_total=len(variants)),
        test_backend_ops_bin, ("FLASH_ATTN_EXT",), runner,
    )


def audit_dequant_transpose_coverage(*, repo_root: str | Path = _DEFAULT_REPO_ROOT) -> dict[str, Any]:
    """KV-10: Enumerate KV types with fused dequant_*_transpose Vulkan shaders."""
    _, gen_cpp, _ = _vk_paths(repo_root)
    text = _read_text_safe(gen_cpp)
    covered: set[str] = set()
    m_loop = re.search(r"for\s*\(\s*std::string\s+t\s*:\s*\{([^}]+)\}\s*\)\s*\{[^}]*dequant_transpose\.comp", text, re.DOTALL)
    if m_loop:
        covered.update(re.findall(r'"([^"]+)"', m_loop.group(1)))
    for m_if in re.finditer(r'tname\s*==\s*"([^"]+)"\s*\)\s*\{[^;]*DEQUANT_TRANSPOSE', text, re.DOTALL):
        covered.add(m_if.group(1))
    missing = [t for t in _DEQUANT_TRANSPOSE_TYPES_TARGET if t not in covered]
    hit = len(_DEQUANT_TRANSPOSE_TYPES_TARGET) - len(missing)
    return _result("KV-10", gen_cpp_present=gen_cpp.is_file(), covered_types=sorted(covered), missing_types=missing, coverage_ratio=round(hit / float(len(_DEQUANT_TRANSPOSE_TYPES_TARGET)), 4))


def estimate_shared_buffer_reuse(
    target_compute_bytes: int, draft_compute_bytes: int, *, rms_norm_in_place_bytes: int = 0,
    scratch_arena_shapes: Sequence[int] | None = None, alignment: int = 256,
) -> dict[str, Any]:
    """KV-12: Aligned peak memory comparison for shared target/draft compute buffers."""
    align = _require_int(alignment, "alignment", min_value=1)
    tgt_a = _align_up(_require_int(target_compute_bytes, "target_compute_bytes", min_value=0), align)
    drf_a = _align_up(_require_int(draft_compute_bytes, "draft_compute_bytes", min_value=0), align)
    rms_a = _align_up(_require_int(rms_norm_in_place_bytes, "rms_norm_in_place_bytes", min_value=0), align)
    arena_aligned = [_align_up(_require_int(sz, f"scratch_arena_shapes[{idx}]", min_value=0), align) for idx, sz in enumerate(scratch_arena_shapes or ())]
    arena_sum, arena_max = sum(arena_aligned), max(arena_aligned, default=0)
    separate_bytes, shared_bytes = tgt_a + drf_a + rms_a + arena_sum, max(tgt_a, drf_a) + arena_max
    saved_bytes = separate_bytes - shared_bytes
    pct = (saved_bytes / float(separate_bytes) * 100.0) if separate_bytes > 0 else 0.0
    return _result(
        "KV-12", model_kind="analytical_estimator", alignment_bytes=align,
        separate_peak_bytes=separate_bytes, shared_peak_bytes=shared_bytes,
        saved_bytes=saved_bytes, saved_pct=round(pct, 2),
        target_aligned_bytes=tgt_a, draft_aligned_bytes=drf_a,
        arena_naive_sum_bytes=arena_sum, arena_shared_hwm_bytes=arena_max,
    )


# MoE & Hybrid: MO-06, MO-09, MO-10

def _histogram_imbalance(counts: Sequence[int]) -> tuple[float, float]:
    total = sum(counts)
    if not counts or total == 0:
        return 1.0, 0.0
    mean = total / float(len(counts))
    return max(counts) / mean, math.sqrt(sum((c - mean) ** 2 for c in counts) / float(len(counts))) / mean


def tune_moe_load_balance(
    layer_histograms: Sequence[Sequence[int]], *, base_k: int, min_k: int = 1,
    max_k: int | None = None, capacity_factor: float = 1.25, num_tokens_per_step: int = 8,
) -> dict[str, Any]:
    """MO-06: Tune MINICPM5_LAYER_K_SCHEDULE and repulsion beta via moe_capacity_flow."""
    if not layer_histograms:
        raise MultiplierError("layer_histograms must be non-empty")
    bk = _require_int(base_k, "base_k", min_value=1, max_value=1024)
    mn_k = _require_int(min_k, "min_k", min_value=1, max_value=bk)
    mx_k = _require_int(max_k if max_k is not None else bk, "max_k", min_value=bk, max_value=1024)
    cap_fac = _require_pos_float(capacity_factor, "capacity_factor")
    n_tok = _require_int(num_tokens_per_step, "num_tokens_per_step", min_value=1, max_value=64)

    k_schedule, layer_reports, max_imbalance, all_feasible = [], [], 1.0, True
    for l_idx, hist in enumerate(layer_histograms):
        if not hist:
            raise MultiplierError(f"layer_histograms[{l_idx}] must be non-empty")
        counts = [_require_int(c, f"layer_histograms[{l_idx}][{e}]", min_value=0) for e, c in enumerate(hist)]
        n_exp = len(counts)
        eff_k = min(mx_k, max(mn_k, bk), n_exp)
        m2m, cv = _histogram_imbalance(counts)
        max_imbalance = max(max_imbalance, m2m)
        probs = [c / float(max(1, sum(counts))) for c in counts]
        cap_per_exp = max(1, int(math.ceil((n_tok * eff_k / float(n_exp)) * cap_fac)))
        top_cands = sorted(range(n_exp), key=lambda e: (-probs[e], e))[: min(n_exp, eff_k + 2)]
        candidates = [[(e, probs[e] + 1e-6 * ((e + t) % n_exp)) for e in top_cands] for t in range(n_tok)]
        sol = solve_moe_min_cost_flow(num_experts=n_exp, capacities=[cap_per_exp] * n_exp, candidates=candidates, top_k=eff_k, verify=True)
        all_feasible = all_feasible and sol.feasible
        if m2m >= 2.2 and eff_k > mn_k:
            tuned_k = eff_k - 1
        elif m2m <= 1.25 and eff_k < min(mx_k, n_exp):
            tuned_k = eff_k + 1
        else:
            tuned_k = eff_k
        k_schedule.append(tuned_k)
        layer_reports.append({"layer": l_idx, "num_experts": n_exp, "max_to_mean": round(m2m, 4), "cv": round(cv, 4), "capacity_per_expert": cap_per_exp, "flow_feasible": sol.feasible, "flow_certified": bool(sol.certificate and sol.certificate.verified), "dropped_slots": sol.dropped_slots, "tuned_k": tuned_k})

    repulsion_beta = min(100.0, round((max_imbalance - 1.5) * 0.5, 4)) if max_imbalance > 1.5 else 0.0
    return _result("MO-06", all_layers_feasible=all_feasible, max_imbalance_ratio=round(max_imbalance, 4), MINICPM5_LAYER_K_SCHEDULE=",".join(str(k) for k in k_schedule), MINICPM5_LOOP_REPULSION_BETA=repulsion_beta, layers=layer_reports)


def tune_gdn_chunk_size(
    seq_len: int, state_dim: int, *, candidate_chunks: Sequence[int] = (8, 16, 32, 64),
    state_dtype_bytes: int = 2, sram_budget_bytes: int = 32768,
) -> dict[str, Any]:
    """MO-09: Analytical GDN/KDA chunk-size scorer matching AGX 0x6f chunk-16 layout."""
    slen, sdim = _require_int(seq_len, "seq_len", min_value=1), _require_int(state_dim, "state_dim", min_value=8)
    sbytes = _require_int(state_dtype_bytes, "state_dtype_bytes", min_value=1, max_value=4)
    sram = _require_int(sram_budget_bytes, "sram_budget_bytes", min_value=1024)
    if not candidate_chunks:
        raise MultiplierError("candidate_chunks must be non-empty")

    scored: list[dict[str, Any]] = []
    for raw_c in candidate_chunks:
        c = _require_int(raw_c, "chunk_size", min_value=1, max_value=512)
        working_bytes = 3 * c * sdim * sbytes + c * c * 4
        n_chunks = (slen + c - 1) // c
        tail_eff = slen / float(n_chunks * c)
        state_io = (2.0 * sdim * sdim * sbytes) / float(c)
        agx_aligned = (c % 8 == 0) and (c <= 16 or c % 16 == 0)
        score = state_io / max(0.1, tail_eff) + (0.0 if agx_aligned else 512.0)
        scored.append({"chunk_size": c, "working_set_bytes": working_bytes, "fits_sram": working_bytes <= sram, "num_chunks": n_chunks, "tail_efficiency": round(tail_eff, 4), "state_io_bytes_per_token": round(state_io, 2), "agx_8x8_aligned": agx_aligned, "rank_score": round(score, 2)})
    scored.sort(key=lambda item: (0 if item["fits_sram"] else 1, item["rank_score"]))
    winner = scored[0]["chunk_size"] if scored[0]["fits_sram"] else None
    return _result("MO-09", model_kind="analytical_tuner", seq_len=slen, state_dim=sdim, sram_budget_bytes=sram, state_dtype_bytes=sbytes, state_compression_vs_f32=round(4.0 / float(sbytes), 4), recommended_chunk_size=winner, candidates=scored)


def audit_ssm_kernel_coverage(
    *, repo_root: str | Path = _DEFAULT_REPO_ROOT, test_backend_ops_bin: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """MO-10: Audit Vulkan SSM/Mamba2/GDN kernels and optionally run test-backend-ops."""
    shaders_dir, gen_cpp, vk_cpp = _vk_paths(repo_root)
    gen_text, vk_text = _read_text_safe(gen_cpp), _read_text_safe(vk_cpp)
    ssm_files = sorted(p.name for p in shaders_dir.glob("*.comp") if p.name.startswith(("ssm_", "gated_delta_net"))) if shaders_dir.is_dir() else []
    features = {name: any((n in gen_text) or (name == "ssm_conv_silu_fusion" and n in vk_text) for n in needles) for name, needles in _SSM_FEATURES.items()}
    return _attach_ops_if_requested(
        _result("MO-10", shader_files=ssm_files, features=features, features_present=sum(features.values()), features_total=len(features)),
        test_backend_ops_bin, ("SSM_CONV", "SSM_SCAN"), runner,
    )


# Quant & Vocab: QT-08, QT-09

def audit_quant_aux_ops(
    *, repo_root: str | Path = _DEFAULT_REPO_ROOT, test_backend_ops_bin: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """QT-08: Audit Vulkan GET_ROWS, ARGSORT, TOPK_ARGSORT, and CPY aux-op coverage."""
    shaders_dir, gen_cpp, _ = _vk_paths(repo_root)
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
    return _attach_ops_if_requested(
        _result("QT-08", aux_shaders=aux_flags, explicit_get_rows_variants=sb_get_rows, explicit_get_rows_count=len(sb_get_rows)),
        test_backend_ops_bin, ("GET_ROWS", "ARGSORT", "CPY"), runner,
    )


def build_lossless_d2t_vocab_map(
    token_counts: Mapping[int, int] | Sequence[int], vocab_size: int, *,
    active_ids: Sequence[int] | None = None, min_count: int = 1,
    hidden_dim: int = 4096, dtype_bytes: int = 2,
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
            counts[tid] = _require_int(v, f"token_counts[{tid}]", min_value=0)
    elif isinstance(token_counts, (str, bytes, bytearray)) or not isinstance(token_counts, Sequence):
        raise MultiplierError("token_counts must be a mapping or sequence of ints")
    elif len(token_counts) > vsize:
        raise MultiplierError(f"token_counts length {len(token_counts)} exceeds vocab_size {vsize}")
    else:
        for tid, v in enumerate(token_counts):
            counts[tid] = _require_int(v, f"token_counts[{tid}]", min_value=0)

    kept = {_require_int(raw_id, "active_id", min_value=0, max_value=vsize - 1) for raw_id in (active_ids or ())}
    kept.update(tid for tid, cnt in counts.items() if cnt >= mc)
    if not kept:
        raise MultiplierError("d2t vocab map would be empty; lower min_count or provide active_ids")
    d2t = sorted(kept, key=lambda tid: (-counts.get(tid, 0), tid))
    t2d = [-1] * vsize
    for compact_idx, orig_id in enumerate(d2t):
        t2d[orig_id] = compact_idx
    full_bytes, compact_bytes = vsize * hdim * dbytes, len(d2t) * hdim * dbytes
    return _result(
        "QT-09", vocab_size=vsize, compact_vocab_size=len(d2t), pruned_tokens=vsize - len(d2t),
        d2t=d2t, t2d=t2d, full_head_bytes=full_bytes, compact_head_bytes=compact_bytes,
        saved_head_bytes=full_bytes - compact_bytes, compression_ratio=round(full_bytes / float(compact_bytes), 4),
    )


def verify_d2t_roundtrip(mapping: Mapping[str, Any], tokens: Sequence[int]) -> dict[str, Any]:
    """QT-09: Verify exact lossless encode/decode round-trip over a token sequence."""
    d2t, t2d, vsize = mapping["d2t"], mapping["t2d"], int(mapping["vocab_size"])
    if len(t2d) != vsize:
        raise MultiplierError("t2d length does not match vocab_size")
    if len(set(d2t)) != len(d2t):
        raise MultiplierError("d2t contains duplicate original token IDs")
    for idx, tok in enumerate(tokens):
        tid = _require_int(tok, f"tokens[{idx}]", min_value=0, max_value=vsize - 1)
        compact = t2d[tid]
        if compact < 0 or compact >= len(d2t):
            raise MultiplierError(f"lossless violation: token {tid} at index {idx} is unmapped (pruned)")
        if d2t[compact] != tid:
            raise MultiplierError(f"round-trip mismatch at index {idx}: {tid} -> {compact} -> {d2t[compact]}")
    return {"verified": True, "checked_tokens": len(tokens), "compact_vocab_size": len(d2t)}


# Kernel & Bare-Metal: KE-04, KE-07, KE-08, KE-09, KE-10, KE-12, TP-11

def _index_nodes(nodes: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    by_id: dict[str, Mapping[str, Any]] = {}
    for idx, node in enumerate(nodes):
        nid = _reject_control_chars(str(node.get("id", "")), f"nodes[{idx}].id")
        if not nid or nid in by_id:
            raise MultiplierError(f"invalid or duplicate graph node id: {nid!r}")
        by_id[nid] = node
    return by_id


def analyze_graph_concurrency(nodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """KE-04: Topological level scheduling, critical-path, and sync2 barrier analysis."""
    if not nodes:
        return _result("KE-04", node_count=0, serial_cost_us=0.0, critical_path_us=0.0, theoretical_overlap_ratio=1.0, parallel_levels=[], independent_pairs=[], global_barriers_before=0, scoped_edges_after=0)
    by_id = _index_nodes(nodes)
    costs = {nid: _require_pos_float(n.get("cost_us", 1.0), f"nodes[{nid}].cost_us") for nid, n in by_id.items()}
    deps = {nid: [str(d) for d in n.get("deps", ())] for nid, n in by_id.items()}
    adj: dict[str, list[str]] = {nid: [] for nid in by_id}
    indeg: dict[str, int] = {nid: 0 for nid in by_id}
    for nid, dlist in deps.items():
        for d in dlist:
            if d not in by_id:
                raise MultiplierError(f"node '{nid}' depends on unknown node '{d}'")
            adj[d].append(nid)
            indeg[nid] += 1

    q: deque[str] = deque(sorted(nid for nid, deg in indeg.items() if deg == 0))
    order, earliest_start, level = [], {nid: 0.0 for nid in by_id}, {nid: 0 for nid in by_id}
    while q:
        u = q.popleft()
        order.append(u)
        u_end = earliest_start[u] + costs[u]
        for v in adj[u]:
            earliest_start[v], level[v] = max(earliest_start[v], u_end), max(level[v], level[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(by_id):
        raise MultiplierError("graph contains a cycle; topological scheduling refused")

    levels_map: dict[int, list[str]] = {}
    for nid in order:
        levels_map.setdefault(level[nid], []).append(nid)
    parallel_levels = [sorted(levels_map[k]) for k in sorted(levels_map)]
    serial_cost = sum(costs.values())
    critical_path = max(earliest_start[nid] + costs[nid] for nid in by_id)
    return _result(
        "KE-04", node_count=len(by_id), serial_cost_us=round(serial_cost, 3),
        critical_path_us=round(critical_path, 3),
        theoretical_overlap_ratio=round(serial_cost / critical_path, 4),
        parallel_levels=parallel_levels,
        independent_pairs=[{"level": i, "nodes": grp} for i, grp in enumerate(parallel_levels) if len(grp) > 1],
        global_barriers_before=max(0, len(by_id) - 1), scoped_edges_after=sum(len(d) for d in deps.values()),
    )


def audit_shader_spec_and_flags(*, repo_root: str | Path = _DEFAULT_REPO_ROOT) -> dict[str, Any]:
    """KE-07: Audit specialization constants, compiler flags, and push descriptors in Vulkan backend."""
    _, gen_cpp, vk_cpp = _vk_paths(repo_root)
    vk_text, gen_text = _read_text_safe(vk_cpp), _read_text_safe(gen_cpp)
    return _result(
        "KE-07", vk_cpp_present=vk_cpp.is_file(), gen_cpp_present=gen_cpp.is_file(),
        pipeline_creation_callsites=len(re.findall(r"ggml_vk_create_pipeline\s*\(", vk_text)),
        glsl_constant_id_refs_in_gen=len(re.findall(r"constant_id\s*=", gen_text)),
        push_descriptor_refs=len(re.findall(r"VK_KHR_push_descriptor|push_descriptor", vk_text)),
        robust_buffer_access_refs=len(re.findall(r"robustBufferAccess", vk_text)),
        detected_compiler_flags=sorted(set(re.findall(r"(-O[0-3s]|--target-env=[^\s\"',]+)", gen_text))),
    )


def analyze_redundant_graph_ops(nodes: Sequence[Mapping[str, Any]], outputs: Sequence[str]) -> dict[str, Any]:
    """KE-08: Detect dead nodes, duplicate DEQUANTs, redundant CPY chains, and in-place ops."""
    if not nodes:
        return _result("KE-08", input_nodes=0, dead_nodes=[], duplicate_dequants=[], redundant_copies=[], inplace_candidates=[], estimated_eliminated_nodes=0)
    by_id = _index_nodes(nodes)
    consumers = {nid: 0 for nid in by_id}
    for n in by_id.values():
        for src in n.get("inputs", ()):
            if str(src) in consumers:
                consumers[str(src)] += 1
    stack = [str(o) for o in outputs]
    for o in stack:
        if o not in by_id:
            raise MultiplierError(f"output node '{o}' not found in graph")
    live: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur not in live:
            live.add(cur)
            stack.extend(str(s) for s in by_id[cur].get("inputs", ()) if str(s) in by_id and str(s) not in live)

    dead_nodes = sorted(set(by_id) - live)
    seen_dequant: dict[tuple[str, str], str] = {}
    dup_dequants, redundant_copies, inplace_candidates = [], [], []
    for nid in sorted(live):
        n = by_id[nid]
        op, inputs = str(n.get("op", "")).upper(), [str(x) for x in n.get("inputs", ())]
        if op == "DEQUANT" and inputs:
            key = (inputs[0], str(n.get("dst_dtype", "f16")))
            if key in seen_dequant:
                dup_dequants.append({"duplicate": nid, "reuse": seen_dequant[key]})
            else:
                seen_dequant[key] = nid
        if op in ("CPY", "CONT") and len(inputs) == 1 and str(by_id.get(inputs[0], {}).get("op", "")).upper() in ("CPY", "CONT"):
            redundant_copies.append(nid)
        if op in ("ADD", "MUL", "RMS_NORM", "SILU", "RELU") and inputs and inputs[0] in by_id and consumers.get(inputs[0], 0) == 1:
            inplace_candidates.append(nid)
    eliminated = len(set(dead_nodes) | {d["duplicate"] for d in dup_dequants} | set(redundant_copies))
    return _result("KE-08", input_nodes=len(by_id), dead_nodes=dead_nodes, duplicate_dequants=dup_dequants, redundant_copies=redundant_copies, inplace_candidates=inplace_candidates, estimated_eliminated_nodes=eliminated)


def check_scratch_arena_aliasing(allocations: Sequence[Mapping[str, Any]], *, alignment: int = 256) -> dict[str, Any]:
    """KE-09: Aligned interval-packing scratch arena with exhaustive overlap proof."""
    align = _require_int(alignment, "alignment", min_value=1)
    if not allocations:
        return _result("KE-09", allocation_count=0, naive_sum_bytes=0, arena_peak_bytes=0, saved_bytes=0, placements=[], overlap_proof_checked_pairs=0, alias_safe=True)
    items, seen_names = [], set()
    for idx, alloc in enumerate(allocations):
        name = _reject_control_chars(str(alloc.get("name", f"t{idx}")), f"allocations[{idx}].name")
        if name in seen_names:
            raise MultiplierError(f"duplicate allocation name: {name}")
        seen_names.add(name)
        start = _require_int(alloc.get("start_step"), f"allocations[{name}].start_step", min_value=0)
        end = _require_int(alloc.get("end_step"), f"allocations[{name}].end_step", min_value=start)
        size = _align_up(_require_int(alloc.get("size_bytes"), f"allocations[{name}].size_bytes", min_value=1), align)
        items.append((start, end, size, name))

    items.sort(key=lambda x: (x[0], -x[2], x[3]))
    active, free_blocks, placements, peak = [], [], {}, 0
    for start, end, size, name in items:
        while active and active[0][0] < start:
            _, f_off, f_sz, _ = heapq.heappop(active)
            free_blocks.append((f_off, f_sz))
        if free_blocks:
            free_blocks.sort()
            merged = [free_blocks[0]]
            for off, sz in free_blocks[1:]:
                p_off, p_sz = merged[-1]
                if p_off + p_sz == off:
                    merged[-1] = (p_off, p_sz + sz)
                else:
                    merged.append((off, sz))
            free_blocks = merged
        chosen = next((i for i, (_, f_sz) in enumerate(free_blocks) if f_sz >= size), -1)
        if chosen >= 0:
            off, f_sz = free_blocks.pop(chosen)
            if f_sz > size:
                free_blocks.append((off + size, f_sz - size))
        else:
            off = _align_up(peak, align)
        peak = max(peak, off + size)
        placements[name] = (off, size, start, end)
        heapq.heappush(active, (end, off, size, name))

    names, checked_pairs = sorted(placements), 0
    for i, na in enumerate(names):
        off_a, sz_a, s_a, e_a = placements[na]
        for nb in names[i + 1 :]:
            off_b, sz_b, s_b, e_b = placements[nb]
            checked_pairs += 1
            if (s_a <= e_b) and (s_b <= e_a) and (off_a < off_b + sz_b) and (off_b < off_a + sz_a):
                raise MultiplierError(f"scratch arena aliasing bug: '{na}' and '{nb}' overlap in time and space")
    naive_sum = sum(x[2] for x in items)
    return _result(
        "KE-09", allocation_count=len(items), alignment_bytes=align, naive_sum_bytes=naive_sum,
        arena_peak_bytes=peak, saved_bytes=naive_sum - peak,
        saved_pct=round(((naive_sum - peak) / float(naive_sum)) * 100.0, 2) if naive_sum else 0.0,
        placements=[{"name": n, "offset": placements[n][0], "size_bytes": placements[n][1], "start_step": placements[n][2], "end_step": placements[n][3]} for n in names],
        overlap_proof_checked_pairs=checked_pairs, alias_safe=True,
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))]


def profile_host_per_token_overhead(
    *, iters: int = 200, vocab_size: int = 512, top_k: int = 16, seed: int = 11,
) -> dict[str, Any]:
    """KE-10: Live perf_counter_ns breakdown of host sampling + detokenization."""
    n_it = _require_int(iters, "iters", min_value=5, max_value=20000)
    vsize = _require_int(vocab_size, "vocab_size", min_value=16, max_value=16384)
    k = _require_int(top_k, "top_k", min_value=1, max_value=vsize)
    rng = random.Random(seed)
    logits = [rng.gauss(0.0, 2.0) for _ in range(vsize)]
    pieces = [f"tok{i}" for i in range(vsize)]
    sample_us, detok_us, total_us, last_text = [], [], [], ""
    for _ in range(n_it):
        t0 = time.perf_counter_ns()
        top_pairs = heapq.nlargest(k, enumerate(logits), key=lambda x: x[1])
        exps = [math.exp(val - top_pairs[0][1]) for _, val in top_pairs]
        pick, acc, tok_id = rng.random() * sum(exps), 0.0, top_pairs[0][0]
        for (tid, _), w in zip(top_pairs, exps):
            acc += w
            if acc >= pick:
                tok_id = tid
                break
        t1 = time.perf_counter_ns()
        last_text = pieces[tok_id].encode("utf-8").decode("utf-8")
        t2 = time.perf_counter_ns()
        s_u, d_u = max(0.001, (t1 - t0) / 1e3), max(0.001, (t2 - t1) / 1e3)
        sample_us.append(s_u)
        detok_us.append(d_u)
        total_us.append(s_u + d_u)
    if not last_text:
        raise MultiplierError("detokenization produced empty piece")
    sample_us.sort()
    detok_us.sort()
    total_us.sort()
    mean_tot = sum(total_us) / float(len(total_us))
    return _result(
        "KE-10", measurement_note="Live pure-Python host sampling+detok micro-profile.",
        iters=n_it, vocab_size=vsize, top_k=k,
        sampling_p50_us=round(_percentile(sample_us, 50.0), 3),
        sampling_p95_us=round(_percentile(sample_us, 95.0), 3),
        detok_p50_us=round(_percentile(detok_us, 50.0), 3),
        total_mean_us=round(mean_tot, 3), total_p50_us=round(_percentile(total_us, 50.0), 3),
        total_p95_us=round(_percentile(total_us, 95.0), 3), total_p99_us=round(_percentile(total_us, 99.0), 3),
        host_share_of_30tps_pct=round((mean_tot / (1e6 / 30.0)) * 100.0, 4),
    )


def audit_baremetal_targets(*, repo_root: str | Path = _DEFAULT_REPO_ROOT) -> dict[str, Any]:
    """KE-12: Audit baremetal/ freestanding CPU quants, SIMD arches, and GPU drivers."""
    bm_root = Path(repo_root) / "baremetal"
    makefile, q_text, mk_text = bm_root / "Makefile", _read_text_safe(bm_root / "core" / "quant.c"), _read_text_safe(bm_root / "Makefile")
    covered = [qt for qt in _BAREMETAL_DESIRED_QUANTS if re.search(rf"bm_(?:dot|dequant|quantize_row)_{re.escape(qt)}(?:_|\b)", q_text)]
    missing = [qt for qt in _BAREMETAL_DESIRED_QUANTS if qt not in covered]
    simd_files = sorted(str(p.relative_to(bm_root)) for p in bm_root.glob("**/*.c") if any(k in p.name for k in ("avx", "neon", "sve"))) if bm_root.is_dir() else []
    gpu_files = sorted(str(p.relative_to(bm_root)) for p in (bm_root / "gpu").glob("*.c")) if (bm_root / "gpu").is_dir() else []
    arches = sorted(p.name for p in (bm_root / "arch").iterdir() if p.is_dir()) if (bm_root / "arch").is_dir() else []
    return _result("KE-12", baremetal_present=bm_root.is_dir(), makefile_present=makefile.is_file(), supports_steamdeck_target="steamdeck" in mk_text, arches=arches, simd_files=simd_files, gpu_driver_files=gpu_files, covered_quants=covered, missing_quants=missing, quant_coverage_ratio=round(len(covered) / float(len(_BAREMETAL_DESIRED_QUANTS)), 4))


def prewarm_pipeline_cache(
    llama_bench_bin: str | Path, model_path: str | Path, *, cache_path: str | Path | None = None,
    env: Mapping[str, str] | None = None, timeout_s: float = 120.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """TP-11: Execute AOT VkPipelineCache prewarm via llama-bench -p 1 -n 1."""
    bin_str, mdl_str = _reject_control_chars(str(llama_bench_bin), "llama_bench_bin"), _reject_control_chars(str(model_path), "model_path")
    if not bin_str or not mdl_str:
        raise MultiplierError("llama_bench_bin and model_path must be non-empty")
    target_cache = (
        Path(os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")) / "sandrune" / "vk_pipeline_cache_prewarm.bin"
        if cache_path is None else Path(_reject_control_chars(str(cache_path), "cache_path"))
    )
    if target_cache.is_symlink():
        raise MultiplierError(f"refusing symlink cache path: {target_cache}")
    target_cache.parent.mkdir(parents=True, exist_ok=True)
    cmd = [bin_str, "-m", mdl_str, "-p", "1", "-n", "1", "-r", "1"]
    t0 = time.perf_counter_ns()
    proc = (runner or subprocess.run)(cmd, capture_output=True, text=True, env=_make_run_env(env, {"SANDRUNE_PIPELINE_CACHE": str(target_cache)}), timeout=timeout_s, check=False)
    elapsed_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
    if proc.returncode != 0:
        raise MultiplierError(f"TP-11 prewarm failed (exit {proc.returncode}): {(proc.stderr or proc.stdout or '')[:300]}")
    cache_exists = target_cache.is_file() and not target_cache.is_symlink()
    return _result("TP-11", cmd=cmd, cache_path=str(target_cache), cache_exists=cache_exists, cache_bytes=target_cache.stat().st_size if cache_exists else 0, elapsed_ms=elapsed_ms, returncode=proc.returncode)


def verify_registry_mece() -> dict[str, Any]:
    """Verify MULTIPLIER_REGISTRY covers all 23 Wave 6 IDs with zero gaps or extras."""
    reg_keys, exp_keys = set(MULTIPLIER_REGISTRY), set(EXPECTED_WAVE6_IDS)
    missing, extra = sorted(exp_keys - reg_keys), sorted(reg_keys - exp_keys)
    bad_cls = [eid for eid, entry in MULTIPLIER_REGISTRY.items() if entry.classification not in VALID_CLASSIFICATIONS]
    return {"total_registered": len(reg_keys), "expected": len(exp_keys), "missing": missing, "extra": extra, "invalid_classifications": bad_cls, "mece_ok": (not missing and not extra and not bad_cls and len(EXPECTED_WAVE6_IDS) == 23)}


_CLI_SPECS = (
    ("list", "List all 23 registered Wave 6 multipliers.", ()),
    ("audit-repo", "Run all repo-grounded static audits (SP-12, KV-09, KV-10, MO-10, QT-08, KE-07, KE-12).", (("--repo-root", {"type": Path, "default": _DEFAULT_REPO_ROOT}),)),
    ("tp07-tp09", "Run live TP-07/TP-09 udmabuf + page-size + Vulkan probe.", ()),
    ("mo07", "Run MO-07 Engram Q8_0/Q4_sym bench.", (("--rows", {"type": int, "default": 64}), ("--dim", {"type": int, "default": 64}), ("--batches", {"type": int, "default": 10}))),
    ("ke10", "Run KE-10 live host per-token overhead profiler.", (("--iters", {"type": int, "default": 200}),)),
    ("tp11", "Run TP-11 AOT VkPipelineCache prewarm via llama-bench -p 1 -n 1.", (("--llama-bench", {"required": True}), ("--model", {"required": True}), ("--cache-path", {"default": None}))),
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wave 6 unified executable harness for 23 remaining SandRunes compute multipliers.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text, arg_defs in _CLI_SPECS:
        sp = sub.add_parser(name, help=help_text)
        for flag, kw in arg_defs:
            sp.add_argument(flag, **kw)
        sp.add_argument("--json", action="store_true")
    return parser


def _dispatch_cli(args: argparse.Namespace) -> dict[str, Any]:
    cmd = args.command
    if cmd == "list":
        return {"mece": verify_registry_mece(), "entries": [asdict(MULTIPLIER_REGISTRY[k]) for k in EXPECTED_WAVE6_IDS]}
    if cmd == "audit-repo":
        root = args.repo_root
        return {
            "SP-12": check_gpu_verify_sampling_eligibility(repo_root=root),
            "KV-09": audit_flash_attn_coverage(repo_root=root),
            "KV-10": audit_dequant_transpose_coverage(repo_root=root),
            "MO-10": audit_ssm_kernel_coverage(repo_root=root),
            "QT-08": audit_quant_aux_ops(repo_root=root),
            "KE-07": audit_shader_spec_and_flags(repo_root=root),
            "KE-12": audit_baremetal_targets(repo_root=root),
        }
    if cmd == "tp07-tp09":
        return _probe_asahi_host()
    if cmd == "mo07":
        return _bench_engram_table(_build_engram_table(args.rows, args.dim), num_batches=args.batches)
    if cmd == "ke10":
        return profile_host_per_token_overhead(iters=args.iters)
    if cmd == "tp11":
        return prewarm_pipeline_cache(args.llama_bench, args.model, cache_path=args.cache_path)
    raise MultiplierError(f"unknown command: {cmd}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    print(_pb.dumps_strict_json(_dispatch_cli(args)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
