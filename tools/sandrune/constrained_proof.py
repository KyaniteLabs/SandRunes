#!/usr/bin/env python3
"""SandRunes Constrained-Hardware Proof Suite (Ultra-Low-Bit + Quantized KV + Hybrid Offload)."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from . import planner_base as _pb
except ImportError:
    import planner_base as _pb  # type: ignore[no-redef]

import autoconfig_serve  # noqa: E402
import prove  # noqa: E402
import silicon_receipt  # noqa: E402

SCHEMA = "sandrune.constrained_proof.v1"
PLAN_SCHEMA = "sandrune.constrained_plan.v1"
GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

QUANT_BPW: dict[str, float] = dict(_pb.load_planner_catalog("constrained_proof.quant_bpw"))
KV_BYTES_PER_ELEM: dict[str, float] = {k: _pb.KV_BYTES_PER_ELEM[k] for k in ("f16", "bf16", "q8_0", "q4_0")}
HARDWARE_TIER_PRESETS: dict[str, dict[str, Any]] = dict(_pb.load_planner_catalog("constrained_proof.hardware_tier_presets"))
ADMISSION_VERDICTS = ("FITS_IN_VRAM_ZERO_SWAP", "FITS_HYBRID_OFFLOAD_ZERO_SWAP", "REJECTED_SWAP_THRASH_RISK", "REJECTED_OOM_UNSAFE")
HONEST_VERDICTS = ("WIN", "TRADEOFF", "REGRESSION", "REJECTED_UNSAFE", "UNVERIFIED")


def _finite_pos(val: Any, name: str, *, allow_zero: bool = False) -> float:
    return _pb.require_finite_float(val, name, min_value=0.0 if allow_zero else None, positive=not allow_zero)


def _strict_int(val: Any, name: str, *, min_val: int = 1, max_val: int = 10_000_000) -> int:
    return _pb.require_int(val, name, min_value=min_val, max_value=max_val)


def normalize_quant(quant: str) -> str:
    q = str(quant or "").strip().upper().replace("-", "_")
    if q not in QUANT_BPW:
        raise ValueError(f"unsupported quant {quant!r}; supported: {sorted(QUANT_BPW)}")
    return q


def normalize_kv_type(kv_type: str) -> str:
    k = str(kv_type or "q8_0").strip().lower()
    if k not in KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv_type {kv_type!r}; supported: {sorted(KV_BYTES_PER_ELEM)}")
    return k


def default_os_headroom_gib(ram_gib: float) -> float:
    for limit, headroom in ((4.5, 1.0), (6.5, 2.0), (9.0, 2.2), (17.0, 3.0)):
        if ram_gib <= limit:
            return headroom
    return round(min(6.0, max(3.5, ram_gib * 0.16)), 2)


@dataclass(frozen=True)
class ConstrainedPlan:
    schema: str
    hardware_label: str
    ram_gib: float
    vram_gib: float
    is_uma: bool
    os_headroom_gib: float
    safe_memory_budget_gib: float
    max_swap_delta_mib: float
    model_name: str
    params_b: float
    active_params_b: float
    is_moe: bool
    quant: str
    bpw: float
    n_layers: int
    n_ctx: int
    kv_type: str
    weights_gib: float
    kv_gib: float
    activation_scratch_gib: float
    total_footprint_gib: float
    gpu_layers: int
    cpu_layers: int
    moe_cpu_expert_offload: bool
    verdict: str
    fits_zero_swap: bool
    headroom_remaining_gib: float
    recommended_flags: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "hardware": {
                "label": self.hardware_label, "ram_gib": self.ram_gib, "vram_gib": self.vram_gib,
                "is_uma": self.is_uma, "os_headroom_gib": self.os_headroom_gib,
                "safe_memory_budget_gib": self.safe_memory_budget_gib, "max_swap_delta_mib": self.max_swap_delta_mib,
            },
            "model": {
                "name": self.model_name, "params_b": self.params_b, "active_params_b": self.active_params_b,
                "is_moe": self.is_moe, "quant": self.quant, "bpw": self.bpw,
                "n_layers": self.n_layers, "n_ctx": self.n_ctx, "kv_type": self.kv_type,
            },
            "envelope": {
                "weights_gib": self.weights_gib, "kv_gib": self.kv_gib,
                "activation_scratch_gib": self.activation_scratch_gib, "total_footprint_gib": self.total_footprint_gib,
                "safe_memory_budget_gib": self.safe_memory_budget_gib, "headroom_remaining_gib": self.headroom_remaining_gib,
            },
            "offload": {"gpu_layers": self.gpu_layers, "cpu_layers": self.cpu_layers, "moe_cpu_expert_offload": self.moe_cpu_expert_offload},
            "verdict": self.verdict, "fits_zero_swap": self.fits_zero_swap,
            "recommended_flags": list(self.recommended_flags), "reasons": list(self.reasons),
        }


def estimate_constrained_plan(
    *, model_name: str, params_b: float, quant: str, ram_gib: float,
    vram_gib: float | None = None, is_uma: bool = True, n_ctx: int = 8192,
    kv_type: str = "q8_0", n_layers: int | None = None, active_params_b: float | None = None,
    weights_gib_override: float | None = None, os_headroom_gib: float | None = None,
    max_swap_delta_mib: float = 64.0, hardware_label: str = "Constrained Host",
) -> ConstrainedPlan:
    clean_name = re.sub(r"[^A-Za-z0-9._:@/+ -]", "_", str(model_name or "").strip())[:120]
    if not clean_name:
        raise ValueError("model_name must not be empty")
    p_b, q_norm, kv_norm = _finite_pos(params_b, "params_b"), normalize_quant(quant), normalize_kv_type(kv_type)
    ram = _finite_pos(ram_gib, "ram_gib")
    ctx = _strict_int(n_ctx, "n_ctx", min_val=512, max_val=1_048_576)
    swap_cap = _finite_pos(max_swap_delta_mib, "max_swap_delta_mib", allow_zero=True)
    act_b = p_b if active_params_b is None else _finite_pos(active_params_b, "active_params_b")
    if act_b > p_b + 1e-6:
        raise ValueError("active_params_b cannot exceed params_b")
    is_moe = act_b < (p_b * 0.85)
    vram = (ram if is_uma else 0.0) if vram_gib is None else _finite_pos(vram_gib, "vram_gib", allow_zero=True)
    if is_uma and vram > ram:
        vram = ram
    headroom = default_os_headroom_gib(ram) if os_headroom_gib is None else _finite_pos(os_headroom_gib, "os_headroom_gib")
    if headroom >= ram:
        raise ValueError("os_headroom_gib must be strictly less than ram_gib")

    bpw = QUANT_BPW[q_norm]
    weights_gib = _finite_pos(weights_gib_override, "weights_gib_override") if weights_gib_override is not None else (p_b * 1e9 * (bpw / 8.0) * 1.04) / GIB
    layers = _strict_int(n_layers, "n_layers", min_val=1, max_val=256) if n_layers is not None else next(
        (cnt for thr, cnt in ((60.0, 80), (24.0, 64), (12.0, 40), (6.0, 32)) if p_b >= thr), 28
    )
    kv_dim = max(256.0, min(2048.0, 256.0 + 32.0 * math.sqrt(max(1.0, act_b)) * 4.0))
    kv_gib = (2.0 * layers * kv_dim * ctx * KV_BYTES_PER_ELEM[kv_norm]) / GIB
    activation_gib = max(0.30, min(2.2, 0.25 + 0.018 * p_b + 0.04 * (ctx / 8192.0)))
    total_gib = weights_gib + kv_gib + activation_gib
    usable_ram = max(0.0, ram - headroom)
    usable_vram = max(0.0, (vram - headroom) if is_uma else (vram * 0.90))
    safe_budget = usable_ram if is_uma else (usable_ram + usable_vram)
    reasons: list[str] = []
    flags = ["-c", str(ctx), "-ctk", kv_norm, "-ctv", kv_norm, "-fa", "on"]
    moe_cpu_offload = False

    if total_gib > safe_budget:
        if total_gib <= (safe_budget + min(1.5, headroom * 0.55)):
            verdict = "REJECTED_SWAP_THRASH_RISK"
            reasons.append(f"footprint {total_gib:.2f} GiB exceeds safe zero-swap budget {safe_budget:.2f} GiB (leaves only {ram - total_gib:.2f} GiB for OS; swap thrash likely)")
        else:
            verdict = "REJECTED_OOM_UNSAFE"
            reasons.append(f"footprint {total_gib:.2f} GiB exceeds total safe memory budget {safe_budget:.2f} GiB")
        gpu_layers, cpu_layers, fits_zero_swap = 0, layers, False
        flags.extend(["-ngl", "0"])
    elif usable_vram >= total_gib and vram > 0.0:
        verdict, gpu_layers, cpu_layers, fits_zero_swap = "FITS_IN_VRAM_ZERO_SWAP", layers, 0, True
        flags.extend(["-ngl", str(layers)])
        reasons.append(f"full model + {kv_norm} KV ({total_gib:.2f} GiB) fits inside {usable_vram:.2f} GiB usable GPU budget")
    else:
        verdict, fits_zero_swap = "FITS_HYBRID_OFFLOAD_ZERO_SWAP", True
        if vram <= 0.0:
            gpu_layers, cpu_layers = 0, layers
            flags.extend(["-ngl", "0"])
            reasons.append(f"CPU-only zero-swap fit ({total_gib:.2f} GiB <= {safe_budget:.2f} GiB safe RAM budget)")
        elif is_moe:
            moe_cpu_offload, gpu_layers, cpu_layers = True, layers, 0
            flags.extend(["-ngl", str(layers), "-ot", r"\.ffn_.*_exps\.=CPU"])
            reasons.append(f"MoE hybrid offload: attention+KV on GPU ({usable_vram:.2f} GiB VRAM), experts in host RAM ({safe_budget:.2f} GiB combined zero-swap budget)")
        else:
            gpu_layers = max(0, min(layers, int(math.floor(max(0.0, usable_vram - kv_gib - activation_gib) / max(1e-6, weights_gib / layers)))))
            cpu_layers = layers - gpu_layers
            flags.extend(["-ngl", str(gpu_layers)])
            reasons.append(f"hybrid layer split: {gpu_layers}/{layers} layers on GPU, {cpu_layers} on CPU within {safe_budget:.2f} GiB zero-swap budget")
    if q_norm in ("Q1_0", "Q1_0_SB8"):
        reasons.append("uses SandRunes Zero-pcw Q1_0 SB8 popcount kernel")
    elif q_norm in ("TQ1_0", "TQ2_0"):
        reasons.append("uses BitNet b1.58 ternary matvec path")

    return ConstrainedPlan(
        schema=PLAN_SCHEMA, hardware_label=str(hardware_label)[:80], ram_gib=round(ram, 3), vram_gib=round(vram, 3),
        is_uma=bool(is_uma), os_headroom_gib=round(headroom, 3), safe_memory_budget_gib=round(safe_budget, 3),
        max_swap_delta_mib=round(swap_cap, 2), model_name=clean_name, params_b=round(p_b, 3),
        active_params_b=round(act_b, 3), is_moe=is_moe, quant=q_norm, bpw=bpw, n_layers=layers, n_ctx=ctx,
        kv_type=kv_norm, weights_gib=round(weights_gib, 3), kv_gib=round(kv_gib, 3),
        activation_scratch_gib=round(activation_gib, 3), total_footprint_gib=round(total_gib, 3),
        gpu_layers=gpu_layers, cpu_layers=cpu_layers, moe_cpu_expert_offload=moe_cpu_offload,
        verdict=verdict, fits_zero_swap=fits_zero_swap, headroom_remaining_gib=round(safe_budget - total_gib, 3),
        recommended_flags=tuple(flags), reasons=tuple(reasons),
    )


def sample_host_memory_mib() -> dict[str, float | None]:
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = (float(rss_raw) / MIB) if sys.platform == "darwin" else (float(rss_raw) / 1024.0)
    swap_used_mib = mem_avail_mib = None
    if sys.platform.startswith("linux") and Path("/proc/meminfo").is_file():
        try:
            vals = {
                p[0][:-1]: int(p[1])
                for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
                if len(p := ln.split()) >= 2 and p[0].endswith(":") and p[1].isdigit()
            }
            if "SwapTotal" in vals and "SwapFree" in vals:
                swap_used_mib = round(max(0, vals["SwapTotal"] - vals["SwapFree"]) / 1024.0, 3)
            if "MemAvailable" in vals:
                mem_avail_mib = round(vals["MemAvailable"] / 1024.0, 3)
        except OSError:
            swap_used_mib = None
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], stderr=subprocess.DEVNULL, text=True, timeout=2)
            m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)([MGK])", out)
            if m:
                scale = {"G": 1024.0, "M": 1.0, "K": 1.0 / 1024.0}[m.group(2)]
                swap_used_mib = round(float(m.group(1)) * scale, 3)
        except (OSError, subprocess.SubprocessError, ValueError):
            swap_used_mib = None
    return {"process_max_rss_mib": round(rss_mib, 3), "swap_used_mib": swap_used_mib, "mem_available_mib": mem_avail_mib, "platform": platform.system().lower()}


def evaluate_zero_swap_gate(
    *, plan: ConstrainedPlan, peak_rss_gib: float | None, swap_delta_mib: float | None,
) -> dict[str, Any]:
    violations: list[str] = []
    if not plan.fits_zero_swap:
        violations.append(f"admission_rejected:{plan.verdict}")
    valid_rss = peak_rss_gib is not None and not isinstance(peak_rss_gib, bool) and math.isfinite(float(peak_rss_gib))
    valid_swap = swap_delta_mib is not None and not isinstance(swap_delta_mib, bool) and math.isfinite(float(swap_delta_mib))
    if not valid_rss:
        violations.append("missing_peak_rss_gib")
    elif float(peak_rss_gib) > plan.safe_memory_budget_gib:
        violations.append(f"peak_rss_exceeds_budget:{float(peak_rss_gib):.3f}>{plan.safe_memory_budget_gib:.3f}")
    if not valid_swap:
        violations.append("missing_swap_delta_mib")
    elif float(swap_delta_mib) < 0.0:
        violations.append("negative_swap_delta_invalid")
    elif float(swap_delta_mib) > plan.max_swap_delta_mib:
        violations.append(f"swap_thrash_detected:{float(swap_delta_mib):.2f}>{plan.max_swap_delta_mib:.2f}")
    return {
        "zero_swap_verified": not violations,
        "peak_rss_gib": round(float(peak_rss_gib), 3) if valid_rss else None,
        "swap_delta_mib": round(float(swap_delta_mib), 3) if valid_swap else None,
        "budget_gib": plan.safe_memory_budget_gib, "max_swap_delta_mib": plan.max_swap_delta_mib,
        "violations": violations,
    }


def _extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    cleaned = _extract_code_block(text)
    for cand in (cleaned, m.group(0) if (m := re.search(r"\{.*\}", cleaned, re.S)) else None):
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return None


def _grade_python_ast_fn(text: str, fn_name: str, required_tokens: Sequence[str]) -> tuple[bool, str]:
    src = _extract_code_block(text)
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in tree.body):
        return False, f"missing_function:{fn_name}"
    lowered = src.replace(" ", "")
    missing = [tok for tok in required_tokens if tok not in src and tok.replace(" ", "") not in lowered]
    return (False, f"missing_required_logic:{','.join(missing)}") if missing else (True, "ast_contract_pass")


def _grade_json_exact(text: str, expected: Mapping[str, Any]) -> tuple[bool, str]:
    obj = _extract_json_obj(text)
    if obj is None:
        return False, "invalid_json"
    for k, exp_v in expected.items():
        if k not in obj:
            return False, f"missing_key:{k}"
        if obj[k] != exp_v:
            return False, f"mismatch:{k}={obj[k]!r}!=expected:{exp_v!r}"
    return True, "json_exact_pass"


def _grade_needle_qa(text: str, must_contain: Sequence[str]) -> tuple[bool, str]:
    low = text.lower()
    missing = [n for n in must_contain if n.lower() not in low]
    return (False, f"missing_fact:{','.join(missing)}") if missing else (True, "document_qa_pass")


CONSTRAINED_TASK_SUITE: tuple[dict[str, Any], ...] = (
    {
        "id": "code_bugfix_clamp", "domain": "coding",
        "prompt": (
            "Fix the off-by-one bug in this Python function so it returns the inclusive count "
            "of elements in `values` between `lo` and `hi` (inclusive), raising ValueError if lo > hi. "
            "Return ONLY a Python function named `count_in_range(values, lo, hi)`:\n"
            "def count_in_range(values, lo, hi):\n    return sum(1 for x in values if lo < x < hi)"
        ),
        "grader": lambda out: _grade_python_ast_fn(out, "count_in_range", ("ValueError", "<=", "return")),
    },
    {
        "id": "code_lru_evict", "domain": "coding",
        "prompt": (
            "Write a pure Python function `select_evict_key(last_used_map)` that takes a non-empty "
            "dict mapping string keys to numeric timestamps and returns the key with the smallest "
            "timestamp (breaking ties lexicographically by key), raising ValueError if empty. "
            "Return ONLY the Python function."
        ),
        "grader": lambda out: _grade_python_ast_fn(out, "select_evict_key", ("ValueError", "min", "return")),
    },
    {
        "id": "json_incident_extract", "domain": "structured_extraction",
        "prompt": (
            "Extract the fields from this log into strict JSON with keys `service`, `error_code`, "
            "`retryable` (boolean), and `peak_mb` (integer). Return ONLY JSON.\n"
            "LOG: [2026-12-20T04:12Z] svc=vk-scheduler code=E_OOM_42 retryable=false peak_mb=14820"
        ),
        "grader": lambda out: _grade_json_exact(out, {"service": "vk-scheduler", "error_code": "E_OOM_42", "retryable": False, "peak_mb": 14820}),
    },
    {
        "id": "doc_needle_spec", "domain": "document_qa",
        "prompt": (
            "Read the engineering memo below and answer concisely: What is the exact maximum "
            "swap delta threshold and which superblock size is required for Q1_0?\n\n"
            "MEMO:\nSection 1: Thermal guard aborts runs if drift exceeds 8 percent.\n"
            "Section 2: Constrained-hardware runs enforce a 64 MiB maximum swap delta.\n"
            "Section 3: Every Q1_0_SB8 superblock occupies exactly 144 bytes for 16-byte alignment.\n"
            "Section 4: Tensor parallelism requires at least 40 Gbps interconnect bandwidth."
        ),
        "grader": lambda out: _grade_needle_qa(out, ("64", "144")),
    },
    {
        "id": "doc_multi_hop_budget", "domain": "document_qa",
        "prompt": (
            "A 16 GiB laptop reserves 3.0 GiB for the OS. A model uses 9.2 GiB weights, "
            "1.4 GiB KV cache, and 0.6 GiB activations. Answer with strict JSON containing "
            "`total_gib` (number rounded to 1 decimal), `safe_budget_gib` (number rounded to 1 decimal), "
            "and `fits` (boolean)."
        ),
        "grader": lambda out: _grade_json_exact(out, {"total_gib": 11.2, "safe_budget_gib": 13.0, "fits": True}),
    },
)


def _query_loopback_chat(base_url: str, *, model: str, prompt: str, max_tokens: int = 256, timeout_s: float = 45.0) -> dict[str, Any]:
    clean = base_url.strip().rstrip("/")
    if not clean.startswith(("http://127.0.0.1:", "http://localhost:", "http://[::1]:")):
        raise ValueError("constrained proof live server URL must be loopback http://")
    payload = _pb.dumps_strict_json(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": int(max_tokens), "temperature": 0.0, "stream": False},
        indent=None, sort_keys=False, ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(f"{clean}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    elapsed_s = max(1e-4, time.monotonic() - t0)
    data = json.loads(raw.decode("utf-8"))
    choices = data.get("choices") or []
    text = str((choices[0].get("message") or {}).get("content") or "") if (choices and isinstance(choices[0], dict)) else ""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
    return {"text": text, "latency_ms": round(elapsed_s * 1000.0, 2), "completion_tokens": comp_toks, "tg_tps": round(comp_toks / elapsed_s, 2)}


def run_task_suite(responder: Callable[[str], Mapping[str, Any]], *, tasks: Sequence[Mapping[str, Any]] = CONSTRAINED_TASK_SUITE) -> dict[str, Any]:
    results, latencies, tps_vals, passed = [], [], [], 0
    for task in tasks:
        t0 = time.monotonic()
        resp = responder(str(task["prompt"]))
        ok, reason = task["grader"](str(resp.get("text") or ""))
        passed += int(bool(ok))
        lat_ms = float(resp.get("latency_ms") or ((time.monotonic() - t0) * 1000.0))
        latencies.append(lat_ms)
        if resp.get("tg_tps") is not None and math.isfinite(float(resp["tg_tps"])):
            tps_vals.append(float(resp["tg_tps"]))
        results.append({"id": str(task["id"]), "domain": str(task["domain"]), "passed": bool(ok), "reason": str(reason), "latency_ms": round(lat_ms, 2)})
    total = len(tasks)
    return {
        "passed": passed, "total": total, "pass_rate_pct": round((passed / total) * 100.0, 2) if total > 0 else 0.0,
        "avg_tg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "tasks": results,
    }


def _compute_honest_verdict(*, zero_swap_gate: Mapping[str, Any], candidate_suite: Mapping[str, Any] | None, baseline_suite: Mapping[str, Any] | None) -> tuple[str, list[str]]:
    if not zero_swap_gate.get("zero_swap_verified"):
        return "REJECTED_UNSAFE", ["failed zero-swap/memory-envelope gate: " + ",".join(zero_swap_gate.get("violations") or [])]
    if candidate_suite is None:
        return "UNVERIFIED", ["task suite not executed (plan-only or dry-run)"]
    cand_q = float(candidate_suite.get("pass_rate_pct") or 0.0)
    if baseline_suite is None:
        if cand_q >= 80.0:
            return "WIN", [f"standalone task pass rate {cand_q:.1f}% with verified zero-swap envelope"]
        if cand_q >= 60.0:
            return "TRADEOFF", [f"partial standalone task pass rate {cand_q:.1f}% (below 80% bar)"]
        return "REGRESSION", [f"low standalone task pass rate {cand_q:.1f}%"]
    base_q = float(baseline_suite.get("pass_rate_pct") or 0.0)
    q_delta = round(cand_q - base_q, 2)
    cand_tps, base_tps = candidate_suite.get("avg_tg_tps"), baseline_suite.get("avg_tg_tps")
    tps_delta = prove._delta_pct(float(cand_tps) if cand_tps is not None else None, float(base_tps) if base_tps is not None else None)
    if q_delta < 0.0:
        return "REGRESSION", [f"quality regression vs baseline ({q_delta:+.1f} pp: {cand_q:.1f}% vs {base_q:.1f}%)"]
    if tps_delta is not None and tps_delta < -5.0:
        return "TRADEOFF", [f"quality gain/parity ({q_delta:+.1f} pp) at lower decode throughput ({tps_delta:+.1f}% vs smaller baseline)"]
    return "WIN", [f"quality {q_delta:+.1f} pp and zero-swap verified vs baseline"]


def build_constrained_receipt(
    *, plan: ConstrainedPlan, peak_rss_gib: float | None = None, swap_delta_mib: float | None = None,
    candidate_suite: Mapping[str, Any] | None = None, baseline_label: str | None = None,
    baseline_quant: str | None = None, baseline_params_b: float | None = None,
    baseline_suite: Mapping[str, Any] | None = None, host: autoconfig_serve.HostProfile | None = None,
    build_commit: str | None = None,
) -> dict[str, Any]:
    hw_probe, cap = host or autoconfig_serve.probe_host_profile(), silicon_receipt.make_receipt()
    zero_swap = evaluate_zero_swap_gate(plan=plan, peak_rss_gib=peak_rss_gib, swap_delta_mib=swap_delta_mib)
    verdict, notes = _compute_honest_verdict(zero_swap_gate=zero_swap, candidate_suite=candidate_suite, baseline_suite=baseline_suite)
    q_delta = round(float(candidate_suite["pass_rate_pct"]) - float(baseline_suite["pass_rate_pct"]), 2) if (candidate_suite and baseline_suite) else None
    tps_delta = prove._delta_pct(candidate_suite.get("avg_tg_tps"), baseline_suite.get("avg_tg_tps")) if (candidate_suite and baseline_suite) else None
    safe_model = re.sub(r"[^A-Za-z0-9._:@+-]", "_", plan.model_name)[:80] or "model"
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "build_commit": build_commit or prove._git_short_rev(),
        "hardware": {
            "schema": cap["schema"], "os": cap["os"], "arch": cap["arch"], "vendor": hw_probe.vendor,
            "device_id": hw_probe.device_id, "label": plan.hardware_label, "ram_gib": plan.ram_gib,
            "is_uma": plan.is_uma, "gpu_backend": cap["gpu_backend"], "npu_accelerators": cap.get("npu_accelerators", []),
            "simd_features": cap["simd_features"], "page_size_bytes": cap["page_size_bytes"],
            "support_tier": cap["support_tier"], "recommended_cmake_flags": cap["recommended_cmake_flags"],
        },
        "plan": plan.to_dict(), "memory_verification": zero_swap,
        "candidate_tasks": dict(candidate_suite) if candidate_suite is not None else None,
        "baseline": {
            "label": str(baseline_label or "smaller-q4-baseline")[:80], "quant": str(baseline_quant or "Q4_K_M"),
            "params_b": round(float(baseline_params_b), 3) if baseline_params_b is not None else None,
            "tasks": dict(baseline_suite) if baseline_suite is not None else None,
        } if (baseline_suite is not None or baseline_label is not None) else None,
        "comparison": {"quality_delta_pp": q_delta, "throughput_delta_pct": tps_delta},
        "honest_verdict": verdict, "verdict_notes": notes,
        "replay_command": f"sandrunes prove --constrained {safe_model} --params-b {plan.params_b} --quant {plan.quant} --ram-gib {plan.ram_gib} --ctx {plan.n_ctx} --kv-type {plan.kv_type}",
    }
    prove._assert_no_leaks(receipt)
    receipt["receipt_sha256"] = prove._canonical_receipt_digest(receipt)
    return receipt


def validate_constrained_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("constrained receipt must be a JSON object")
    data = dict(payload)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unsupported constrained receipt schema: {data.get('schema')!r}")
    for key in ("hardware", "plan", "memory_verification", "comparison", "honest_verdict", "replay_command", "receipt_sha256"):
        if key not in data:
            raise ValueError(f"constrained receipt missing required field: {key}")
    if data["honest_verdict"] not in HONEST_VERDICTS:
        raise ValueError(f"invalid honest_verdict: {data['honest_verdict']!r}")
    mv = data["memory_verification"]
    if not isinstance(mv, Mapping) or not isinstance(mv.get("zero_swap_verified"), bool):
        raise ValueError("memory_verification.zero_swap_verified must be a bool")
    if not mv["zero_swap_verified"] and data["honest_verdict"] != "REJECTED_UNSAFE":
        raise ValueError("inconsistent receipt: unverified zero-swap must have verdict REJECTED_UNSAFE")
    prove._assert_no_leaks(data)
    if str(data.get("receipt_sha256") or "") != prove._canonical_receipt_digest(data):
        raise ValueError("constrained receipt SHA-256 integrity check failed")
    return data


def render_constrained_card_png(receipt: Mapping[str, Any], out_path: str | Path) -> Path:
    validated = validate_constrained_receipt(receipt)
    w, h = 840, 420
    px = bytearray(w * h * 3)
    prove._fill_rect(px, w, h, 0, 0, w, h, prove._BG_SILICA)
    prove._fill_rect(px, w, h, 24, 24, w - 48, h - 48, prove._CARD_SURFACE)
    prove._fill_rect(px, w, h, 24, 24, w - 48, 4, prove._PETROL)
    prove._fill_rect(px, w, h, 24, h - 26, w - 48, 2, prove._BORDER)
    plan, model, env, mv, verdict, comp = validated["plan"], validated["plan"]["model"], validated["plan"]["envelope"], validated["memory_verification"], validated["honest_verdict"], validated["comparison"]
    prove._draw_text(px, w, h, 44, 44, "SANDRUNES CONSTRAINED PROOF", prove._INK, scale=3)
    badge_col = {"WIN": prove._CELADON, "TRADEOFF": prove._CHARTREUSE, "REGRESSION": prove._ALERT_RED, "REJECTED_UNSAFE": prove._ALERT_RED}.get(verdict, prove._INK_MUTED)
    prove._fill_rect(px, w, h, 624, 42, 172, 28, badge_col)
    prove._draw_text(px, w, h, 636, 49, verdict[:12], prove._CARD_SURFACE, scale=2)
    prove._draw_text(px, w, h, 44, 86, f"{plan['hardware']['label'][:42]} | RAM {plan['hardware']['ram_gib']}G", prove._INK_MUTED, scale=2)
    prove._draw_text(px, w, h, 44, 114, f"MODEL: {model['name'][:30]} ({model['quant']}, {model['params_b']}B, CTX {model['n_ctx']})", prove._INK, scale=2)
    prove._draw_text(px, w, h, 44, 152, f"FOOTPRINT {env['total_footprint_gib']:.2f}G / {env['safe_memory_budget_gib']:.2f}G SAFE | SWAP: {'OK' if mv['zero_swap_verified'] else 'FAIL'}"[:58], prove._PETROL, scale=2)
    prove._fill_rect(px, w, h, 44, 184, 752, 22, prove._BG_SILICA)
    util = env["total_footprint_gib"] / max(0.1, env["safe_memory_budget_gib"])
    prove._fill_rect(px, w, h, 44, 184, min(752, max(6, int(752 * min(util, 1.0)))), 22, prove._ALERT_RED if util > 1.0 else (prove._CELADON if util <= 0.85 else prove._CHARTREUSE))
    prove._draw_text(px, w, h, 44, 214, f"ENVELOPE UTILIZATION: {util * 100.0:.1f}% ({plan['verdict']})"[:58], prove._INK, scale=2)
    cand = validated.get("candidate_tasks")
    if isinstance(cand, Mapping):
        tps_s = f"{cand['avg_tg_tps']:.1f} T/S" if cand.get("avg_tg_tps") is not None else "N/A T/S"
        t_line = f"TASKS: {cand['passed']}/{cand['total']} ({cand['pass_rate_pct']:.1f}%) | {tps_s}"
    else:
        t_line = "TASKS: PLAN-ONLY (PASS --SERVER-URL FOR LIVE SUITE)"
    prove._draw_text(px, w, h, 44, 248, t_line[:58], prove._INK, scale=2)
    qd, td = comp.get("quality_delta_pp"), comp.get("throughput_delta_pct")
    if qd is not None or td is not None:
        parts = [*([] if qd is None else [f"QUALITY {qd:+.1f} PP"]), *([] if td is None else [f"SPEED {td:+.1f}%"])]
        dcol = prove._ALERT_RED if ((qd is not None and qd < 0) or (td is not None and td < 0)) else prove._CELADON
        prove._draw_text(px, w, h, 44, 282, ("VS BASELINE: " + " | ".join(parts))[:58], dcol, scale=2)
    else:
        prove._draw_text(px, w, h, 44, 282, "BASELINE: PASS --BASELINE-URL FOR HEAD-TO-HEAD Q4 CHECK", prove._INK_MUTED, scale=2)
    prove._draw_text(px, w, h, 44, 326, f"REPLAY: {validated['replay_command'][:54]}", prove._INK, scale=2)
    prove._draw_text(px, w, h, 44, 358, f"COMMIT {validated['build_commit'][:10]} | SHA256 {validated['receipt_sha256'][:16]}", prove._INK_MUTED, scale=2)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(prove._encode_rgb_png(w, h, px))
    return dest


def run_live_constrained_proof(
    *, plan: ConstrainedPlan, candidate_server_url: str, candidate_model_id: str,
    baseline_server_url: str | None = None, baseline_model_id: str | None = None,
    baseline_quant: str = "Q4_K_M", baseline_params_b: float | None = None,
    peak_rss_gib_override: float | None = None, swap_delta_mib_override: float | None = None, max_tokens: int = 256,
) -> dict[str, Any]:
    before_mem = sample_host_memory_mib()
    cand_suite = run_task_suite(lambda prompt: _query_loopback_chat(candidate_server_url, model=candidate_model_id, prompt=prompt, max_tokens=max_tokens))
    after_mem = sample_host_memory_mib()
    base_suite = run_task_suite(lambda prompt: _query_loopback_chat(baseline_server_url, model=baseline_model_id, prompt=prompt, max_tokens=max_tokens)) if (baseline_server_url and baseline_model_id) else None
    swap_delta = float(swap_delta_mib_override) if swap_delta_mib_override is not None else (
        round(max(0.0, float(after_mem["swap_used_mib"]) - float(before_mem["swap_used_mib"])), 3)
        if (before_mem["swap_used_mib"] is not None and after_mem["swap_used_mib"] is not None) else None
    )
    peak_rss = float(peak_rss_gib_override) if peak_rss_gib_override is not None else round(max(float(after_mem["process_max_rss_mib"] or 0.0) / 1024.0, plan.total_footprint_gib), 3)
    return build_constrained_receipt(
        plan=plan, peak_rss_gib=peak_rss, swap_delta_mib=swap_delta, candidate_suite=cand_suite,
        baseline_label=baseline_model_id, baseline_quant=baseline_quant if baseline_model_id else None,
        baseline_params_b=baseline_params_b, baseline_suite=base_suite,
    )


def recommend_constrained_matrix(*, ram_gib: float, vram_gib: float | None = None, is_uma: bool = True, n_ctx: int = 8192, kv_type: str = "q8_0", hardware_label: str = "Constrained Host") -> dict[str, Any]:
    candidates = (
        ("Llama/Qwen 3B", 3.0, None, "Q4_K_M"), ("Qwen/Llama 8B", 8.0, None, "Q4_K_M"),
        ("Qwen/Mistral 14B", 14.0, None, "IQ2_XS"), ("MiniCPM5/Qwen 15B-A2B MoE", 15.0, 2.5, "Q4_K_M"),
        ("Bonsai/Gemma 27B", 27.0, None, "Q1_0_SB8"), ("Gemma/Qwen 27B", 27.0, None, "IQ2_XXS"),
        ("Qwen 32B", 32.0, None, "Q1_0_SB8"), ("Llama 70B Q1_0", 70.0, None, "Q1_0_SB8"),
        ("Llama 70B Q4_K_M", 70.0, None, "Q4_K_M"),
    )
    entries = [
        estimate_constrained_plan(model_name=n, params_b=p, active_params_b=a, quant=q, ram_gib=ram_gib, vram_gib=vram_gib, is_uma=is_uma, n_ctx=n_ctx, kv_type=kv_type, hardware_label=hardware_label).to_dict()
        for n, p, a, q in candidates
    ]
    return {
        "schema": "sandrune.constrained_matrix.v1", "hardware_label": hardware_label,
        "ram_gib": round(float(ram_gib), 2), "vram_gib": round(float(vram_gib if vram_gib is not None else (ram_gib if is_uma else 0.0)), 2),
        "is_uma": bool(is_uma), "n_ctx": int(n_ctx), "kv_type": normalize_kv_type(kv_type),
        "fitting_count": sum(1 for e in entries if e["fits_zero_swap"]), "total_count": len(entries), "entries": entries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", default="Bonsai-27B-Q1_0.gguf")
    ap.add_argument("--tier", choices=sorted(HARDWARE_TIER_PRESETS), default=None)
    ap.add_argument("--params-b", type=float, default=27.0)
    ap.add_argument("--active-params-b", type=float, default=None)
    ap.add_argument("--quant", default="Q1_0_SB8")
    ap.add_argument("--ram-gib", type=float, default=None)
    ap.add_argument("--vram-gib", type=float, default=None)
    ap.add_argument("--discrete", action="store_true")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--baseline-url", default=None)
    ap.add_argument("--baseline-model", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-card", default=None)
    ap.add_argument("--verify", default=None)
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.verify:
        p = Path(args.verify)
        if p.is_symlink() or not p.is_file():
            raise SystemExit("ERROR: --verify path must be a regular non-symlink file")
        validated = validate_constrained_receipt(json.loads(p.read_text(encoding="utf-8")))
        print(_pb.dumps_strict_json({"valid": True, "schema": validated["schema"], "receipt_sha256": validated["receipt_sha256"]}, indent=None))
        return 0
    if args.tier:
        preset = HARDWARE_TIER_PRESETS[args.tier]
        ram_gib = args.ram_gib if args.ram_gib is not None else float(preset["ram_gib"])
        vram_gib = args.vram_gib if args.vram_gib is not None else float(preset["vram_gib"])
        is_uma, hw_label, headroom, swap_cap = (not args.discrete) and bool(preset["is_uma"]), str(preset["label"]), float(preset["os_headroom_gib"]), float(preset["max_swap_delta_mib"])
    else:
        hw = autoconfig_serve.probe_host_profile()
        ram_gib = args.ram_gib if args.ram_gib is not None else float(hw.total_ram_gib)
        vram_gib, is_uma, hw_label, headroom, swap_cap = args.vram_gib, (not args.discrete) and bool(hw.is_uma), hw.label, None, 64.0
    if args.matrix:
        mat = recommend_constrained_matrix(ram_gib=ram_gib, vram_gib=vram_gib, is_uma=is_uma, n_ctx=args.ctx, kv_type=args.kv_type, hardware_label=hw_label)
        print(_pb.dumps_strict_json(mat, indent=None if args.json else 2))
        return 0
    plan = estimate_constrained_plan(
        model_name=args.model, params_b=args.params_b, active_params_b=args.active_params_b, quant=args.quant,
        ram_gib=ram_gib, vram_gib=vram_gib, is_uma=is_uma, n_ctx=args.ctx, kv_type=args.kv_type,
        os_headroom_gib=headroom, max_swap_delta_mib=swap_cap, hardware_label=hw_label,
    )
    receipt = run_live_constrained_proof(plan=plan, candidate_server_url=args.server_url, candidate_model_id=args.model, baseline_server_url=args.baseline_url, baseline_model_id=args.baseline_model) if args.server_url else build_constrained_receipt(plan=plan)
    if args.out_json:
        _pb.atomic_write_json(Path(args.out_json), receipt)
    if args.out_card:
        render_constrained_card_png(receipt, args.out_card)
    print(_pb.dumps_strict_json(receipt, indent=None if args.json else 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
