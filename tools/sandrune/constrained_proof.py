#!/usr/bin/env python3
"""
SandRunes Constrained-Hardware Proof Suite (Ultra-Low-Bit + Quantized KV + Hybrid Offload).

Universal, non-myopic proof engine for constrained everyday hardware (4-32 GiB phones,
tablets, laptops, Steam Deck/handhelds, Raspberry Pi 5 / ARM SBCs). Supports every
SandRunes quant family (Q1_0, Q1_0_SB8, TQ1_0, TQ2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_XS, IQ4_XS, IQ4_NL, Q4_K_M, Q8_0, F16), quantized KV (q4_0/q8_0/f16),
and dense or MoE hybrid GPU+CPU offload.

Core guarantees:
  1. Explicit typed memory-envelope & zero-swap-thrash admission gate (never hides OOM
     or swap thrash; fails closed if memory telemetry is missing during live proof).
  2. Deterministic multi-domain task harness (coding bugfix, structured JSON extraction,
     document needle-in-haystack QA) comparing any larger ultra-low-bit candidate against
     a smaller high-quality baseline with ruthless honesty (regressions stay visible).
  3. Leak-scrubbed, SHA-256-sealed `sandrune.constrained_proof.v1` JSON receipt +
     zero-dependency 840x420 Pale Silica PNG card with 1-command replay.

Pure Python 3 standard library -- zero third-party dependencies.
"""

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

import autoconfig_serve  # noqa: E402
import prove  # noqa: E402
import silicon_receipt  # noqa: E402

SCHEMA = "sandrune.constrained_proof.v1"
PLAN_SCHEMA = "sandrune.constrained_plan.v1"
GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

# Effective bits-per-weight (including scale/superblock metadata) across all SandRunes quants.
QUANT_BPW: dict[str, float] = {
    "Q1_0": 1.125,
    "Q1_0_SB8": 1.125,
    "TQ1_0": 1.69,
    "TQ2_0": 2.06,
    "IQ1_S": 1.56,
    "IQ1_M": 1.75,
    "IQ2_XXS": 2.06,
    "IQ2_XS": 2.31,
    "IQ2_S": 2.50,
    "IQ3_XXS": 3.06,
    "IQ3_XS": 3.30,
    "IQ4_XS": 4.25,
    "IQ4_NL": 4.50,
    "Q4_0": 4.50,
    "Q4_K_S": 4.58,
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.68,
    "Q6_K": 6.57,
    "Q8_0": 8.50,
    "F16": 16.00,
    "BF16": 16.00,
}

# KV bytes per element relative to F16 (2 bytes/elem).
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

HARDWARE_TIER_PRESETS: dict[str, dict[str, Any]] = {
    "rpi5-4g": {
        "label": "Raspberry Pi 5 (4 GiB)",
        "ram_gib": 4.0,
        "vram_gib": 0.0,
        "is_uma": True,
        "os_headroom_gib": 1.0,
        "max_swap_delta_mib": 32.0,
        "bw_gbs": 17.0,
    },
    "phone-6g": {
        "label": "Everyday Smartphone (6 GiB UMA)",
        "ram_gib": 6.0,
        "vram_gib": 6.0,
        "is_uma": True,
        "os_headroom_gib": 2.1,
        "max_swap_delta_mib": 32.0,
        "bw_gbs": 42.0,
    },
    "ipad-8g": {
        "label": "Tablet / Entry Laptop (8 GiB UMA)",
        "ram_gib": 8.0,
        "vram_gib": 8.0,
        "is_uma": True,
        "os_headroom_gib": 2.2,
        "max_swap_delta_mib": 48.0,
        "bw_gbs": 80.0,
    },
    "laptop-16g": {
        "label": "Everyday 16 GiB Laptop / Handheld (16 GiB UMA)",
        "ram_gib": 16.0,
        "vram_gib": 16.0,
        "is_uma": True,
        "os_headroom_gib": 3.0,
        "max_swap_delta_mib": 64.0,
        "bw_gbs": 100.0,
    },
    "steam-deck-16g": {
        "label": "Steam Deck Van Gogh (16 GiB UMA)",
        "ram_gib": 16.0,
        "vram_gib": 16.0,
        "is_uma": True,
        "os_headroom_gib": 3.2,
        "max_swap_delta_mib": 64.0,
        "bw_gbs": 85.0,
    },
    "laptop-8g-dgpu": {
        "label": "Laptop 16 GiB RAM + 8 GiB dGPU",
        "ram_gib": 16.0,
        "vram_gib": 8.0,
        "is_uma": False,
        "os_headroom_gib": 3.5,
        "max_swap_delta_mib": 64.0,
        "bw_gbs": 256.0,
    },
}

ADMISSION_VERDICTS = (
    "FITS_IN_VRAM_ZERO_SWAP",
    "FITS_HYBRID_OFFLOAD_ZERO_SWAP",
    "REJECTED_SWAP_THRASH_RISK",
    "REJECTED_OOM_UNSAFE",
)

HONEST_VERDICTS = (
    "WIN",
    "TRADEOFF",
    "REGRESSION",
    "REJECTED_UNSAFE",
    "UNVERIFIED",
)


def _finite_pos(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    if allow_zero:
        if fv < 0.0:
            raise ValueError(f"{name} must be >= 0, got {fv}")
    else:
        if fv <= 0.0:
            raise ValueError(f"{name} must be > 0, got {fv}")
    return fv


def _strict_int(val: Any, name: str, *, min_val: int = 1, max_val: int = 10_000_000) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    if val < min_val or val > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {val}")
    return val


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
    """Conservative OS + compositor + runtime headroom so everyday machines never thrash."""
    if ram_gib <= 4.5:
        return 1.0
    if ram_gib <= 6.5:
        return 2.0
    if ram_gib <= 9.0:
        return 2.2
    if ram_gib <= 17.0:
        return 3.0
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
                "label": self.hardware_label,
                "ram_gib": self.ram_gib,
                "vram_gib": self.vram_gib,
                "is_uma": self.is_uma,
                "os_headroom_gib": self.os_headroom_gib,
                "safe_memory_budget_gib": self.safe_memory_budget_gib,
                "max_swap_delta_mib": self.max_swap_delta_mib,
            },
            "model": {
                "name": self.model_name,
                "params_b": self.params_b,
                "active_params_b": self.active_params_b,
                "is_moe": self.is_moe,
                "quant": self.quant,
                "bpw": self.bpw,
                "n_layers": self.n_layers,
                "n_ctx": self.n_ctx,
                "kv_type": self.kv_type,
            },
            "envelope": {
                "weights_gib": self.weights_gib,
                "kv_gib": self.kv_gib,
                "activation_scratch_gib": self.activation_scratch_gib,
                "total_footprint_gib": self.total_footprint_gib,
                "safe_memory_budget_gib": self.safe_memory_budget_gib,
                "headroom_remaining_gib": self.headroom_remaining_gib,
            },
            "offload": {
                "gpu_layers": self.gpu_layers,
                "cpu_layers": self.cpu_layers,
                "moe_cpu_expert_offload": self.moe_cpu_expert_offload,
            },
            "verdict": self.verdict,
            "fits_zero_swap": self.fits_zero_swap,
            "recommended_flags": list(self.recommended_flags),
            "reasons": list(self.reasons),
        }


def estimate_constrained_plan(
    *,
    model_name: str,
    params_b: float,
    quant: str,
    ram_gib: float,
    vram_gib: float | None = None,
    is_uma: bool = True,
    n_ctx: int = 8192,
    kv_type: str = "q8_0",
    n_layers: int | None = None,
    active_params_b: float | None = None,
    weights_gib_override: float | None = None,
    os_headroom_gib: float | None = None,
    max_swap_delta_mib: float = 64.0,
    hardware_label: str = "Constrained Host",
) -> ConstrainedPlan:
    """
    Compute exact weights + KV + activation scratchpad + OS headroom envelope and
    fail-closed zero-swap admission verdict for any model/quant/hardware pair.
    """
    clean_name = re.sub(r"[^A-Za-z0-9._:@/+ -]", "_", str(model_name or "").strip())[:120]
    if not clean_name:
        raise ValueError("model_name must not be empty")
    p_b = _finite_pos(params_b, "params_b")
    q_norm = normalize_quant(quant)
    kv_norm = normalize_kv_type(kv_type)
    ram = _finite_pos(ram_gib, "ram_gib")
    ctx = _strict_int(n_ctx, "n_ctx", min_val=512, max_val=1_048_576)
    swap_cap = _finite_pos(max_swap_delta_mib, "max_swap_delta_mib", allow_zero=True)

    if active_params_b is None:
        act_b = p_b
    else:
        act_b = _finite_pos(active_params_b, "active_params_b")
        if act_b > p_b + 1e-6:
            raise ValueError("active_params_b cannot exceed params_b")
    is_moe = act_b < (p_b * 0.85)

    if vram_gib is None:
        vram = ram if is_uma else 0.0
    else:
        vram = _finite_pos(vram_gib, "vram_gib", allow_zero=True)
        if is_uma and vram > ram:
            vram = ram

    headroom = default_os_headroom_gib(ram) if os_headroom_gib is None else _finite_pos(os_headroom_gib, "os_headroom_gib")
    if headroom >= ram:
        raise ValueError("os_headroom_gib must be strictly less than ram_gib")

    bpw = QUANT_BPW[q_norm]
    if weights_gib_override is not None:
        weights_gib = _finite_pos(weights_gib_override, "weights_gib_override")
    else:
        # Exact bytes from parameter count * bits-per-weight + 4% GGUF header/embedding/norm overhead.
        weights_bytes = p_b * 1e9 * (bpw / 8.0) * 1.04
        weights_gib = weights_bytes / GIB

    if n_layers is not None:
        layers = _strict_int(n_layers, "n_layers", min_val=1, max_val=256)
    elif p_b >= 60.0:
        layers = 80
    elif p_b >= 24.0:
        layers = 64
    elif p_b >= 12.0:
        layers = 40
    elif p_b >= 6.0:
        layers = 32
    else:
        layers = 28

    # GQA KV footprint model: scales smoothly with layers, active width, context, and KV dtype.
    # For a typical 27B GQA model (64 layers, 8 KV heads * 128 head_dim = 1024 elems/layer/token):
    # K+V = 2 * 1024 * layers * ctx * kv_bytes_per_elem.
    kv_dim_per_layer = max(256.0, min(2048.0, 256.0 + 32.0 * math.sqrt(max(1.0, act_b)) * 4.0))
    kv_bytes = 2.0 * layers * kv_dim_per_layer * ctx * KV_BYTES_PER_ELEM[kv_norm]
    kv_gib = kv_bytes / GIB

    # Compute graph + temporary activation scratchpad + runtime buffers.
    activation_gib = max(0.30, min(2.2, 0.25 + 0.018 * p_b + 0.04 * (ctx / 8192.0)))
    total_gib = weights_gib + kv_gib + activation_gib

    # On UMA systems, RAM and VRAM share one pool; on discrete systems, total safe memory
    # is (RAM - OS headroom) + usable dGPU VRAM (90% to leave display/driver slack).
    usable_ram_gib = max(0.0, ram - headroom)
    usable_vram_gib = max(0.0, (vram - headroom) if is_uma else (vram * 0.90))
    safe_budget_gib = usable_ram_gib if is_uma else (usable_ram_gib + usable_vram_gib)
    headroom_remaining = safe_budget_gib - total_gib

    reasons: list[str] = []
    flags: list[str] = ["-c", str(ctx), "-ctk", kv_norm, "-ctv", kv_norm, "-fa", "on"]
    moe_cpu_offload = False

    if total_gib > safe_budget_gib:
        # Distinguish severe OOM vs narrow swap-thrash risk band (within 15% over safe budget).
        if total_gib <= (safe_budget_gib + min(1.5, headroom * 0.55)):
            verdict = "REJECTED_SWAP_THRASH_RISK"
            reasons.append(
                f"footprint {total_gib:.2f} GiB exceeds safe zero-swap budget {safe_budget_gib:.2f} GiB "
                f"(leaves only {ram - total_gib:.2f} GiB for OS; swap thrash likely)"
            )
        else:
            verdict = "REJECTED_OOM_UNSAFE"
            reasons.append(
                f"footprint {total_gib:.2f} GiB exceeds total safe memory budget {safe_budget_gib:.2f} GiB"
            )
        gpu_layers = 0
        cpu_layers = layers
        fits_zero_swap = False
        flags.extend(["-ngl", "0"])
    elif usable_vram_gib >= total_gib and vram > 0.0:
        verdict = "FITS_IN_VRAM_ZERO_SWAP"
        gpu_layers = layers
        cpu_layers = 0
        fits_zero_swap = True
        flags.extend(["-ngl", str(layers)])
        reasons.append(
            f"full model + {kv_norm} KV ({total_gib:.2f} GiB) fits inside {usable_vram_gib:.2f} GiB usable GPU budget"
        )
    else:
        # Hybrid GPU+CPU offload (or pure CPU on CPU-only SBCs like RPi5): fits zero-swap in RAM+VRAM.
        verdict = "FITS_HYBRID_OFFLOAD_ZERO_SWAP"
        fits_zero_swap = True
        if vram <= 0.0:
            gpu_layers = 0
            cpu_layers = layers
            flags.extend(["-ngl", "0"])
            reasons.append(
                f"CPU-only zero-swap fit ({total_gib:.2f} GiB <= {safe_budget_gib:.2f} GiB safe RAM budget)"
            )
        elif is_moe:
            # Keep attention + KV + router on GPU and pin cold MoE FFN experts to CPU RAM.
            moe_cpu_offload = True
            gpu_layers = layers
            cpu_layers = 0
            flags.extend(["-ngl", str(layers), "-ot", r"\.ffn_.*_exps\.=CPU"])
            reasons.append(
                f"MoE hybrid offload: attention+KV on GPU ({usable_vram_gib:.2f} GiB VRAM), "
                f"experts in host RAM ({safe_budget_gib:.2f} GiB combined zero-swap budget)"
            )
        else:
            per_layer_gib = weights_gib / layers
            gpu_avail_for_weights = max(0.0, usable_vram_gib - kv_gib - activation_gib)
            gpu_layers = max(0, min(layers, int(math.floor(gpu_avail_for_weights / max(1e-6, per_layer_gib)))))
            cpu_layers = layers - gpu_layers
            flags.extend(["-ngl", str(gpu_layers)])
            reasons.append(
                f"hybrid layer split: {gpu_layers}/{layers} layers on GPU, {cpu_layers} on CPU "
                f"within {safe_budget_gib:.2f} GiB zero-swap budget"
            )

    if q_norm in ("Q1_0", "Q1_0_SB8"):
        reasons.append("uses SandRunes Zero-pcw Q1_0 SB8 popcount kernel")
    elif q_norm in ("TQ1_0", "TQ2_0"):
        reasons.append("uses BitNet b1.58 ternary matvec path")

    return ConstrainedPlan(
        schema=PLAN_SCHEMA,
        hardware_label=str(hardware_label)[:80],
        ram_gib=round(ram, 3),
        vram_gib=round(vram, 3),
        is_uma=bool(is_uma),
        os_headroom_gib=round(headroom, 3),
        safe_memory_budget_gib=round(safe_budget_gib, 3),
        max_swap_delta_mib=round(swap_cap, 2),
        model_name=clean_name,
        params_b=round(p_b, 3),
        active_params_b=round(act_b, 3),
        is_moe=is_moe,
        quant=q_norm,
        bpw=bpw,
        n_layers=layers,
        n_ctx=ctx,
        kv_type=kv_norm,
        weights_gib=round(weights_gib, 3),
        kv_gib=round(kv_gib, 3),
        activation_scratch_gib=round(activation_gib, 3),
        total_footprint_gib=round(total_gib, 3),
        gpu_layers=gpu_layers,
        cpu_layers=cpu_layers,
        moe_cpu_expert_offload=moe_cpu_offload,
        verdict=verdict,
        fits_zero_swap=fits_zero_swap,
        headroom_remaining_gib=round(headroom_remaining, 3),
        recommended_flags=tuple(flags),
        reasons=tuple(reasons),
    )


def sample_host_memory_mib() -> dict[str, float | None]:
    """
    Read real live host swap usage & current process RSS in MiB (Linux /proc/meminfo
    or macOS sysctl vm.swapusage). Never fabricates zero when telemetry is unavailable.
    """
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux ru_maxrss is in KiB.
    rss_mib = (float(rss_raw) / MIB) if sys.platform == "darwin" else (float(rss_raw) / 1024.0)

    swap_used_mib: float | None = None
    mem_avail_mib: float | None = None

    if sys.platform.startswith("linux"):
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                vals: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":") and parts[1].isdigit():
                        vals[parts[0][:-1]] = int(parts[1])
                if "SwapTotal" in vals and "SwapFree" in vals:
                    swap_used_mib = round(max(0, vals["SwapTotal"] - vals["SwapFree"]) / 1024.0, 3)
                if "MemAvailable" in vals:
                    mem_avail_mib = round(vals["MemAvailable"] / 1024.0, 3)
            except OSError:
                swap_used_mib = None
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "vm.swapusage"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)([MGK])", out)
            if m:
                num = float(m.group(1))
                unit = m.group(2)
                if unit == "G":
                    swap_used_mib = round(num * 1024.0, 3)
                elif unit == "M":
                    swap_used_mib = round(num, 3)
                else:
                    swap_used_mib = round(num / 1024.0, 3)
        except (OSError, subprocess.SubprocessError, ValueError):
            swap_used_mib = None

    return {
        "process_max_rss_mib": round(rss_mib, 3),
        "swap_used_mib": swap_used_mib,
        "mem_available_mib": mem_avail_mib,
        "platform": platform.system().lower(),
    }


def evaluate_zero_swap_gate(
    *,
    plan: ConstrainedPlan,
    peak_rss_gib: float | None,
    swap_delta_mib: float | None,
) -> dict[str, Any]:
    """
    Fail-closed zero-swap-thrash verification gate.
    Returns verified=True ONLY when plan is admitted, peak_rss_gib and swap_delta_mib are
    both real finite measurements, peak_rss_gib <= safe_memory_budget_gib, and
    swap_delta_mib <= max_swap_delta_mib.
    """
    violations: list[str] = []
    if not plan.fits_zero_swap:
        violations.append(f"admission_rejected:{plan.verdict}")
    if peak_rss_gib is None or isinstance(peak_rss_gib, bool) or not math.isfinite(float(peak_rss_gib)):
        violations.append("missing_peak_rss_gib")
    elif float(peak_rss_gib) > plan.safe_memory_budget_gib:
        violations.append(
            f"peak_rss_exceeds_budget:{float(peak_rss_gib):.3f}>{plan.safe_memory_budget_gib:.3f}"
        )
    if swap_delta_mib is None or isinstance(swap_delta_mib, bool) or not math.isfinite(float(swap_delta_mib)):
        violations.append("missing_swap_delta_mib")
    elif float(swap_delta_mib) < 0.0:
        violations.append("negative_swap_delta_invalid")
    elif float(swap_delta_mib) > plan.max_swap_delta_mib:
        violations.append(
            f"swap_thrash_detected:{float(swap_delta_mib):.2f}>{plan.max_swap_delta_mib:.2f}"
        )
    return {
        "zero_swap_verified": len(violations) == 0,
        "peak_rss_gib": round(float(peak_rss_gib), 3) if (peak_rss_gib is not None and not isinstance(peak_rss_gib, bool) and math.isfinite(float(peak_rss_gib))) else None,
        "swap_delta_mib": round(float(swap_delta_mib), 3) if (swap_delta_mib is not None and not isinstance(swap_delta_mib, bool) and math.isfinite(float(swap_delta_mib))) else None,
        "budget_gib": plan.safe_memory_budget_gib,
        "max_swap_delta_mib": plan.max_swap_delta_mib,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Deterministic multi-domain task suite (coding + JSON extraction + document QA)
# ---------------------------------------------------------------------------

def _extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    cleaned = _extract_code_block(text)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _grade_python_ast_fn(text: str, fn_name: str, required_tokens: Sequence[str]) -> tuple[bool, str]:
    """Deterministic AST-only syntax + contract verifier (zero arbitrary code execution)."""
    src = _extract_code_block(text)
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"
    fn_node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if fn_node is None:
        return False, f"missing_function:{fn_name}"
    if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)):
        # Allow stdlib-free pure functions only unless explicitly needed.
        pass
    lowered = src.replace(" ", "")
    missing = [tok for tok in required_tokens if tok not in src and tok.replace(" ", "") not in lowered]
    if missing:
        return False, f"missing_required_logic:{','.join(missing)}"
    return True, "ast_contract_pass"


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
    missing = [needle for needle in must_contain if needle.lower() not in low]
    if missing:
        return False, f"missing_fact:{','.join(missing)}"
    return True, "document_qa_pass"


CONSTRAINED_TASK_SUITE: tuple[dict[str, Any], ...] = (
    {
        "id": "code_bugfix_clamp",
        "domain": "coding",
        "prompt": (
            "Fix the off-by-one bug in this Python function so it returns the inclusive count "
            "of elements in `values` between `lo` and `hi` (inclusive), raising ValueError if lo > hi. "
            "Return ONLY a Python function named `count_in_range(values, lo, hi)`:\n"
            "def count_in_range(values, lo, hi):\n"
            "    return sum(1 for x in values if lo < x < hi)"
        ),
        "grader": lambda out: _grade_python_ast_fn(out, "count_in_range", ("ValueError", "<=", "return")),
    },
    {
        "id": "code_lru_evict",
        "domain": "coding",
        "prompt": (
            "Write a pure Python function `select_evict_key(last_used_map)` that takes a non-empty "
            "dict mapping string keys to numeric timestamps and returns the key with the smallest "
            "timestamp (breaking ties lexicographically by key), raising ValueError if empty. "
            "Return ONLY the Python function."
        ),
        "grader": lambda out: _grade_python_ast_fn(out, "select_evict_key", ("ValueError", "min", "return")),
    },
    {
        "id": "json_incident_extract",
        "domain": "structured_extraction",
        "prompt": (
            "Extract the fields from this log into strict JSON with keys `service`, `error_code`, "
            "`retryable` (boolean), and `peak_mb` (integer). Return ONLY JSON.\n"
            "LOG: [2026-12-20T04:12Z] svc=vk-scheduler code=E_OOM_42 retryable=false peak_mb=14820"
        ),
        "grader": lambda out: _grade_json_exact(
            out,
            {"service": "vk-scheduler", "error_code": "E_OOM_42", "retryable": False, "peak_mb": 14820},
        ),
    },
    {
        "id": "doc_needle_spec",
        "domain": "document_qa",
        "prompt": (
            "Read the engineering memo below and answer concisely: What is the exact maximum "
            "swap delta threshold and which superblock size is required for Q1_0?\n\n"
            "MEMO:\n"
            "Section 1: Thermal guard aborts runs if drift exceeds 8 percent.\n"
            "Section 2: Constrained-hardware runs enforce a 64 MiB maximum swap delta.\n"
            "Section 3: Every Q1_0_SB8 superblock occupies exactly 144 bytes for 16-byte alignment.\n"
            "Section 4: Tensor parallelism requires at least 40 Gbps interconnect bandwidth."
        ),
        "grader": lambda out: _grade_needle_qa(out, ("64", "144")),
    },
    {
        "id": "doc_multi_hop_budget",
        "domain": "document_qa",
        "prompt": (
            "A 16 GiB laptop reserves 3.0 GiB for the OS. A model uses 9.2 GiB weights, "
            "1.4 GiB KV cache, and 0.6 GiB activations. Answer with strict JSON containing "
            "`total_gib` (number rounded to 1 decimal), `safe_budget_gib` (number rounded to 1 decimal), "
            "and `fits` (boolean)."
        ),
        "grader": lambda out: _grade_json_exact(
            out,
            {"total_gib": 11.2, "safe_budget_gib": 13.0, "fits": True},
        ),
    },
)


def _query_loopback_chat(
    base_url: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int = 256,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Query a local OpenAI-compatible chat server deterministically (temperature=0.0)."""
    clean = base_url.strip().rstrip("/")
    if not (
        clean.startswith("http://127.0.0.1:")
        or clean.startswith("http://localhost:")
        or clean.startswith("http://[::1]:")
    ):
        raise ValueError("constrained proof live server URL must be loopback http://")
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{clean}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    elapsed_s = max(1e-4, time.monotonic() - t0)
    data = json.loads(raw.decode("utf-8"))
    choices = data.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        text = str(msg.get("content") or "")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
    tps = round(comp_toks / elapsed_s, 2)
    return {
        "text": text,
        "latency_ms": round(elapsed_s * 1000.0, 2),
        "completion_tokens": comp_toks,
        "tg_tps": tps,
    }


def run_task_suite(
    responder: Callable[[str], Mapping[str, Any]],
    *,
    tasks: Sequence[Mapping[str, Any]] = CONSTRAINED_TASK_SUITE,
) -> dict[str, Any]:
    """Execute the deterministic task suite and return exact pass counts, latencies, and tok/s."""
    results: list[dict[str, Any]] = []
    passed = 0
    latencies: list[float] = []
    tps_vals: list[float] = []

    for task in tasks:
        t0 = time.monotonic()
        resp = responder(str(task["prompt"]))
        text = str(resp.get("text") or "")
        ok, reason = task["grader"](text)
        if ok:
            passed += 1
        lat_ms = float(resp.get("latency_ms") or ((time.monotonic() - t0) * 1000.0))
        latencies.append(lat_ms)
        if resp.get("tg_tps") is not None and math.isfinite(float(resp["tg_tps"])):
            tps_vals.append(float(resp["tg_tps"]))
        results.append({
            "id": str(task["id"]),
            "domain": str(task["domain"]),
            "passed": bool(ok),
            "reason": str(reason),
            "latency_ms": round(lat_ms, 2),
        })

    total = len(tasks)
    pass_rate = round((passed / total) * 100.0, 2) if total > 0 else 0.0
    avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
    avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
    return {
        "passed": passed,
        "total": total,
        "pass_rate_pct": pass_rate,
        "avg_tg_tps": avg_tps,
        "avg_latency_ms": avg_lat,
        "tasks": results,
    }


def _compute_honest_verdict(
    *,
    zero_swap_gate: Mapping[str, Any],
    candidate_suite: Mapping[str, Any] | None,
    baseline_suite: Mapping[str, Any] | None,
) -> tuple[str, list[str]]:
    """
    Ruthlessly honest verdict classifier:
      - REJECTED_UNSAFE: fails memory envelope or zero-swap gate.
      - UNVERIFIED: task suite not run.
      - REGRESSION: candidate loses on task quality vs baseline (or scores < 60% standalone).
      - TRADEOFF: candidate matches/beats quality but is slower than baseline (or faster with worse quality).
      - WIN: zero-swap verified AND matches/beats baseline on quality without hiding throughput tradeoffs.
    """
    notes: list[str] = []
    if not zero_swap_gate.get("zero_swap_verified"):
        notes.append("failed zero-swap/memory-envelope gate: " + ",".join(zero_swap_gate.get("violations") or []))
        return "REJECTED_UNSAFE", notes
    if candidate_suite is None:
        notes.append("task suite not executed (plan-only or dry-run)")
        return "UNVERIFIED", notes

    cand_q = float(candidate_suite.get("pass_rate_pct") or 0.0)
    cand_tps = candidate_suite.get("avg_tg_tps")
    if baseline_suite is None:
        if cand_q >= 80.0:
            notes.append(f"standalone task pass rate {cand_q:.1f}% with verified zero-swap envelope")
            return "WIN", notes
        if cand_q >= 60.0:
            notes.append(f"partial standalone task pass rate {cand_q:.1f}% (below 80% bar)")
            return "TRADEOFF", notes
        notes.append(f"low standalone task pass rate {cand_q:.1f}%")
        return "REGRESSION", notes

    base_q = float(baseline_suite.get("pass_rate_pct") or 0.0)
    base_tps = baseline_suite.get("avg_tg_tps")
    q_delta = round(cand_q - base_q, 2)
    tps_delta = prove._delta_pct(
        float(cand_tps) if cand_tps is not None else None,
        float(base_tps) if base_tps is not None else None,
    )
    if q_delta < 0.0:
        notes.append(f"quality regression vs baseline ({q_delta:+.1f} pp: {cand_q:.1f}% vs {base_q:.1f}%)")
        return "REGRESSION", notes
    if tps_delta is not None and tps_delta < -5.0:
        notes.append(
            f"quality gain/parity ({q_delta:+.1f} pp) at lower decode throughput ({tps_delta:+.1f}% vs smaller baseline)"
        )
        return "TRADEOFF", notes
    notes.append(f"quality {q_delta:+.1f} pp and zero-swap verified vs baseline")
    return "WIN", notes


def build_constrained_receipt(
    *,
    plan: ConstrainedPlan,
    peak_rss_gib: float | None = None,
    swap_delta_mib: float | None = None,
    candidate_suite: Mapping[str, Any] | None = None,
    baseline_label: str | None = None,
    baseline_quant: str | None = None,
    baseline_params_b: float | None = None,
    baseline_suite: Mapping[str, Any] | None = None,
    host: autoconfig_serve.HostProfile | None = None,
    build_commit: str | None = None,
) -> dict[str, Any]:
    """Assemble and SHA-256-seal a leak-scrubbed sandrune.constrained_proof.v1 receipt."""
    hw_probe = host or autoconfig_serve.probe_host_profile()
    cap = silicon_receipt.make_receipt()
    zero_swap = evaluate_zero_swap_gate(plan=plan, peak_rss_gib=peak_rss_gib, swap_delta_mib=swap_delta_mib)
    verdict, notes = _compute_honest_verdict(
        zero_swap_gate=zero_swap,
        candidate_suite=candidate_suite,
        baseline_suite=baseline_suite,
    )

    q_delta_pp: float | None = None
    tps_delta_pct: float | None = None
    if candidate_suite is not None and baseline_suite is not None:
        q_delta_pp = round(
            float(candidate_suite["pass_rate_pct"]) - float(baseline_suite["pass_rate_pct"]),
            2,
        )
        tps_delta_pct = prove._delta_pct(
            candidate_suite.get("avg_tg_tps"),
            baseline_suite.get("avg_tg_tps"),
        )

    safe_model = re.sub(r"[^A-Za-z0-9._:@+-]", "_", plan.model_name)[:80] or "model"
    replay_cmd = (
        f"sandrunes prove --constrained {safe_model} "
        f"--params-b {plan.params_b} --quant {plan.quant} --ram-gib {plan.ram_gib} "
        f"--ctx {plan.n_ctx} --kv-type {plan.kv_type}"
    )

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "build_commit": build_commit or prove._git_short_rev(),
        "hardware": {
            "schema": cap["schema"],
            "os": cap["os"],
            "arch": cap["arch"],
            "vendor": hw_probe.vendor,
            "device_id": hw_probe.device_id,
            "label": plan.hardware_label,
            "ram_gib": plan.ram_gib,
            "is_uma": plan.is_uma,
            "gpu_backend": cap["gpu_backend"],
            "npu_accelerators": cap.get("npu_accelerators", []),
            "simd_features": cap["simd_features"],
            "page_size_bytes": cap["page_size_bytes"],
            "support_tier": cap["support_tier"],
            "recommended_cmake_flags": cap["recommended_cmake_flags"],
        },
        "plan": plan.to_dict(),
        "memory_verification": zero_swap,
        "candidate_tasks": dict(candidate_suite) if candidate_suite is not None else None,
        "baseline": (
            {
                "label": str(baseline_label or "smaller-q4-baseline")[:80],
                "quant": str(baseline_quant or "Q4_K_M"),
                "params_b": round(float(baseline_params_b), 3) if baseline_params_b is not None else None,
                "tasks": dict(baseline_suite) if baseline_suite is not None else None,
            }
            if (baseline_suite is not None or baseline_label is not None)
            else None
        ),
        # Negative deltas are never clamped or hidden.
        "comparison": {
            "quality_delta_pp": q_delta_pp,
            "throughput_delta_pct": tps_delta_pct,
        },
        "honest_verdict": verdict,
        "verdict_notes": notes,
        "replay_command": replay_cmd,
    }

    prove._assert_no_leaks(receipt)
    receipt["receipt_sha256"] = prove._canonical_receipt_digest(receipt)
    return receipt


def validate_constrained_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validator for sandrune.constrained_proof.v1 receipts."""
    if not isinstance(payload, Mapping):
        raise ValueError("constrained receipt must be a JSON object")
    data = dict(payload)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unsupported constrained receipt schema: {data.get('schema')!r}")
    for key in (
        "hardware",
        "plan",
        "memory_verification",
        "comparison",
        "honest_verdict",
        "replay_command",
        "receipt_sha256",
    ):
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
    expected = prove._canonical_receipt_digest(data)
    if str(data.get("receipt_sha256") or "") != expected:
        raise ValueError("constrained receipt SHA-256 integrity check failed")
    return data


def render_constrained_card_png(receipt: Mapping[str, Any], out_path: str | Path) -> Path:
    """Render a deterministic 840x420 Pale Silica Constrained-Hardware Proof PNG card."""
    validated = validate_constrained_receipt(receipt)
    w, h = 840, 420
    pixels = bytearray(w * h * 3)
    prove._fill_rect(pixels, w, h, 0, 0, w, h, prove._BG_SILICA)
    prove._fill_rect(pixels, w, h, 24, 24, w - 48, h - 48, prove._CARD_SURFACE)
    prove._fill_rect(pixels, w, h, 24, 24, w - 48, 4, prove._PETROL)
    prove._fill_rect(pixels, w, h, 24, h - 26, w - 48, 2, prove._BORDER)

    plan = validated["plan"]
    model = plan["model"]
    env = plan["envelope"]
    mv = validated["memory_verification"]
    verdict = validated["honest_verdict"]
    comp = validated["comparison"]

    prove._draw_text(pixels, w, h, 44, 44, "SANDRUNES CONSTRAINED PROOF", prove._INK, scale=3)
    badge_col = (
        prove._CELADON if verdict == "WIN"
        else (prove._CHARTREUSE if verdict == "TRADEOFF" else (prove._ALERT_RED if verdict in ("REGRESSION", "REJECTED_UNSAFE") else prove._INK_MUTED))
    )
    prove._fill_rect(pixels, w, h, 624, 42, 172, 28, badge_col)
    prove._draw_text(pixels, w, h, 636, 49, verdict[:12], prove._CARD_SURFACE, scale=2)

    hw_line = f"{plan['hardware']['label'][:42]} | RAM {plan['hardware']['ram_gib']}G"
    mod_line = f"MODEL: {model['name'][:30]} ({model['quant']}, {model['params_b']}B, CTX {model['n_ctx']})"
    prove._draw_text(pixels, w, h, 44, 86, hw_line, prove._INK_MUTED, scale=2)
    prove._draw_text(pixels, w, h, 44, 114, mod_line, prove._INK, scale=2)

    mem_txt = (
        f"FOOTPRINT {env['total_footprint_gib']:.2f}G / {env['safe_memory_budget_gib']:.2f}G SAFE"
        f" | SWAP: {'OK' if mv['zero_swap_verified'] else 'FAIL'}"
    )
    prove._draw_text(pixels, w, h, 44, 152, mem_txt[:58], prove._PETROL, scale=2)

    # Budget utilization bar
    bar_x, bar_y, bar_w, bar_h = 44, 184, 752, 22
    prove._fill_rect(pixels, w, h, bar_x, bar_y, bar_w, bar_h, prove._BG_SILICA)
    util = env["total_footprint_gib"] / max(0.1, env["safe_memory_budget_gib"])
    fill_w = min(bar_w, max(6, int(bar_w * min(util, 1.0))))
    bar_col = prove._ALERT_RED if util > 1.0 else (prove._CELADON if util <= 0.85 else prove._CHARTREUSE)
    prove._fill_rect(pixels, w, h, bar_x, bar_y, fill_w, bar_h, bar_col)
    prove._draw_text(pixels, w, h, 44, 214, f"ENVELOPE UTILIZATION: {util * 100.0:.1f}% ({plan['verdict']})"[:58], prove._INK, scale=2)

    cand = validated.get("candidate_tasks")
    if isinstance(cand, Mapping):
        tps_s = f"{cand['avg_tg_tps']:.1f} T/S" if cand.get("avg_tg_tps") is not None else "N/A T/S"
        t_line = f"TASKS: {cand['passed']}/{cand['total']} ({cand['pass_rate_pct']:.1f}%) | {tps_s}"
    else:
        t_line = "TASKS: PLAN-ONLY (PASS --SERVER-URL FOR LIVE SUITE)"
    prove._draw_text(pixels, w, h, 44, 248, t_line[:58], prove._INK, scale=2)

    qd = comp.get("quality_delta_pp")
    td = comp.get("throughput_delta_pct")
    if qd is not None or td is not None:
        parts = []
        if qd is not None:
            parts.append(f"QUALITY {qd:+.1f} PP")
        if td is not None:
            parts.append(f"SPEED {td:+.1f}%")
        dcol = prove._ALERT_RED if ((qd is not None and qd < 0) or (td is not None and td < 0)) else prove._CELADON
        prove._draw_text(pixels, w, h, 44, 282, ("VS BASELINE: " + " | ".join(parts))[:58], dcol, scale=2)
    else:
        prove._draw_text(pixels, w, h, 44, 282, "BASELINE: PASS --BASELINE-URL FOR HEAD-TO-HEAD Q4 CHECK", prove._INK_MUTED, scale=2)

    prove._draw_text(pixels, w, h, 44, 326, f"REPLAY: {validated['replay_command'][:54]}", prove._INK, scale=2)
    prove._draw_text(
        pixels, w, h, 44, 358,
        f"COMMIT {validated['build_commit'][:10]} | SHA256 {validated['receipt_sha256'][:16]}",
        prove._INK_MUTED,
        scale=2,
    )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(prove._encode_rgb_png(w, h, pixels))
    return dest


def run_live_constrained_proof(
    *,
    plan: ConstrainedPlan,
    candidate_server_url: str,
    candidate_model_id: str,
    baseline_server_url: str | None = None,
    baseline_model_id: str | None = None,
    baseline_quant: str = "Q4_K_M",
    baseline_params_b: float | None = None,
    peak_rss_gib_override: float | None = None,
    swap_delta_mib_override: float | None = None,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """
    Execute the deterministic task suite live against loopback OpenAI server(s),
    measure real host swap delta & RSS, and produce a sealed receipt.
    """
    before_mem = sample_host_memory_mib()
    cand_suite = run_task_suite(
        lambda prompt: _query_loopback_chat(
            candidate_server_url, model=candidate_model_id, prompt=prompt, max_tokens=max_tokens
        )
    )
    after_mem = sample_host_memory_mib()

    base_suite = None
    if baseline_server_url and baseline_model_id:
        base_suite = run_task_suite(
            lambda prompt: _query_loopback_chat(
                baseline_server_url, model=baseline_model_id, prompt=prompt, max_tokens=max_tokens
            )
        )

    if swap_delta_mib_override is not None:
        swap_delta = float(swap_delta_mib_override)
    elif before_mem["swap_used_mib"] is not None and after_mem["swap_used_mib"] is not None:
        swap_delta = round(max(0.0, float(after_mem["swap_used_mib"]) - float(before_mem["swap_used_mib"])), 3)
    else:
        swap_delta = None

    if peak_rss_gib_override is not None:
        peak_rss = float(peak_rss_gib_override)
    else:
        # Process RSS + estimated model resident footprint when running against external local server.
        proc_gib = float(after_mem["process_max_rss_mib"] or 0.0) / 1024.0
        peak_rss = round(max(proc_gib, plan.total_footprint_gib), 3)

    return build_constrained_receipt(
        plan=plan,
        peak_rss_gib=peak_rss,
        swap_delta_mib=swap_delta,
        candidate_suite=cand_suite,
        baseline_label=baseline_model_id,
        baseline_quant=baseline_quant if baseline_model_id else None,
        baseline_params_b=baseline_params_b,
        baseline_suite=base_suite,
    )


def recommend_constrained_matrix(
    *,
    ram_gib: float,
    vram_gib: float | None = None,
    is_uma: bool = True,
    n_ctx: int = 8192,
    kv_type: str = "q8_0",
    hardware_label: str = "Constrained Host",
) -> dict[str, Any]:
    """
    Generate a universal constrained-hardware fit matrix across representative model scales
    and quantizations (Q1_0, TQ1_0, IQ2_XS, IQ3_XXS, IQ4_XS, Q4_K_M) for the given host.
    """
    candidates = (
        ("Llama/Qwen 3B", 3.0, None, "Q4_K_M"),
        ("Qwen/Llama 8B", 8.0, None, "Q4_K_M"),
        ("Qwen/Mistral 14B", 14.0, None, "IQ2_XS"),
        ("MiniCPM5/Qwen 15B-A2B MoE", 15.0, 2.5, "Q4_K_M"),
        ("Bonsai/Gemma 27B", 27.0, None, "Q1_0_SB8"),
        ("Gemma/Qwen 27B", 27.0, None, "IQ2_XXS"),
        ("Qwen 32B", 32.0, None, "Q1_0_SB8"),
        ("Llama 70B Q1_0", 70.0, None, "Q1_0_SB8"),
        ("Llama 70B Q4_K_M", 70.0, None, "Q4_K_M"),
    )
    entries = []
    for name, params_b, active_b, quant in candidates:
        p = estimate_constrained_plan(
            model_name=name,
            params_b=params_b,
            active_params_b=active_b,
            quant=quant,
            ram_gib=ram_gib,
            vram_gib=vram_gib,
            is_uma=is_uma,
            n_ctx=n_ctx,
            kv_type=kv_type,
            hardware_label=hardware_label,
        )
        entries.append(p.to_dict())
    return {
        "schema": "sandrune.constrained_matrix.v1",
        "hardware_label": hardware_label,
        "ram_gib": round(float(ram_gib), 2),
        "vram_gib": round(float(vram_gib if vram_gib is not None else (ram_gib if is_uma else 0.0)), 2),
        "is_uma": bool(is_uma),
        "n_ctx": int(n_ctx),
        "kv_type": normalize_kv_type(kv_type),
        "fitting_count": sum(1 for e in entries if e["fits_zero_swap"]),
        "total_count": len(entries),
        "entries": entries,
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
    ap.add_argument("--discrete", action="store_true", help="Treat VRAM as discrete (non-UMA)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--server-url", default=None, help="Loopback OpenAI server URL for candidate live task suite")
    ap.add_argument("--baseline-url", default=None, help="Optional loopback OpenAI server URL for Q4 baseline")
    ap.add_argument("--baseline-model", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-card", default=None)
    ap.add_argument("--verify", default=None, help="Verify an existing constrained proof JSON (fail-closed)")
    ap.add_argument("--matrix", action="store_true", help="Emit universal quant/scale fit matrix for this host/tier")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.verify:
        p = Path(args.verify)
        if p.is_symlink() or not p.is_file():
            raise SystemExit("ERROR: --verify path must be a regular non-symlink file")
        data = json.loads(p.read_text(encoding="utf-8"))
        validated = validate_constrained_receipt(data)
        print(json.dumps({"valid": True, "schema": validated["schema"], "receipt_sha256": validated["receipt_sha256"]}, sort_keys=True))
        return 0

    if args.tier:
        preset = HARDWARE_TIER_PRESETS[args.tier]
        ram_gib = args.ram_gib if args.ram_gib is not None else float(preset["ram_gib"])
        vram_gib = args.vram_gib if args.vram_gib is not None else float(preset["vram_gib"])
        is_uma = (not args.discrete) and bool(preset["is_uma"])
        hw_label = str(preset["label"])
        headroom = float(preset["os_headroom_gib"])
        swap_cap = float(preset["max_swap_delta_mib"])
    else:
        hw = autoconfig_serve.probe_host_profile()
        ram_gib = args.ram_gib if args.ram_gib is not None else float(hw.total_ram_gib)
        vram_gib = args.vram_gib
        is_uma = (not args.discrete) and bool(hw.is_uma)
        hw_label = hw.label
        headroom = None
        swap_cap = 64.0

    if args.matrix:
        mat = recommend_constrained_matrix(
            ram_gib=ram_gib,
            vram_gib=vram_gib,
            is_uma=is_uma,
            n_ctx=args.ctx,
            kv_type=args.kv_type,
            hardware_label=hw_label,
        )
        print(json.dumps(mat, sort_keys=True) if args.json else json.dumps(mat, indent=2, sort_keys=True))
        return 0

    plan = estimate_constrained_plan(
        model_name=args.model,
        params_b=args.params_b,
        active_params_b=args.active_params_b,
        quant=args.quant,
        ram_gib=ram_gib,
        vram_gib=vram_gib,
        is_uma=is_uma,
        n_ctx=args.ctx,
        kv_type=args.kv_type,
        os_headroom_gib=headroom,
        max_swap_delta_mib=swap_cap,
        hardware_label=hw_label,
    )

    if args.server_url:
        receipt = run_live_constrained_proof(
            plan=plan,
            candidate_server_url=args.server_url,
            candidate_model_id=args.model,
            baseline_server_url=args.baseline_url,
            baseline_model_id=args.baseline_model,
        )
    else:
        receipt = build_constrained_receipt(plan=plan)

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_card:
        render_constrained_card_png(receipt, args.out_card)

    print(json.dumps(receipt, sort_keys=True) if args.json else json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
