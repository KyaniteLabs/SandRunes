#!/usr/bin/env python3
"""Metamorphic & Differential Graph Verification (Closes Astra M7).

Generates semantically equivalent tensor/graph transformations with independent
reference arithmetic (never mirroring broken candidate math):
  - MoE expert permutation + routing remap
  - Fused vs unfused RMSNorm + SwiGLU with genuine FP16 intermediate rounding
    and outlier activations (|x|=16384 -> large pre-SiLU gate values and real
    FP16 overflow witness when accumulating in FP16)
  - Split-prefill vs contiguous-prefill + KV cache snapshot invariance
  - Exact fused gated residual highway update from loop_ctrl_tanh.comp:33
    `dst = (cur - tanh(forget) * cur) + tanh(gain) * msg` compared against an
    independent exp-based 6-op unfused reference so replacing math.tanh fails.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import json
import math
import random
import struct
from typing import Any, Callable

SCHEMA = "sandrune.ratchet.metamorphic.v1"


def _f16(x: float) -> float:
    """Round a Python float to IEEE-754 binary16 (returning +-inf on overflow > 65504)."""
    if not math.isfinite(x):
        return x
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _matvec(w: list[list[float]], x: list[float]) -> list[float]:
    return [_dot(row, x) for row in w]


def _silu(x: float) -> float:
    if not math.isfinite(x):
        return float("nan")
    if x >= 0.0:
        z = math.exp(-x)
        return x / (1.0 + z)
    z = math.exp(x)
    return (x * z) / (1.0 + z)


def _ref_tanh_exp(x: float) -> float:
    """Independent exp-based tanh reference (never shares math.tanh with candidate)."""
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    e2 = math.exp(2.0 * x)
    return (e2 - 1.0) / (e2 + 1.0)


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    worst = 0.0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            return float("inf")
        worst = max(worst, abs(x - y))
    return worst


def check_moe_expert_permutation_invariance(
    *,
    n_experts: int = 8,
    top_k: int = 2,
    dim: int = 16,
    seed: int = 20261228,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Permuting expert storage + routing indices must yield identical MoE outputs."""
    rng = random.Random(seed)
    x = [rng.uniform(-2.0, 2.0) for _ in range(dim)]
    experts = [[[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(dim)] for _ in range(n_experts)]
    chosen = rng.sample(range(n_experts), top_k)
    raw_w = [rng.uniform(0.1, 1.0) for _ in range(top_k)]
    sw = sum(raw_w)
    weights = [w / sw for w in raw_w]

    def _run_moe(exp_bank: list[list[list[float]]], idx_list: list[int], w_list: list[float]) -> list[float]:
        acc = [0.0] * dim
        for ei, wi in zip(idx_list, w_list):
            y = _matvec(exp_bank[ei], x)
            for j in range(dim):
                acc[j] += wi * y[j]
        return acc

    ref = _run_moe(experts, chosen, weights)
    perm = list(range(n_experts))
    rng.shuffle(perm)
    inv_perm = {old_idx: new_idx for new_idx, old_idx in enumerate(perm)}
    perm_experts = [experts[old_idx] for old_idx in perm]
    perm_chosen = [inv_perm[c] for c in chosen]
    got = _run_moe(perm_experts, perm_chosen, weights)
    diff = _max_abs_diff(ref, got)
    ok = math.isfinite(diff) and diff <= tol
    return {"name": "moe_expert_permutation", "ok": ok, "max_abs_diff": diff, "tol": tol}


def check_fused_vs_unfused_swiglu_and_rmsnorm(
    *,
    dim: int = 32,
    seed: int = 20261229,
    tol: float = 1e-5,
    include_outliers: bool = True,
    candidate_fp16_accumulate: bool = False,
) -> dict[str, Any]:
    """Verify fused RMSNorm+SwiGLU equivalence with real FP16 intermediate rounding & outliers.

    When include_outliers=True, x includes |x|=16384.0 AND large scale weights so:
      - Pre-SiLU gate activations reach > 10.0 (not attenuated to ~1.2).
      - Pure FP16 accumulation (`candidate_fp16_accumulate=True`) genuinely overflows
        in binary16 (> 65504.0 -> Inf/NaN), proving the detector catches FP16 overflow.
      - Overflow-safe FP32 accumulation (`candidate_fp16_accumulate=False`) with FP16
        weight/activation staging remains finite and matches the FP32 reference.
    """
    rng = random.Random(seed)
    x = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
    g_w = [rng.uniform(0.5, 1.5) for _ in range(dim)]
    gate_w = [[_f16(rng.uniform(-0.5, 0.5)) for _ in range(dim)] for _ in range(dim)]
    up_w = [[_f16(rng.uniform(-0.5, 0.5)) for _ in range(dim)] for _ in range(dim)]
    if include_outliers and dim >= 4:
        x[0] = 16384.0
        x[1] = -16384.0
        x[2] = 1e-6
        x[3] = -0.0
        # Large RMSNorm gamma on outlier channels ensures pre-SiLU gate hits >= 12.0.
        g_w[0] = 8.0
        g_w[1] = 8.0
        gate_w[0][0] = _f16(0.75)
        gate_w[0][1] = _f16(-0.75)
        up_w[0][0] = _f16(0.5)
        up_w[0][1] = _f16(-0.5)
    eps = 1e-5

    # Unfused FP32 reference
    inv_rms = 1.0 / math.sqrt(sum(v * v for v in x) / dim + eps)
    normed = [v * inv_rms * w for v, w in zip(x, g_w)]
    gate_ref = _matvec(gate_w, normed)
    up_ref = _matvec(up_w, normed)
    ref = [_silu(g) * u for g, u in zip(gate_ref, up_ref)]
    max_abs_gate = max(abs(g) for g in gate_ref)

    # Candidate path
    if candidate_fp16_accumulate:
        # Simulate buggy pure-FP16 accumulation (sum(f16(v)*f16(v)) overflows 65504 on |x|=16384).
        sq_acc = _f16(0.0)
        for v in x:
            sq_acc = _f16(sq_acc + _f16(_f16(v) * _f16(v)))
        inv_rms_c = _f16(1.0 / math.sqrt(sq_acc / dim + eps)) if math.isfinite(sq_acc) else 0.0
        got = []
        for grow, urow in zip(gate_w, up_w):
            g_acc = _f16(0.0)
            u_acc = _f16(0.0)
            for v, gw_s, gr, ur in zip(x, g_w, grow, urow):
                # Naive FP16 staging of raw activation * gamma before inv_rms overflows 65504.
                scaled = _f16(_f16(_f16(v) * _f16(gw_s)) * inv_rms_c)
                g_acc = _f16(g_acc + _f16(gr * scaled))
                u_acc = _f16(u_acc + _f16(ur * scaled))
            got.append(_f16(_silu(g_acc) * u_acc))
    else:
        # Overflow-safe FP32 accumulator with FP16 weight temporaries.
        scale_x = [v * inv_rms for v in x]
        got = [
            _silu(sum(float(gw) * (sw * sx) for gw, sw, sx in zip(grow, g_w, scale_x)))
            * sum(float(uw) * (sw * sx) for uw, sw, sx in zip(urow, g_w, scale_x))
            for grow, urow in zip(gate_w, up_w)
        ]

    overflow_detected = any(not math.isfinite(v) for v in got)
    diff = _max_abs_diff(ref, got)
    ok = (not overflow_detected) and math.isfinite(diff) and diff <= tol and (not include_outliers or max_abs_gate >= 5.0)
    return {
        "name": "fused_vs_unfused_rmsnorm_swiglu_outliers",
        "ok": ok,
        "max_abs_diff": diff,
        "max_abs_gate": round(max_abs_gate, 4),
        "overflow_detected": overflow_detected,
        "tol": tol,
    }


def check_split_vs_contiguous_prefill_kv_invariance(
    *,
    seq_len: int = 12,
    split_at: int = 5,
    dim: int = 8,
    seed: int = 20261230,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Split-prefill [0:split_at] + [split_at:seq_len] with KV cache must match contiguous causal attention."""
    rng = random.Random(seed)
    qs = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(seq_len)]
    ks = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(seq_len)]
    vs = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(seq_len)]
    scale = 1.0 / math.sqrt(dim)

    def _causal_step(q: list[float], k_cache: list[list[float]], v_cache: list[list[float]]) -> list[float]:
        scores = [_dot(q, k) * scale for k in k_cache]
        mx = max(scores)
        exps = [math.exp(s - mx) for s in scores]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        out = [0.0] * dim
        for p, v in zip(probs, v_cache):
            for j in range(dim):
                out[j] += p * v[j]
        return out

    full_out = [_causal_step(qs[t], ks[: t + 1], vs[: t + 1]) for t in range(seq_len)]

    k_cache: list[list[float]] = []
    v_cache: list[list[float]] = []
    split_out: list[list[float]] = []
    for t in range(split_at):
        k_cache.append(list(ks[t]))
        v_cache.append(list(vs[t]))
        split_out.append(_causal_step(qs[t], k_cache, v_cache))
    snapshot = json.dumps({"k": k_cache, "v": v_cache})
    restored = json.loads(snapshot)
    k_rest, v_rest = restored["k"], restored["v"]
    for t in range(split_at, seq_len):
        k_rest.append(list(ks[t]))
        v_rest.append(list(vs[t]))
        split_out.append(_causal_step(qs[t], k_rest, v_rest))

    worst = max(_max_abs_diff(a, b) for a, b in zip(full_out, split_out))
    ok = math.isfinite(worst) and worst <= tol
    return {"name": "split_prefill_and_kv_snapshot_invariance", "ok": ok, "max_abs_diff": worst, "tol": tol}


def _default_fused_loop_ctrl_tanh(c: float, forget_raw: float, gain_raw: float, msg: float) -> float:
    """Fused loop_ctrl_tanh.comp:33 expression: (c - tanh(forget) * c) + tanh(gain) * msg."""
    f = math.tanh(forget_raw)
    g = math.tanh(gain_raw)
    return (c - f * c) + g * msg


def check_strided_vs_contiguous_loop_ctrl_tanh(
    *,
    rows: int = 17,
    cols: int = 33,
    stride: int = 40,
    seed: int = 20261231,
    tol: float = 1e-12,
    candidate_fn: Callable[[float, float, float, float], float] | None = None,
) -> dict[str, Any]:
    """Verify fused LOOP_CTRL_TANH highway update against independent exp-based 6-op unfused graph.

    Uses independent `_ref_tanh_exp` so mutating `math.tanh` or breaking the candidate
    fused formula immediately fails the differential check.
    """
    rng = random.Random(seed)
    size = rows * stride
    cur_buf = [rng.uniform(-4.0, 4.0) for _ in range(size)]
    forget_buf = [rng.uniform(-3.0, 3.0) for _ in range(size)]
    gain_buf = [rng.uniform(-3.0, 3.0) for _ in range(size)]
    msg_buf = [rng.uniform(-4.0, 4.0) for _ in range(size)]

    cand = candidate_fn or _default_fused_loop_ctrl_tanh

    # Independent unfused 6-op reference on materialized contiguous tensors.
    ref_out: list[float] = []
    cand_out: list[float] = []
    for r in range(rows):
        base = r * stride
        for c_idx in range(cols):
            idx = base + c_idx
            c_v, f_v, g_v, m_v = cur_buf[idx], forget_buf[idx], gain_buf[idx], msg_buf[idx]
            n0 = _ref_tanh_exp(f_v)
            n1 = n0 * c_v
            n2 = c_v - n1
            n3 = _ref_tanh_exp(g_v)
            n4 = n3 * m_v
            n5 = n2 + n4
            ref_out.append(n5)
            cand_out.append(float(cand(c_v, f_v, g_v, m_v)))

    diff = _max_abs_diff(ref_out, cand_out)
    ok = math.isfinite(diff) and diff <= tol
    return {"name": "strided_vs_contiguous_loop_ctrl_tanh", "ok": ok, "max_abs_diff": diff, "tol": tol}


def run_metamorphic_suite() -> dict[str, Any]:
    """Run all metamorphic differential checks and return a structured report."""
    checks = [
        check_moe_expert_permutation_invariance(),
        check_fused_vs_unfused_swiglu_and_rmsnorm(),
        check_split_vs_contiguous_prefill_kv_invariance(),
        check_strided_vs_contiguous_loop_ctrl_tanh(),
    ]
    return {
        "schema": SCHEMA,
        "ok": all(c["ok"] for c in checks),
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
    }


def main() -> int:
    res = run_metamorphic_suite()
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
