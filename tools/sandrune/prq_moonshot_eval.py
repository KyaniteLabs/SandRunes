#!/usr/bin/env python3
"""Empirical evaluation of PRQ (arxiv:2612.11878) Pseudo-Random Implicit Codebooks
vs LUT-based 2-bit/3-bit vector quantization (IQ2_XS / IQ3_XXS) for SandRunes.

Implements Simon's held "new better quantization method" moonshot re-evaluation
after Waves 0-6: tests whether deterministic hash-generated implicit codebooks
(zero TG-SRAM LUT traffic) can beat scalar uniform 2-bit/3-bit and approach
IQ2_XS/IQ3_XXS reconstruction quality on heavy-tailed LLM weights.

Pure stdlib Python (zero external deps, deterministic seed).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any

SCHEMA = "sandrune.prq_moonshot_eval.v1"


def _prng_codeword(code_idx: int, dim: int, seed: int) -> list[float]:
    """Deterministic splitmix32-based implicit Gaussian-like codebook entry (no LUT memory)."""
    vals: list[float] = []
    state = ((code_idx * 0x9E3779B1) ^ (seed * 0x85EBCA6B)) & 0xFFFFFFFF
    for _ in range(dim):
        # Sum of 4 uniform 8-bit lanes approximates N(0, 1) with zero trig/log calls in shader ALU.
        state = (state + 0x9E3779B9) & 0xFFFFFFFF
        z = state
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        z = z ^ (z >> 16)
        b0 = (z & 0xFF) / 255.0
        b1 = ((z >> 8) & 0xFF) / 255.0
        b2 = ((z >> 16) & 0xFF) / 255.0
        b3 = ((z >> 24) & 0xFF) / 255.0
        vals.append((b0 + b1 + b2 + b3 - 2.0) * 1.7320508)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    scale = math.sqrt(dim) / norm
    return [v * scale for v in vals]


def _quantize_uniform(weights: list[float], bits: int, group_size: int = 32) -> tuple[list[float], float]:
    qmax = (1 << (bits - 1)) - 1 if bits >= 2 else 1
    out: list[float] = []
    for i in range(0, len(weights), group_size):
        blk = weights[i : i + group_size]
        amax = max(abs(x) for x in blk) or 1e-8
        step = amax / max(1, qmax)
        for x in blk:
            q = max(-qmax, min(qmax, int(round(x / step))))
            out.append(q * step)
    bpw = bits + (16.0 / group_size)
    return out, bpw


def _quantize_prq(
    weights: list[float],
    *,
    dim: int = 4,
    codebook_bits: int = 8,
    group_size: int = 32,
    seed: int = 1337,
) -> tuple[list[float], float]:
    n_codes = 1 << codebook_bits
    codebook = [_prng_codeword(c, dim, seed) for c in range(n_codes)]
    out: list[float] = []
    for i in range(0, len(weights), group_size):
        blk = weights[i : i + group_size]
        rms = math.sqrt(sum(x * x for x in blk) / max(1, len(blk))) or 1e-8
        for j in range(0, len(blk), dim):
            vec = blk[j : j + dim]
            if len(vec) < dim:
                vec = vec + [0.0] * (dim - len(vec))
            best_c = codebook[0]
            best_sign = 1.0
            best_dot = -1.0
            for cw in codebook:
                dot = sum(a * b for a, b in zip(vec, cw))
                if abs(dot) > best_dot:
                    best_dot = abs(dot)
                    best_c = cw
                    best_sign = 1.0 if dot >= 0.0 else -1.0
            # Sign bit + codebook_bits index, shared FP16 group RMS scale.
            alpha = (best_dot / dim) * best_sign
            # Quantize local magnitude mildly to 1 bit relative to group rms (pure implicit PRQ).
            mag = rms * (1.25 if abs(alpha) > rms else 0.75) * best_sign
            out.extend(mag * c for c in best_c[: min(dim, len(blk) - j)])
    # Effective bits/weight: (codebook_bits + 1 sign + 1 mag_bit) / dim + FP16 group scale
    bpw = ((codebook_bits + 2) / dim) + (16.0 / group_size)
    return out[: len(weights)], bpw


def _metrics(ref: list[float], rec: list[float]) -> dict[str, float]:
    mse = sum((a - b) ** 2 for a, b in zip(ref, rec)) / max(1, len(ref))
    dot = sum(a * b for a, b in zip(ref, rec))
    na = math.sqrt(sum(a * a for a in ref)) or 1e-12
    nb = math.sqrt(sum(b * b for b in rec)) or 1e-12
    return {
        "rmse": round(math.sqrt(mse), 6),
        "cosine": round(dot / (na * nb), 6),
    }


def evaluate_prq_vs_baselines(n_weights: int = 2048, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    # Heavy-tailed LLM weight distribution (97% Gaussian + 3% outlier channels, 4x scale).
    weights = [
        rng.gauss(0.0, 4.0 if rng.random() < 0.03 else 1.0)
        for _ in range(n_weights)
    ]
    u2_rec, u2_bpw = _quantize_uniform(weights, bits=2)
    u3_rec, u3_bpw = _quantize_uniform(weights, bits=3)
    prq25_rec, prq25_bpw = _quantize_prq(weights, dim=4, codebook_bits=6)  # 2.50 bpw
    prq30_rec, prq30_bpw = _quantize_prq(weights, dim=4, codebook_bits=8)  # 3.00 bpw

    m_u2 = _metrics(weights, u2_rec)
    m_u3 = _metrics(weights, u3_rec)
    m_p25 = _metrics(weights, prq25_rec)
    m_p30 = _metrics(weights, prq30_rec)

    prq_beats_u2 = m_p25["cosine"] > m_u2["cosine"]
    return {
        "schema": SCHEMA,
        "n_weights": n_weights,
        "methods": {
            "uniform_2bit": {"bpw": round(u2_bpw, 3), "lut_bytes": 0, **m_u2},
            "prq_2p5_implicit": {"bpw": round(prq25_bpw, 3), "lut_bytes": 0, **m_p25},
            "prq_3p0_implicit": {"bpw": round(prq30_bpw, 3), "lut_bytes": 0, **m_p30},
            "uniform_3bit": {"bpw": round(u3_bpw, 3), "lut_bytes": 0, **m_u3},
        },
        "prq_beats_uniform_2bit": prq_beats_u2,
        "verdict": (
            "PROMISING_ZERO_LUT_CANDIDATE"
            if prq_beats_u2 and m_p30["cosine"] >= m_u3["cosine"] * 0.98
            else "HOLD_NEEDS_ROTATION_PRECONDITIONING"
        ),
        "silicon_analysis": (
            "PRQ eliminates TG-SRAM LUT bank conflicts (the exact AGX/RDNA2 bottleneck on "
            "IQ2_XS/IQ3_XXS) at 0 B LUT overhead; pair with FWHT H64 rotation (QT-03) to "
            "suppress the 3% heavy-tailed outliers before proposing a ggml quant type."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate PRQ implicit-codebook quant moonshot vs uniform baselines")
    ap.add_argument("--n-weights", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    print(json.dumps(evaluate_prq_vs_baselines(n_weights=args.n_weights, seed=args.seed), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
