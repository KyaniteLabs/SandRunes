"""
Shared pure-Python stdlib utilities for SandRunes Design-Space Wave 1 prototypes.

Enforces strict ASCII, finite float validation (rejecting bool, NaN, Inf),
zero bare assert statements (safe under python3 -O), and RFC 8259 strict JSON.
"""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

SCHEMA_VERSION = "sandrunes.design_space.v1"
VALID_VERDICTS = frozenset({"PASS", "MIXED", "KILL"})
VALID_COMPOSITION_TAGS = frozenset({"SYNERGY", "ORTHOGONAL", "CONFLICT"})


def serialize_json_strict(payload: Any) -> str:
    """Serialize payload as strict RFC 8259 JSON, rejecting NaN and Inf."""
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def validate_finite_float(value: Any, label: str = "value") -> float:
    """Validate and convert a scalar to a finite float, rejecting bool/NaN/Inf."""
    if isinstance(value, bool):
        raise ValueError(f"{label}: expected numeric float/int, got bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: cannot convert {value!r} to float") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label}: non-finite float {value!r}")
    return out


def validate_positive_int(value: Any, label: str = "int_value", minimum: int = 1) -> int:
    """Validate an integer >= minimum, rejecting bool and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}: expected int >= {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{label}: expected >= {minimum}, got {value}")
    return value


def validate_finite_vector(
    vec: Sequence[float],
    label: str = "vector",
    min_len: int = 1,
) -> list[float]:
    """Validate a sequence of finite numeric values."""
    if isinstance(vec, (str, bytes)):
        raise ValueError(f"{label}: expected numeric sequence, got {type(vec).__name__}")
    out = [validate_finite_float(val, f"{label}[{idx}]") for idx, val in enumerate(vec)]
    if len(out) < min_len:
        raise ValueError(f"{label}: expected length >= {min_len}, got {len(out)}")
    return out


def validate_finite_matrix(
    mat: Sequence[Sequence[float]],
    label: str = "matrix",
    square: bool = False,
) -> list[list[float]]:
    """Validate a non-empty rectangular (optionally square) matrix of finite floats."""
    if isinstance(mat, (str, bytes)):
        raise ValueError(f"{label}: expected 2D sequence, got {type(mat).__name__}")
    rows = [validate_finite_vector(row, f"{label}[{r}]", min_len=1) for r, row in enumerate(mat)]
    if not rows:
        raise ValueError(f"{label}: matrix must be non-empty")
    ncols = len(rows[0])
    for r_idx, row in enumerate(rows):
        if len(row) != ncols:
            raise ValueError(f"{label}: ragged row {r_idx} has len {len(row)} != {ncols}")
    if square and len(rows) != ncols:
        raise ValueError(f"{label}: expected square matrix, got {len(rows)}x{ncols}")
    return rows


def dot_product(a: Sequence[float], b: Sequence[float], label: str = "dot") -> float:
    """Exact-sum dot product using math.fsum after length and finiteness validation."""
    va = validate_finite_vector(a, f"{label}.a")
    vb = validate_finite_vector(b, f"{label}.b")
    if len(va) != len(vb):
        raise ValueError(f"{label}: length mismatch {len(va)} vs {len(vb)}")
    return math.fsum(x * y for x, y in zip(va, vb))


def l2_norm(vec: Sequence[float], label: str = "l2_norm") -> float:
    """Euclidean L2 norm using math.fsum."""
    vals = validate_finite_vector(vec, label)
    return math.sqrt(math.fsum(x * x for x in vals))


def cosine_similarity(a: Sequence[float], b: Sequence[float], label: str = "cosine") -> float:
    """Cosine similarity in [-1, 1], failing closed on zero-norm vectors."""
    va = validate_finite_vector(a, f"{label}.a")
    vb = validate_finite_vector(b, f"{label}.b")
    if len(va) != len(vb):
        raise ValueError(f"{label}: length mismatch {len(va)} vs {len(vb)}")
    na = math.sqrt(math.fsum(x * x for x in va))
    nb = math.sqrt(math.fsum(y * y for y in vb))
    if na <= 0.0 or nb <= 0.0:
        raise ValueError(f"{label}: zero-norm vector (na={na}, nb={nb})")
    raw = math.fsum(x * y for x, y in zip(va, vb)) / (na * nb)
    if raw > 1.0:
        return 1.0
    if raw < -1.0:
        return -1.0
    return raw


def fwht_normalized(vec: Sequence[float], label: str = "fwht") -> list[float]:
    """Orthonormal Fast Walsh-Hadamard Transform (H_d / sqrt(d)) for power-of-2 length d."""
    vals = validate_finite_vector(vec, label, min_len=1)
    n = len(vals)
    if n & (n - 1) != 0:
        raise ValueError(f"{label}: length must be a power of 2, got {n}")
    buf = list(vals)
    step = 1
    while step < n:
        span = step * 2
        for start in range(0, n, span):
            for offset in range(step):
                a = buf[start + offset]
                b = buf[start + offset + step]
                buf[start + offset] = a + b
                buf[start + offset + step] = a - b
        step = span
    inv_sqrt_n = 1.0 / math.sqrt(float(n))
    return [x * inv_sqrt_n for x in buf]


def mean_std(values: Sequence[float], label: str = "stats") -> tuple[float, float]:
    """Return (mean, population std) for a non-empty finite sequence."""
    vals = validate_finite_vector(values, label, min_len=1)
    mu = math.fsum(vals) / float(len(vals))
    var = math.fsum((v - mu) * (v - mu) for v in vals) / float(len(vals))
    return mu, math.sqrt(max(0.0, var))
