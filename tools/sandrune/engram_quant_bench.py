#!/usr/bin/env python3
"""MO-07 Engram (.keng) table quantization & batched lookup micro-benchmark.

Provides:
  - Exact 64-byte KengPreambleV1 parser matching src/models/kyanite_engram_v2.hpp.
  - Real block-32 quantizers & dequantizers:
      * fp32: 128 B / 32 weights
      * fp16:  64 B / 32 weights (IEEE-754 binary16)
      * q8_0:  34 B / 32 weights (2 B fp16 scale + 32 int8 qs; exact KengBlockQ8_0 layout)
      * q4_sym: 18 B / 32 weights (2 B fp16 scale + 16 packed uint8 nibble pairs, signed [-8, 7])
  - Exact full-table reconstruction error (RMSE, max abs error, mean/min cosine similarity).
  - Live timed batched lookup + dequant micro-benchmark (time.perf_counter_ns).

Stdlib-only Python. Fail-closed. Zero fabricated timings or compression numbers.
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any, Sequence

BLOCK_SIZE = 32
KENG_MAGIC = b"KENG"
KENG_VERSION = 1
# Matches KengPreambleV1 in src/models/kyanite_engram_v2.hpp (exact 64 bytes).
KENG_PREAMBLE_STRUCT = struct.Struct("<4sIIIQQQQ16s")
assert_preamble_size = 64  # checked via explicit runtime validation

_Q8_BLOCK_STRUCT = struct.Struct("<e32b")   # 34 bytes
_Q4_BLOCK_STRUCT = struct.Struct("<e16B")   # 18 bytes
_FP16_BLOCK_STRUCT = struct.Struct("<32e")  # 64 bytes

SUPPORTED_FORMATS = ("fp32", "fp16", "q8_0", "q4_sym")


class EngramQuantError(ValueError):
    """Fail-closed validation error for .keng parsing or quantization."""


@dataclass(frozen=True)
class KengPreamble:
    magic: str
    version: int
    flags: int
    alignment: int
    header_json_off: int
    header_json_len: int
    payload_off: int
    payload_len: int
    payload_sha256_16_hex: str
    file_size_bytes: int


@dataclass(frozen=True)
class FormatBenchmarkResult:
    fmt: str
    bytes_total: int
    bytes_per_row: int
    bits_per_weight: float
    compression_vs_fp32: float
    compression_vs_fp16: float
    rmse: float
    max_abs_err: float
    mean_cosine: float
    min_cosine: float
    batch_size: int
    num_batches: int
    total_ms: float
    us_per_batch: float
    rows_per_sec: float
    effective_mib_per_sec: float


def _require_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise EngramQuantError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_finite_row(row: Sequence[float], dim: int) -> None:
    if len(row) != dim:
        raise EngramQuantError(f"row length {len(row)} does not match expected dim {dim}")
    for idx, val in enumerate(row):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise EngramQuantError(f"non-numeric value at index {idx}: {val!r}")
        if not math.isfinite(float(val)):
            raise EngramQuantError(f"non-finite value at index {idx}: {val!r}")


def parse_keng_preamble(path: str | Path) -> KengPreamble:
    """Parse and validate the 64-byte KengPreambleV1 header of a .keng file."""
    p = Path(path)
    if KENG_PREAMBLE_STRUCT.size != assert_preamble_size:
        raise EngramQuantError("internal KengPreambleV1 struct size mismatch")
    if p.is_symlink():
        raise EngramQuantError(f"refusing to read .keng symlink: {p}")
    if not p.is_file():
        raise EngramQuantError(f".keng file not found or not a regular file: {p}")
    st = p.stat()
    if st.st_size < KENG_PREAMBLE_STRUCT.size:
        raise EngramQuantError(f".keng file truncated ({st.st_size} < 64 bytes): {p}")
    with p.open("rb") as fh:
        raw = fh.read(KENG_PREAMBLE_STRUCT.size)
    magic, version, flags, alignment, h_off, h_len, p_off, p_len, sha16 = KENG_PREAMBLE_STRUCT.unpack(raw)
    if magic != KENG_MAGIC:
        raise EngramQuantError(f"invalid .keng magic: {magic!r}")
    if version != KENG_VERSION:
        raise EngramQuantError(f"unsupported .keng version: {version}")
    if h_off + h_len > st.st_size or p_off + p_len > st.st_size:
        raise EngramQuantError(".keng section bounds exceed file size")
    return KengPreamble(
        magic=magic.decode("ascii"),
        version=version,
        flags=flags,
        alignment=alignment,
        header_json_off=h_off,
        header_json_len=h_len,
        payload_off=p_off,
        payload_len=p_len,
        payload_sha256_16_hex=sha16.hex(),
        file_size_bytes=st.st_size,
    )


def _clamp_int(v: int, lo: int, hi: int) -> int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _fp16_round(value: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", float(value)))[0])


def quantize_row_fp32(row: Sequence[float]) -> bytes:
    """Pack a finite row as little-endian float32 bytes."""
    if not row or len(row) % BLOCK_SIZE != 0:
        raise EngramQuantError(f"row dim must be a positive multiple of {BLOCK_SIZE}, got {len(row)}")
    _validate_finite_row(row, len(row))
    arr = array("f", (float(v) for v in row))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def dequantize_row_fp32(data: bytes, dim: int) -> list[float]:
    _require_pos_int(dim, "dim")
    expected = dim * 4
    if len(data) != expected:
        raise EngramQuantError(f"fp32 row byte size mismatch: {len(data)} != {expected}")
    arr = array("f")
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()


def quantize_row_fp16(row: Sequence[float]) -> bytes:
    """Pack a finite row as IEEE-754 float16 bytes."""
    if not row or len(row) % BLOCK_SIZE != 0:
        raise EngramQuantError(f"row dim must be a positive multiple of {BLOCK_SIZE}, got {len(row)}")
    _validate_finite_row(row, len(row))
    out = bytearray((len(row) // BLOCK_SIZE) * _FP16_BLOCK_STRUCT.size)
    pack_into = _FP16_BLOCK_STRUCT.pack_into
    for b in range(0, len(row), BLOCK_SIZE):
        chunk = [float(row[b + i]) for i in range(BLOCK_SIZE)]
        # Guard against fp16 overflow failing silently or throwing OverflowError.
        try:
            pack_into(out, (b // BLOCK_SIZE) * _FP16_BLOCK_STRUCT.size, *chunk)
        except OverflowError as exc:
            raise EngramQuantError(f"fp16 overflow at offset {b}: {exc}") from exc
    return bytes(out)


def dequantize_row_fp16(data: bytes, dim: int) -> list[float]:
    _require_pos_int(dim, "dim")
    if dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"dim must be a multiple of {BLOCK_SIZE}, got {dim}")
    expected = dim * 2
    if len(data) != expected:
        raise EngramQuantError(f"fp16 row byte size mismatch: {len(data)} != {expected}")
    out: list[float] = []
    unpack_from = _FP16_BLOCK_STRUCT.unpack_from
    for off in range(0, expected, _FP16_BLOCK_STRUCT.size):
        out.extend(unpack_from(data, off))
    return out


def quantize_row_q8_0(row: Sequence[float]) -> bytes:
    """Quantize a row into exact KengBlockQ8_0 (34 B per 32 weights)."""
    if not row or len(row) % BLOCK_SIZE != 0:
        raise EngramQuantError(f"row dim must be a positive multiple of {BLOCK_SIZE}, got {len(row)}")
    _validate_finite_row(row, len(row))
    n_blocks = len(row) // BLOCK_SIZE
    out = bytearray(n_blocks * _Q8_BLOCK_STRUCT.size)
    pack_into = _Q8_BLOCK_STRUCT.pack_into
    for blk in range(n_blocks):
        base = blk * BLOCK_SIZE
        vals = [float(row[base + i]) for i in range(BLOCK_SIZE)]
        amax = max(abs(v) for v in vals)
        if amax == 0.0:
            pack_into(out, blk * 34, 0.0, *([0] * BLOCK_SIZE))
            continue
        raw_d = amax / 127.0
        try:
            d = _fp16_round(raw_d)
        except OverflowError as exc:
            raise EngramQuantError(f"q8_0 scale fp16 overflow in block {blk}: {exc}") from exc
        if d == 0.0:
            pack_into(out, blk * 34, 0.0, *([0] * BLOCK_SIZE))
            continue
        inv_d = 1.0 / d
        qs = [_clamp_int(int(round(v * inv_d)), -127, 127) for v in vals]
        pack_into(out, blk * 34, d, *qs)
    return bytes(out)


def dequantize_row_q8_0(data: bytes, dim: int) -> list[float]:
    """Dequantize KengBlockQ8_0 bytes back to float list."""
    _require_pos_int(dim, "dim")
    if dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"dim must be a multiple of {BLOCK_SIZE}, got {dim}")
    expected = (dim // BLOCK_SIZE) * _Q8_BLOCK_STRUCT.size
    if len(data) != expected:
        raise EngramQuantError(f"q8_0 row byte size mismatch: {len(data)} != {expected}")
    out: list[float] = []
    unpack_from = _Q8_BLOCK_STRUCT.unpack_from
    for off in range(0, expected, 34):
        unpacked = unpack_from(data, off)
        d = unpacked[0]
        if not math.isfinite(d):
            raise EngramQuantError("non-finite scale in q8_0 block")
        for q in unpacked[1:]:
            out.append(d * q)
    return out


def quantize_row_q4_sym(row: Sequence[float]) -> bytes:
    """Quantize a row into symmetric 4-bit blocks (18 B per 32 weights).

    Format: little-endian fp16 scale `d` + 16 packed uint8 bytes holding two
    biased signed 4-bit nibbles (q in [-7, 7], stored as q + 8 in [1, 15]).
    """
    if not row or len(row) % BLOCK_SIZE != 0:
        raise EngramQuantError(f"row dim must be a positive multiple of {BLOCK_SIZE}, got {len(row)}")
    _validate_finite_row(row, len(row))
    n_blocks = len(row) // BLOCK_SIZE
    out = bytearray(n_blocks * _Q4_BLOCK_STRUCT.size)
    pack_into = _Q4_BLOCK_STRUCT.pack_into
    for blk in range(n_blocks):
        base = blk * BLOCK_SIZE
        vals = [float(row[base + i]) for i in range(BLOCK_SIZE)]
        amax = max(abs(v) for v in vals)
        if amax == 0.0:
            pack_into(out, blk * 18, 0.0, *([0x88] * 16))
            continue
        try:
            d = _fp16_round(amax / 7.0)
        except OverflowError as exc:
            raise EngramQuantError(f"q4_sym scale fp16 overflow in block {blk}: {exc}") from exc
        if d == 0.0:
            pack_into(out, blk * 18, 0.0, *([0x88] * 16))
            continue
        inv_d = 1.0 / d
        packed = [0] * 16
        for j in range(16):
            q_lo = _clamp_int(int(round(vals[2 * j] * inv_d)), -7, 7) + 8
            q_hi = _clamp_int(int(round(vals[2 * j + 1] * inv_d)), -7, 7) + 8
            packed[j] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4)
        pack_into(out, blk * 18, d, *packed)
    return bytes(out)


def dequantize_row_q4_sym(data: bytes, dim: int) -> list[float]:
    """Dequantize symmetric 4-bit block bytes back to float list."""
    _require_pos_int(dim, "dim")
    if dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"dim must be a multiple of {BLOCK_SIZE}, got {dim}")
    expected = (dim // BLOCK_SIZE) * _Q4_BLOCK_STRUCT.size
    if len(data) != expected:
        raise EngramQuantError(f"q4_sym row byte size mismatch: {len(data)} != {expected}")
    out: list[float] = []
    unpack_from = _Q4_BLOCK_STRUCT.unpack_from
    for off in range(0, expected, 18):
        unpacked = unpack_from(data, off)
        d = unpacked[0]
        if not math.isfinite(d):
            raise EngramQuantError("non-finite scale in q4_sym block")
        for byte_val in unpacked[1:]:
            q_lo = (byte_val & 0x0F) - 8
            q_hi = ((byte_val >> 4) & 0x0F) - 8
            out.append(d * q_lo)
            out.append(d * q_hi)
    return out


_QUANTIZERS = {
    "fp32": (quantize_row_fp32, dequantize_row_fp32),
    "fp16": (quantize_row_fp16, dequantize_row_fp16),
    "q8_0": (quantize_row_q8_0, dequantize_row_q8_0),
    "q4_sym": (quantize_row_q4_sym, dequantize_row_q4_sym),
}


def build_synthetic_engram_table(
    num_rows: int,
    dim: int,
    *,
    seed: int = 42,
    std: float = 0.05,
) -> list[list[float]]:
    """Generate a reproducible finite embedding table for offline MO-07 benchmarking."""
    _require_pos_int(num_rows, "num_rows")
    _require_pos_int(dim, "dim")
    if dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"dim must be a multiple of {BLOCK_SIZE}, got {dim}")
    if not math.isfinite(std) or std <= 0.0:
        raise EngramQuantError(f"std must be positive finite float, got {std!r}")
    rng = random.Random(seed)
    return [[rng.gauss(0.0, std) for _ in range(dim)] for _ in range(num_rows)]


def _row_metrics(ref: Sequence[float], rec: Sequence[float]) -> tuple[float, float, float]:
    """Return (sum_sq_err, max_abs_err, cosine_sim) for one row."""
    sq_err = 0.0
    max_err = 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(ref, rec):
        diff = a - b
        adiff = abs(diff)
        if adiff > max_err:
            max_err = adiff
        sq_err += diff * diff
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 and norm_b == 0.0:
        cos = 1.0
    elif norm_a == 0.0 or norm_b == 0.0:
        cos = 0.0
    else:
        cos = dot / math.sqrt(norm_a * norm_b)
    return sq_err, max_err, cos


def quantize_and_measure_table(
    table: Sequence[Sequence[float]],
    *,
    formats: Sequence[str] = SUPPORTED_FORMATS,
    batch_size: int = 32,
    num_batches: int = 50,
    seed: int = 7,
) -> dict[str, Any]:
    """Quantize table into each format, verify accuracy, and time batched lookups."""
    if not table:
        raise EngramQuantError("table must be non-empty")
    dim = len(table[0])
    if dim == 0 or dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"table dim must be a positive multiple of {BLOCK_SIZE}, got {dim}")
    num_rows = len(table)
    _require_pos_int(batch_size, "batch_size")
    _require_pos_int(num_batches, "num_batches")
    for r in table:
        _validate_finite_row(r, dim)

    for fmt in formats:
        if fmt not in _QUANTIZERS:
            raise EngramQuantError(f"unsupported format: {fmt!r}")

    rng = random.Random(seed)
    batches = [[rng.randrange(num_rows) for _ in range(batch_size)] for _ in range(num_batches)]

    fp32_total_bytes = num_rows * dim * 4
    fp16_total_bytes = num_rows * dim * 2
    results: list[FormatBenchmarkResult] = []

    for fmt in formats:
        quant_fn, dequant_fn = _QUANTIZERS[fmt]
        encoded_rows = [quant_fn(row) for row in table]
        row_bytes = len(encoded_rows[0])
        total_bytes = row_bytes * num_rows
        flat_buf = b"".join(encoded_rows)

        total_sq_err = 0.0
        max_abs_err = 0.0
        cos_sum = 0.0
        min_cos = 1.0
        for row, blob in zip(table, encoded_rows):
            rec = dequant_fn(blob, dim)
            sq_err, max_err, cos = _row_metrics(row, rec)
            total_sq_err += sq_err
            if max_err > max_abs_err:
                max_abs_err = max_err
            cos_sum += cos
            if cos < min_cos:
                min_cos = cos

        rmse = math.sqrt(total_sq_err / float(num_rows * dim))
        mean_cos = cos_sum / float(num_rows)

        # Warm one batch to avoid cold interpreter bytecode bias, then measure live.
        mv = memoryview(flat_buf)
        for idx in batches[0]:
            off = idx * row_bytes
            _ = dequant_fn(mv[off : off + row_bytes].tobytes(), dim)

        t0 = time.perf_counter_ns()
        checksum = 0.0
        for batch in batches:
            for idx in batch:
                off = idx * row_bytes
                vals = dequant_fn(mv[off : off + row_bytes].tobytes(), dim)
                checksum += vals[0]
        elapsed_ns = max(1, time.perf_counter_ns() - t0)
        total_ms = elapsed_ns / 1e6
        us_per_batch = (elapsed_ns / 1e3) / float(num_batches)
        total_rows_read = num_batches * batch_size
        rows_per_sec = total_rows_read / (elapsed_ns / 1e9)
        effective_mib_per_sec = ((total_rows_read * row_bytes) / (1024.0 * 1024.0)) / (elapsed_ns / 1e9)
        # Ensure checksum stays live against dead-code intuition.
        if not math.isfinite(checksum):
            raise EngramQuantError(f"non-finite lookup checksum in format {fmt}")

        results.append(
            FormatBenchmarkResult(
                fmt=fmt,
                bytes_total=total_bytes,
                bytes_per_row=row_bytes,
                bits_per_weight=round((row_bytes * 8.0) / float(dim), 4),
                compression_vs_fp32=round(fp32_total_bytes / float(total_bytes), 4),
                compression_vs_fp16=round(fp16_total_bytes / float(total_bytes), 4),
                rmse=rmse,
                max_abs_err=max_abs_err,
                mean_cosine=mean_cos,
                min_cosine=min_cos,
                batch_size=batch_size,
                num_batches=num_batches,
                total_ms=round(total_ms, 4),
                us_per_batch=round(us_per_batch, 3),
                rows_per_sec=round(rows_per_sec, 2),
                effective_mib_per_sec=round(effective_mib_per_sec, 3),
            )
        )

    return {
        "schema": "sandrune.engram_quant_bench.v1",
        "id": "MO-07",
        "classification": "EXECUTABLE_TOOL",
        "measurement_note": "Pure-Python stdlib lookup+dequant micro-benchmark on live host; GPU/C++ SIMD latencies require native runtime.",
        "num_rows": num_rows,
        "dim": dim,
        "block_size": BLOCK_SIZE,
        "results": [asdict(r) for r in results],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MO-07 .keng Engram table Q8_0/Q4_sym quantizer & batched lookup benchmark."
    )
    parser.add_argument("--rows", type=int, default=256, help="Synthetic table row count.")
    parser.add_argument("--dim", type=int, default=128, help="Embedding dim (multiple of 32).")
    parser.add_argument("--batch-size", type=int, default=32, help="Rows per lookup batch.")
    parser.add_argument("--batches", type=int, default=40, help="Number of timed batches.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    parser.add_argument("--keng-path", type=Path, default=None, help="Optional .keng file to validate preamble.")
    parser.add_argument("--min-q8-cosine", type=float, default=0.99, help="Fail closed if Q8_0 mean cosine drops below threshold.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    preamble_dict: dict[str, Any] | None = None
    if args.keng_path is not None:
        preamble_dict = asdict(parse_keng_preamble(args.keng_path))

    table = build_synthetic_engram_table(args.rows, args.dim, seed=args.seed)
    report = quantize_and_measure_table(
        table,
        formats=SUPPORTED_FORMATS,
        batch_size=args.batch_size,
        num_batches=args.batches,
        seed=args.seed + 1,
    )
    if preamble_dict is not None:
        report["keng_preamble"] = preamble_dict

    for entry in report["results"]:
        if entry["fmt"] == "q8_0" and entry["mean_cosine"] < args.min_q8_cosine:
            raise EngramQuantError(
                f"q8_0 mean cosine {entry['mean_cosine']:.6f} below gate {args.min_q8_cosine:.6f}"
            )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"MO-07 [EXECUTABLE_TOOL] rows={report['num_rows']} dim={report['dim']} block={report['block_size']}")
        if preamble_dict is not None:
            print(f"  .keng preamble: v{preamble_dict['version']} payload={preamble_dict['payload_len']} B")
        for r in report["results"]:
            print(
                f"  {r['fmt']:<6} {r['bits_per_weight']:5.2f} bpw  "
                f"{r['compression_vs_fp32']:5.2f}x vs fp32  "
                f"cos={r['mean_cosine']:.6f}  rmse={r['rmse']:.6f}  "
                f"{r['us_per_batch']:8.2f} us/batch  {r['effective_mib_per_sec']:7.2f} MiB/s"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
