#!/usr/bin/env python3
"""MO-07 Engram (.keng) table quantization and batched lookup micro-benchmark."""

from __future__ import annotations

import argparse
from array import array
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any, Sequence

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

BLOCK_SIZE, KENG_MAGIC, KENG_VERSION = 32, b"KENG", 1
KENG_PREAMBLE_STRUCT = struct.Struct("<4sIIIQQQQ16s")
assert_preamble_size = 64
_Q8_BLOCK_STRUCT = struct.Struct("<e32b")
_Q4_BLOCK_STRUCT = struct.Struct("<e16B")
_FP16_BLOCK_STRUCT = struct.Struct("<32e")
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
    return _pb.require_int(value, name, min_value=1, error_cls=EngramQuantError)


def _check_row(row: Sequence[float]) -> int:
    dim = len(row)
    if dim == 0 or dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"row dim must be a positive multiple of {BLOCK_SIZE}, got {dim}")
    for idx, val in enumerate(row):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise EngramQuantError(f"invalid or non-finite value at index {idx}: {val!r}")
    return dim


def _check_blob(data: bytes, dim: int, block_bytes: int, label: str) -> int:
    _require_pos_int(dim, "dim")
    if dim % BLOCK_SIZE != 0:
        raise EngramQuantError(f"dim must be a multiple of {BLOCK_SIZE}, got {dim}")
    expected = (dim // BLOCK_SIZE) * block_bytes
    if len(data) != expected:
        raise EngramQuantError(f"{label} row byte size mismatch: {len(data)} != {expected}")
    return expected


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def _fp16_round(value: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", float(value)))[0])


def parse_keng_preamble(path: str | Path) -> KengPreamble:
    p = Path(path)
    if KENG_PREAMBLE_STRUCT.size != assert_preamble_size:
        raise EngramQuantError("internal KengPreambleV1 struct size mismatch")
    if p.is_symlink() or not p.is_file():
        raise EngramQuantError(f"invalid or missing .keng file: {p}")
    st = p.stat()
    if st.st_size < KENG_PREAMBLE_STRUCT.size:
        raise EngramQuantError(f".keng file truncated ({st.st_size} < 64 bytes): {p}")
    with p.open("rb") as fh:
        magic, ver, flags, align, h_off, h_len, p_off, p_len, sha16 = KENG_PREAMBLE_STRUCT.unpack(fh.read(64))
    if magic != KENG_MAGIC or ver != KENG_VERSION:
        raise EngramQuantError(f"invalid .keng magic/version: {magic!r} v{ver}")
    if h_off + h_len > st.st_size or p_off + p_len > st.st_size:
        raise EngramQuantError(".keng section bounds exceed file size")
    return KengPreamble(magic.decode("ascii"), ver, flags, align, h_off, h_len, p_off, p_len, sha16.hex(), st.st_size)


def quantize_row_fp32(row: Sequence[float]) -> bytes:
    _check_row(row)
    arr = array("f", (float(v) for v in row))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def dequantize_row_fp32(data: bytes, dim: int) -> list[float]:
    _check_blob(data, dim, BLOCK_SIZE * 4, "fp32")
    arr = array("f")
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()


def quantize_row_fp16(row: Sequence[float]) -> bytes:
    dim = _check_row(row)
    out = bytearray((dim // BLOCK_SIZE) * _FP16_BLOCK_STRUCT.size)
    for b in range(0, dim, BLOCK_SIZE):
        try:
            _FP16_BLOCK_STRUCT.pack_into(out, (b // BLOCK_SIZE) * 64, *(float(row[b + i]) for i in range(BLOCK_SIZE)))
        except OverflowError as exc:
            raise EngramQuantError(f"fp16 overflow at offset {b}: {exc}") from exc
    return bytes(out)


def dequantize_row_fp16(data: bytes, dim: int) -> list[float]:
    expected = _check_blob(data, dim, 64, "fp16")
    out: list[float] = []
    for off in range(0, expected, 64):
        out.extend(_FP16_BLOCK_STRUCT.unpack_from(data, off))
    return out


def _quantize_blockwise(row: Sequence[float], st: struct.Struct, q_max: int, is_q4: bool, label: str) -> bytes:
    dim = _check_row(row)
    nb = dim // BLOCK_SIZE
    out = bytearray(nb * st.size)
    zero_payload = ([0x88] * 16) if is_q4 else ([0] * BLOCK_SIZE)
    for blk in range(nb):
        vals = [float(row[blk * BLOCK_SIZE + i]) for i in range(BLOCK_SIZE)]
        amax = max(abs(v) for v in vals)
        if amax == 0.0:
            st.pack_into(out, blk * st.size, 0.0, *zero_payload)
            continue
        try:
            d = _fp16_round(amax / float(q_max))
        except OverflowError as exc:
            raise EngramQuantError(f"{label} scale fp16 overflow in block {blk}: {exc}") from exc
        if d == 0.0:
            st.pack_into(out, blk * st.size, 0.0, *zero_payload)
            continue
        inv_d = 1.0 / d
        if is_q4:
            payload = [
                ((_clamp(int(round(vals[2 * j] * inv_d)), -q_max, q_max) + 8) & 0x0F)
                | (((_clamp(int(round(vals[2 * j + 1] * inv_d)), -q_max, q_max) + 8) & 0x0F) << 4)
                for j in range(16)
            ]
        else:
            payload = [_clamp(int(round(v * inv_d)), -q_max, q_max) for v in vals]
        st.pack_into(out, blk * st.size, d, *payload)
    return bytes(out)


def _dequantize_blockwise(data: bytes, dim: int, st: struct.Struct, is_q4: bool, label: str) -> list[float]:
    expected = _check_blob(data, dim, st.size, label)
    out: list[float] = []
    for off in range(0, expected, st.size):
        unpacked = st.unpack_from(data, off)
        d = unpacked[0]
        if not math.isfinite(d):
            raise EngramQuantError(f"non-finite scale in {label} block")
        if is_q4:
            for bv in unpacked[1:]:
                out.append(d * ((bv & 0x0F) - 8))
                out.append(d * (((bv >> 4) & 0x0F) - 8))
        else:
            out.extend(d * q for q in unpacked[1:])
    return out


def quantize_row_q8_0(row: Sequence[float]) -> bytes:
    return _quantize_blockwise(row, _Q8_BLOCK_STRUCT, 127, False, "q8_0")


def dequantize_row_q8_0(data: bytes, dim: int) -> list[float]:
    return _dequantize_blockwise(data, dim, _Q8_BLOCK_STRUCT, False, "q8_0")


def quantize_row_q4_sym(row: Sequence[float]) -> bytes:
    return _quantize_blockwise(row, _Q4_BLOCK_STRUCT, 7, True, "q4_sym")


def dequantize_row_q4_sym(data: bytes, dim: int) -> list[float]:
    return _dequantize_blockwise(data, dim, _Q4_BLOCK_STRUCT, True, "q4_sym")


_QUANTIZERS = {
    "fp32": (quantize_row_fp32, dequantize_row_fp32),
    "fp16": (quantize_row_fp16, dequantize_row_fp16),
    "q8_0": (quantize_row_q8_0, dequantize_row_q8_0),
    "q4_sym": (quantize_row_q4_sym, dequantize_row_q4_sym),
}


def build_synthetic_engram_table(num_rows: int, dim: int, *, seed: int = 42, std: float = 0.05) -> list[list[float]]:
    _require_pos_int(num_rows, "num_rows")
    _require_pos_int(dim, "dim")
    if dim % BLOCK_SIZE != 0 or not math.isfinite(std) or std <= 0.0:
        raise EngramQuantError("dim must be multiple of 32 and std must be positive finite")
    rng = random.Random(seed)
    return [[rng.gauss(0.0, std) for _ in range(dim)] for _ in range(num_rows)]


def _row_metrics(ref: Sequence[float], rec: Sequence[float]) -> tuple[float, float, float]:
    sq_err = max_err = dot = na = nb = 0.0
    for a, b in zip(ref, rec):
        d = a - b
        max_err = max(max_err, abs(d))
        sq_err += d * d
        dot += a * b
        na += a * a
        nb += b * b
    cos = 1.0 if (na == 0.0 and nb == 0.0) else (0.0 if (na == 0.0 or nb == 0.0) else dot / math.sqrt(na * nb))
    return sq_err, max_err, cos


def quantize_and_measure_table(table: Sequence[Sequence[float]], *, formats: Sequence[str] = SUPPORTED_FORMATS, batch_size: int = 32, num_batches: int = 50, seed: int = 7) -> dict[str, Any]:
    if not table:
        raise EngramQuantError("table must be non-empty")
    dim, num_rows = len(table[0]), len(table)
    _require_pos_int(batch_size, "batch_size")
    _require_pos_int(num_batches, "num_batches")
    for r in table:
        if len(r) != dim:
            raise EngramQuantError(f"row length {len(r)} does not match expected dim {dim}")
        _check_row(r)
    for fmt in formats:
        if fmt not in _QUANTIZERS:
            raise EngramQuantError(f"unsupported format: {fmt!r}")
    rng = random.Random(seed)
    batches = [[rng.randrange(num_rows) for _ in range(batch_size)] for _ in range(num_batches)]
    fp32_b, fp16_b = num_rows * dim * 4, num_rows * dim * 2
    results: list[FormatBenchmarkResult] = []
    for fmt in formats:
        qfn, dqfn = _QUANTIZERS[fmt]
        encoded = [qfn(row) for row in table]
        row_b = len(encoded[0])
        tot_b, mv = row_b * num_rows, memoryview(b"".join(encoded))
        tot_sq = max_abs = cos_sum = 0.0
        min_cos = 1.0
        for row, blob in zip(table, encoded):
            sq, me, cos = _row_metrics(row, dqfn(blob, dim))
            tot_sq += sq
            max_abs = max(max_abs, me)
            cos_sum += cos
            min_cos = min(min_cos, cos)
        for idx in batches[0]:
            dqfn(mv[idx * row_b : (idx + 1) * row_b].tobytes(), dim)
        t0, checksum = time.perf_counter_ns(), 0.0
        for batch in batches:
            for idx in batch:
                checksum += dqfn(mv[idx * row_b : (idx + 1) * row_b].tobytes(), dim)[0]
        ns = max(1, time.perf_counter_ns() - t0)
        if not math.isfinite(checksum):
            raise EngramQuantError(f"non-finite lookup checksum in format {fmt}")
        rows_read = num_batches * batch_size
        sec = ns / 1e9
        results.append(FormatBenchmarkResult(
            fmt=fmt, bytes_total=tot_b, bytes_per_row=row_b, bits_per_weight=round(row_b * 8.0 / dim, 4),
            compression_vs_fp32=round(fp32_b / tot_b, 4), compression_vs_fp16=round(fp16_b / tot_b, 4),
            rmse=math.sqrt(tot_sq / (num_rows * dim)), max_abs_err=max_abs, mean_cosine=cos_sum / num_rows,
            min_cosine=min_cos, batch_size=batch_size, num_batches=num_batches, total_ms=round(ns / 1e6, 4),
            us_per_batch=round((ns / 1e3) / num_batches, 3), rows_per_sec=round(rows_read / sec, 2),
            effective_mib_per_sec=round((rows_read * row_b / (1024.0 * 1024.0)) / sec, 3),
        ))
    return {
        "schema": "sandrune.engram_quant_bench.v1", "id": "MO-07", "classification": "EXECUTABLE_TOOL",
        "measurement_note": "Pure-Python stdlib lookup+dequant micro-benchmark on live host; GPU/C++ SIMD latencies require native runtime.",
        "num_rows": num_rows, "dim": dim, "block_size": BLOCK_SIZE, "results": [asdict(r) for r in results],
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MO-07 .keng Engram table Q8_0/Q4_sym quantizer & batched lookup benchmark.")
    for flag, kw in (
        ("--rows", {"type": int, "default": 256}), ("--dim", {"type": int, "default": 128}),
        ("--batch-size", {"type": int, "default": 32}), ("--batches", {"type": int, "default": 40}),
        ("--seed", {"type": int, "default": 42}), ("--keng-path", {"type": Path, "default": None}),
        ("--min-q8-cosine", {"type": float, "default": 0.99}), ("--json", {"action": "store_true"}),
    ):
        p.add_argument(flag, **kw)
    return p


def _dispatch(args: argparse.Namespace) -> Any:
    pre = asdict(parse_keng_preamble(args.keng_path)) if args.keng_path is not None else None
    rep = quantize_and_measure_table(build_synthetic_engram_table(args.rows, args.dim, seed=args.seed), formats=SUPPORTED_FORMATS, batch_size=args.batch_size, num_batches=args.batches, seed=args.seed + 1)
    if pre is not None:
        rep["keng_preamble"] = pre
    for entry in rep["results"]:
        if entry["fmt"] == "q8_0" and entry["mean_cosine"] < args.min_q8_cosine:
            raise EngramQuantError(f"q8_0 mean cosine {entry['mean_cosine']:.6f} below gate {args.min_q8_cosine:.6f}")
    if args.json:
        return rep
    lines = [f"MO-07 [EXECUTABLE_TOOL] rows={rep['num_rows']} dim={rep['dim']} block={rep['block_size']}"]
    if pre is not None:
        lines.append(f"  .keng preamble: v{pre['version']} payload={pre['payload_len']} B")
    lines.extend(f"  {r['fmt']:<6} {r['bits_per_weight']:5.2f} bpw  {r['compression_vs_fp32']:5.2f}x vs fp32  cos={r['mean_cosine']:.6f}  rmse={r['rmse']:.6f}  {r['us_per_batch']:8.2f} us/batch  {r['effective_mib_per_sec']:7.2f} MiB/s" for r in rep["results"])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(EngramQuantError, ValueError), argv=argv)


if __name__ == "__main__":
    sys.exit(main())
