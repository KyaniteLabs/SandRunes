#!/usr/bin/env python3
"""In-place Q8_0 LoRA merger using gguf-py (zero file bloat, exact GGUF size preserved).

Only modifies Q8_0 base tensors targeted by the LoRA adapter, adding
    (alpha / rank) * (lora_b @ lora_a)
in float32 and re-quantizing back to Q8_0 (34 bytes per 32 elements).
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GGUF_PY = str(REPO_ROOT / "gguf-py")
if GGUF_PY not in sys.path:
    sys.path.insert(0, GGUF_PY)

import gguf  # noqa: E402


def _read_str_field(reader: gguf.GGUFReader, key: str) -> str:
    field = reader.fields.get(key)
    if field is None:
        raise ValueError(f"Missing GGUF field: {key}")
    val = field.contents()
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8")
    return str(val)


def run_self_test() -> dict[str, float]:
    rng = np.random.default_rng(1234)
    ne1, ne0, rank = 128, 256, 16
    alpha = 32.0
    scale = alpha / float(rank)

    w0 = rng.standard_normal((ne1, ne0), dtype=np.float32) * 0.03
    q0 = gguf.quants.quantize(w0, gguf.GGMLQuantizationType.Q8_0)
    assert q0.shape == (ne1, (ne0 // 32) * 34), f"Unexpected q0 shape: {q0.shape}"

    lora_a = rng.standard_normal((rank, ne0), dtype=np.float32) * 0.01
    lora_b = rng.standard_normal((ne1, rank), dtype=np.float32) * 0.01

    w_deq = gguf.quants.dequantize(q0, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
    w_ref = w_deq + scale * (lora_b @ lora_a)
    q_new = gguf.quants.quantize(w_ref, gguf.GGMLQuantizationType.Q8_0)
    assert q_new.nbytes == q0.nbytes, f"Byte size mismatch: {q_new.nbytes} != {q0.nbytes}"

    w_rt = gguf.quants.dequantize(q_new, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
    max_err = float(np.max(np.abs(w_rt - w_ref)))
    rms_err = float(np.sqrt(np.mean((w_rt - w_ref) ** 2)))
    assert max_err < 5e-3, f"Self-test failed: max_err={max_err:.6f} >= 5e-3"
    print(f"SELF_TEST_OK shape=({ne1},{ne0}) rank={rank} scale={scale} max_err={max_err:.6e} rms_err={rms_err:.6e}")
    return {"max_err": max_err, "rms_err": rms_err}


def merge_inplace(
    base_path: Path,
    lora_path: Path,
    lora_scale: float = 1.0,
    expected_pairs: int = 224,
    out_path: Path | None = None,
) -> dict[str, int | float]:
    t0 = time.monotonic()
    if not base_path.is_file():
        raise FileNotFoundError(f"Base GGUF not found: {base_path}")
    if not lora_path.is_file():
        raise FileNotFoundError(f"LoRA GGUF not found: {lora_path}")

    orig_size = base_path.stat().st_size
    write_in_place = out_path is None or out_path.resolve() == base_path.resolve()
    target_path = base_path if write_in_place else out_path
    tmp_path: Path | None = None

    # 1. Load LoRA tensors into detached float32 arrays.
    lora_reader = gguf.GGUFReader(str(lora_path))
    gtype = _read_str_field(lora_reader, "general.type")
    atype = _read_str_field(lora_reader, "adapter.type")
    if gtype != "adapter" or atype != "lora":
        raise ValueError(f"Expected adapter/lora, got general.type={gtype!r}, adapter.type={atype!r}")
    lora_arch = _read_str_field(lora_reader, "general.architecture")

    alpha_field = lora_reader.fields.get("adapter.lora.alpha")
    alpha = float(alpha_field.contents()) if alpha_field is not None else 0.0

    lora_a_map: dict[str, np.ndarray] = {}
    lora_b_map: dict[str, np.ndarray] = {}
    for t in lora_reader.tensors:
        if t.name.endswith(".lora_a"):
            base_name = t.name[: -len(".lora_a")]
            lora_a_map[base_name] = np.array(t.data, dtype=np.float32, copy=True)
        elif t.name.endswith(".lora_b"):
            base_name = t.name[: -len(".lora_b")]
            lora_b_map[base_name] = np.array(t.data, dtype=np.float32, copy=True)
        else:
            raise ValueError(f"Unexpected LoRA tensor name: {t.name}")

    if set(lora_a_map.keys()) != set(lora_b_map.keys()):
        raise ValueError("Mismatched lora_a / lora_b base tensor sets")

    base_names = sorted(lora_a_map.keys())
    if expected_pairs > 0 and len(base_names) != expected_pairs:
        raise ValueError(f"Expected {expected_pairs} LoRA pairs, found {len(base_names)}")

    pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name in base_names:
        if name.startswith("token_embd"):
            raise ValueError(f"token_embd LoRA merge orientation not enabled in-place: {name}")
        a = lora_a_map[name]
        b = lora_b_map[name]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"Bad LoRA shapes for {name}: A={a.shape}, B={b.shape}")
        pairs.append((name, a, b))

    del lora_reader, lora_a_map, lora_b_map
    gc.collect()

    # 2. Validate every target tensor in base GGUF and record offsets.
    base_reader = gguf.GGUFReader(str(base_path))
    base_arch = _read_str_field(base_reader, "general.architecture")
    if base_arch != lora_arch:
        raise ValueError(f"Architecture mismatch: base={base_arch!r}, lora={lora_arch!r}")

    base_map = {t.name: t for t in base_reader.tensors}
    targets: list[tuple[str, int, int, int, int, np.ndarray, np.ndarray]] = []
    for name, a, b in pairs:
        bt = base_map.get(name)
        if bt is None:
            raise ValueError(f"Base tensor missing: {name}")
        if bt.tensor_type != gguf.GGMLQuantizationType.Q8_0:
            raise ValueError(f"Base tensor {name} is {bt.tensor_type}, expected Q8_0 (8)")
        if len(bt.shape) != 2:
            raise ValueError(f"Base tensor {name} expected 2D, got shape={bt.shape}")
        ne0, ne1 = int(bt.shape[0]), int(bt.shape[1])
        if ne0 % 32 != 0:
            raise ValueError(f"Base tensor {name} ne0={ne0} not divisible by 32")
        expected_bytes = (ne0 * ne1 // 32) * 34
        n_bytes = int(bt.n_bytes)
        if n_bytes != expected_bytes:
            raise ValueError(f"Base tensor {name} n_bytes={n_bytes} != expected {expected_bytes}")
        if a.shape[1] != ne0 or b.shape[0] != ne1:
            raise ValueError(f"Shape mismatch for {name}: base=({ne1},{ne0}), A={a.shape}, B={b.shape}")
        targets.append((name, int(bt.data_offset), n_bytes, ne0, ne1, a, b))

    del base_map, base_reader
    gc.collect()

    # 3. Stage atomic temp file when --out != --base, then merge Q8_0 tensors in-place.
    if not write_in_place:
        assert target_path is not None
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}"
        shutil.copyfile(base_path, tmp_path)
        write_path = tmp_path
    else:
        write_path = base_path

    total_bytes = 0
    max_delta_abs = 0.0
    max_quant_err = 0.0
    try:
        with write_path.open("r+b") as f:
            for idx, (name, offset, n_bytes, ne0, ne1, a, b) in enumerate(targets, 1):
                rank = int(b.shape[1])
                scale = (lora_scale * alpha / float(rank)) if alpha != 0.0 else lora_scale

                f.seek(offset)
                raw = f.read(n_bytes)
                if len(raw) != n_bytes:
                    raise IOError(f"Short read for {name}: got {len(raw)} of {n_bytes}")

                raw_2d = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, (ne0 // 32) * 34)
                w = gguf.quants.dequantize(raw_2d, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
                if w.shape != (ne1, ne0):
                    raise RuntimeError(f"Dequant shape mismatch for {name}: {w.shape} != {(ne1, ne0)}")

                delta = (b @ a) * np.float32(scale)
                max_delta_abs = max(max_delta_abs, float(np.max(np.abs(delta))))
                w_merged = w + delta

                q_new = gguf.quants.quantize(w_merged, gguf.GGMLQuantizationType.Q8_0)
                if q_new.nbytes != n_bytes:
                    raise RuntimeError(f"Quant size mismatch for {name}: {q_new.nbytes} != {n_bytes}")

                if idx == 1 or idx == len(targets):
                    w_check = gguf.quants.dequantize(q_new, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
                    max_quant_err = max(max_quant_err, float(np.max(np.abs(w_check - w_merged))))

                f.seek(offset)
                f.write(q_new.tobytes())
                total_bytes += n_bytes

            f.flush()
            os.fsync(f.fileno())
        if tmp_path is not None:
            assert target_path is not None
            os.replace(tmp_path, target_path)
            tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    assert target_path is not None
    final_size = target_path.stat().st_size
    if final_size != orig_size:
        raise RuntimeError(f"File size changed after in-place merge: {final_size} != {orig_size}")

    dt = time.monotonic() - t0
    print(
        f"MERGE_Q8_INPLACE_OK merged={len(targets)} alpha={alpha} scale_factor={lora_scale} "
        f"bytes_modified={total_bytes} file_bytes={final_size} "
        f"max_delta_abs={max_delta_abs:.6e} sample_quant_max_err={max_quant_err:.6e} wall_s={dt:.2f}"
    )
    return {
        "merged": len(targets),
        "bytes_modified": total_bytes,
        "file_bytes": final_size,
        "max_delta_abs": max_delta_abs,
        "sample_quant_max_err": max_quant_err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge a LoRA GGUF adapter into Q8_0 base tensors with zero file bloat.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic Q8_0 round-trip numerical self-test")
    ap.add_argument("--base", type=Path, help="Base GGUF path")
    ap.add_argument("--lora", type=Path, help="LoRA adapter GGUF path")
    ap.add_argument("--out", type=Path, default=None, help="Optional output GGUF path (atomic write; defaults to in-place)")
    ap.add_argument("--scale", type=float, default=1.0, help="Additional multiplier on LoRA delta (default: 1.0)")
    ap.add_argument("--expected-pairs", type=int, default=224, help="Expected lora_a/lora_b pair count (0 disables check)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.base is None or args.lora is None:
        ap.error("--base and --lora are required unless --self-test is given")
    merge_inplace(
        args.base,
        args.lora,
        lora_scale=args.scale,
        expected_pairs=args.expected_pairs,
        out_path=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
