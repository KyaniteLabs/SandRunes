"""Measure and validate a native CUDA memory and arithmetic roof."""

import argparse
from datetime import datetime, timezone
from functools import reduce
import hashlib
import json
import math
from operator import xor
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import uuid

try:
    from . import bench_memory_roof as roof, planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_memory_roof as roof  # type: ignore[no-redef]
    import planner_base as _pb  # type: ignore[no-redef]

SOURCE = Path(__file__).with_name("cuda_roof_probe.cu")
HEADER = SOURCE.with_name("cuda_bench.cuh")
MIB, MAX_VRAM_MIB, MAX_RECEIPT_AGE_HOURS, CHECKSUM_BYTES = 1 << 20, 149, 24.0, 64
LAYOUTS = dict(zip(roof.STRIDED_MODES, (144, 18, 34, 144)))


class CudaUnavailable(roof.BackendUnavailable):
    """The compiler or selected CUDA device is unavailable."""


class CudaBudgetExceeded(RuntimeError):
    """The native CUDA memory guard rejected the requested working set."""


def find_nvcc():
    if (path := shutil.which("nvcc")):
        return path
    roots = ([Path(os.environ["CUDA_HOME"])] if os.environ.get("CUDA_HOME") else []) + [Path.home() / "cuda", Path("/usr/local/cuda")]
    for root in roots:
        if (cand := root / "bin" / "nvcc").is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise CudaUnavailable("nvcc not found on PATH or in a CUDA toolkit")


def file_sha256(path):
    return _pb.sha256_file(path)


def seal_receipt(data, manifest):
    receipt = {**data, "manifest": manifest}
    receipt["receipt_sha256"] = hashlib.sha256(roof.canonical_json_dumps(receipt).encode("ascii")).hexdigest()
    return receipt


def compiler_version():
    return subprocess.run([find_nvcc(), "--version"], check=True, capture_output=True, text=True, timeout=15).stdout.strip()


def validate_timestamp(value, max_age_hours=MAX_RECEIPT_AGE_HOURS):
    roof.require(math.isfinite(max_age_hours) and max_age_hours > 0, "invalid receipt age limit")
    roof.require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", value) is not None, "invalid CUDA UTC receipt timestamp")
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(value.replace("Z", "+00:00"))).total_seconds()
    roof.require(-60 <= age <= max_age_hours * 3600, "CUDA receipt outside freshness window")


def device_identity(dev):
    return tuple(dev[k] for k in ("index", "name", "device_uuid", "arch", "integrated", "l2_cache_size", "driver_version", "api_version"))


def validate_device(dev):
    for key in ("name", "driver_version", "api_version"):
        roof._strict_str(dev.get(key), key)
    uid = dev.get("device_uuid")
    roof.require(isinstance(uid, str) and re.fullmatch("[0-9a-f]{32}", uid) is not None and int(uid, 16) != 0, "invalid CUDA device UUID")
    for key in ("total_global_mem", "device_local_total_bytes", "multi_processor_count", "warp_size", "regs_per_block", "regs_per_multiprocessor", "shared_mem_per_block", "max_threads_per_multiprocessor", "max_threads_per_block", "max_blocks_per_multiprocessor"):
        roof.require(roof._strict_int(dev.get(key), key) > 0, f"invalid CUDA attribute {key}")
    for key in ("index", "major", "minor", "shared_mem_per_block_optin", "l2_cache_size", "device_local_available_bytes", "context_bytes"):
        roof.require(roof._strict_int(dev.get(key), key) >= 0, f"invalid CUDA attribute {key}")
    roof.require(dev["arch"] == f"sm_{dev['major']}{dev['minor']}", "CUDA architecture mismatch")
    roof.require(dev["device_local_available_bytes"] <= dev["device_local_total_bytes"], "invalid CUDA memory availability")
    roof._strict_bool(dev.get("integrated"), "integrated")
    return dev


def compile_cuda(source, output, *, arch=None, includes=(), nvcc=None):
    cmd = [nvcc or find_nvcc(), "-std=c++17", "-O3"]
    if arch is None:
        cmd.append("-DSANDRUNE_DISCOVERY")
    else:
        roof.require(re.fullmatch(r"sm_[0-9]+", arch) is not None, "invalid CUDA architecture")
        cmd.extend([f"-arch={arch}", "--ptxas-options=-v"])
    for p in includes:
        cmd.extend(["-I", str(p)])
    proc = subprocess.run([*cmd, str(source), "-o", str(output), *(["-ldl"] if sys.platform.startswith("linux") else [])], capture_output=True, text=True, timeout=300)
    if proc.returncode:
        raise CudaUnavailable(f"CUDA compilation failed: {proc.stderr.strip()}")
    return proc.stderr + proc.stdout


def invoke(binary, *args):
    proc = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True, timeout=300)
    err = proc.stderr.strip()
    if proc.returncode == 2:
        raise CudaUnavailable(err)
    if proc.returncode == 3 or (proc.returncode and ("exceed live memory budget" in err or "exceeds cap" in err)):
        raise CudaBudgetExceeded(err or "CUDA native memory budget exceeded")
    if proc.returncode:
        raise RuntimeError(f"CUDA binary failed: {err}")
    return json.loads(proc.stdout, parse_constant=roof._reject_json_constant)


def discover_device(index=0):
    with tempfile.TemporaryDirectory(prefix="sandrune-cuda-") as temp:
        binary = Path(temp) / "cuda_discover"
        try:
            compile_cuda(SOURCE, binary)
            device = invoke(binary, index)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            raise CudaUnavailable(f"CUDA discovery failed: {exc}") from exc
    validate_device(device)
    roof.require(device["index"] == index, "CUDA discovery index mismatch")
    return device


def summarize(raw, reps):
    vals = raw.get("samples_us")
    roof.require(isinstance(vals, list) and len(vals) == reps, "incomplete CUDA timings")
    times = [roof._strict_number(x, "sample") for x in vals]
    roof.require(all(x > 0 for x in times), "nonpositive CUDA event sample")
    ordered = sorted(times)
    q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    actual, expected = roof._strict_int(raw.get("checksum"), "checksum"), roof._strict_int(raw.get("expected_checksum"), "expected_checksum")
    roof.require(0 < actual <= 0xffffffff and actual == expected, "CUDA FNV-1a checksum mismatch")
    return dict(checksum=actual, expected_checksum=expected, samples_us=times, median_us=statistics.median(times), iqr_us=q3 - q1, p95_us=ordered[math.ceil(0.95 * len(ordered)) - 1])


def fnv_bytes(data):
    h = 2166136261
    for byte in data:
        h = ((h ^ byte) * 16777619) & 0xffffffff
    return h


def audit_checksums(size):
    mask = 0xffffffff
    word = lambda i: (lambda v: ((v ^ (v >> 15)) * 0x846ca68b) & mask ^ ((((v ^ (v >> 15)) * 0x846ca68b) & mask) >> 16))((((i + 42) & mask) ^ (((i + 42) & mask) >> 16)) * 0x7feb352d & mask)
    fnv = lambda words: fnv_bytes(struct.pack("<16I", *words))
    rnd = lambda v, f: struct.unpack(f, struct.pack(f, v))[0]
    prefix = [word(i) for i in range(16)]
    hashes = {
        "stream_copy_uvec4": fnv(prefix),
        "stream_read_uvec4": fnv([reduce(xor, (word(i + p * (size // 64)) for p in range(16))) for i in range(16)]),
    }
    for name, stride in LAYOUTS.items():
        if name == "sb8_144b":
            vals = [reduce(xor, (word(4 * (i + p * (size // stride)) + j) for p in range(9) for j in range(4))) for i in range(16)]
        else:
            w = stride // 2
            vals = [sum((word(j // 2) >> (16 * (j % 2))) & 65535 for j in range(i * w, (i + 1) * w)) for i in range(16)]
        hashes[name] = fnv(vals)
    factor = rnd(0.999, "<f")
    for fpb in roof.FMA_SWEEP_POINTS:
        lut = []
        for v in range(32):
            for _ in range(4 * fpb):
                v = rnd(v * factor + 0.25, "<f")
            lut.append(struct.unpack("<I", struct.pack("<f", v))[0])
        hashes[f"fp32_{fpb}"] = fnv([lut[v & 31] for v in prefix])
    half = []
    for v in range(32):
        for _ in range(512):
            v = rnd(v * 0.998046875 + 0.25, "<e")
        half.append(struct.unpack("<H", struct.pack("<e", v))[0])
    hashes["peak_half"] = fnv([half[v & 31] | (half[(v >> 5) & 31] << 16) for v in prefix])
    return hashes


def build_receipt(raw, *, size_mib, max_vram_mib, reps, iters):
    dev = validate_device(raw["device"])
    size = size_mib * MIB
    roof.require(raw.get("validation_ok") is True, "missing CUDA CPU checksum validation")
    for k, v in dict(size_bytes=size, reps=reps, iters=iters, alloc_limit_bytes=max_vram_mib * MIB).items():
        roof.require(roof._strict_int(raw.get(k), k) == v, f"CUDA roof invocation mismatch: {k}")
    validate_timestamp(raw.get("generated_at"))
    peak = roof._strict_int(raw.get("vram_peak_bytes"), "vram_peak_bytes")
    working = (5 if dev["integrated"] else 2) * size
    roof.require(working + dev["context_bytes"] <= peak <= max_vram_mib * MIB and working <= dev.get("available_budget_bytes", dev["device_local_available_bytes"] // 2), "CUDA roof peak exceeds VRAM cap")
    cache_assisted = not size > 4 * dev["l2_cache_size"] > 0
    meas, checksums = raw["measurements"], {"fill_entropy": roof._strict_int(raw["fill_entropy"], "fill_entropy")}
    result = dict(
        schema_version=roof.SCHEMA_VERSION, backend="cuda", units="GB/s (decimal), GFLOP/s, us",
        generated_at=raw["generated_at"], validation_ok=True, checksum_algorithm="FNV-1a-32", checksum_bytes=CHECKSUM_BYTES,
        device={**dev, "vendor": "NVIDIA", "vendor_id": 0x10de, "device_id": 0, "driver_name": "cuda", "driver_info": dev["arch"], "device_type": "integrated_gpu" if dev["integrated"] else "discrete_gpu", "timing_source": "gpu_timestamp", "timestamp_period_ns": 500.0, "timestamp_valid_bits": 64, "memory_budget_supported": True},
        config=dict(size_mib=size_mib, size_bytes=size, reps=reps, iters=iters, warmup=1, alloc_limit_bytes=max_vram_mib * MIB, requested_device_bytes=2 * size),
        l2_cache_size=dev["l2_cache_size"], working_set_bytes=size, cache_assisted=cache_assisted, ceiling_proven=False, vram_peak_bytes=peak, checksums=checksums,
    )
    audited = audit_checksums(size)
    roof.require(checksums["fill_entropy"] == audited["stream_copy_uvec4"], "CUDA copy checksum mismatch")

    def metric(name):
        blk = summarize(meas[name], reps)
        ck = roof._strict_int(meas[name].get("audit_checksum"), "audit_checksum")
        roof.require(ck == blk["checksum"] == audited[name], f"CUDA {name} Python FNV checksum mismatch")
        blk["audit_checksum"] = checksums[name] = blk["checksum"]
        return blk

    for kind, traffic in (("read", size), ("copy", 2 * size)):
        key = f"stream_{kind}_uvec4"
        blk = metric(key)
        blk.update(bytes=traffic, gbs=traffic / blk["median_us"] / 1000)
        result[key], result[f"stream_{kind}_gbs"] = blk, blk["gbs"]
    roof.require(checksums["stream_copy_uvec4"] == checksums["fill_entropy"], "CUDA copy checksum mismatch")
    bw = result["measured_stream_gbps"] = max(result["stream_read_gbs"], result["stream_copy_gbs"])
    layouts = {}
    for name, stride in LAYOUTS.items():
        blocks = size // stride
        logical = blocks * stride
        blk = metric(name)
        rate = logical / blk["median_us"] / 1000
        blk.update(block_bytes=stride, num_rows=1, blocks_per_row=blocks, logical_bytes=logical, effective_gbs=rate, layout_efficiency_pct=100 * rate / bw)
        layouts[name] = blk
    checksums["strided_qblock_read"] = checksums["sb8_144b"]
    result.update(strided_modes=layouts, layout_efficiency_pct={k: v["layout_efficiency_pct"] for k, v in layouts.items()}, sb8_vs_aos18_ratio=layouts["sb8_144b"]["effective_gbs"] / layouts["aos_18b"]["effective_gbs"], sb8_vs_aos34_ratio=layouts["sb8_144b"]["effective_gbs"] / layouts["aos_34b"]["effective_gbs"])

    def compute(name, intensity):
        blk = metric(name)
        flops = 2 * size * intensity
        blk.update(bytes=2 * size, flops=flops, flops_per_byte=intensity, achieved_gbs=2 * size / blk["median_us"] / 1000, achieved_gflops=flops / blk["median_us"] / 1000)
        return blk

    sweep = [compute(f"fp32_{fpb}", fpb) for fpb in roof.FMA_SWEEP_POINTS]
    half = compute("peak_half", 256)
    peak_fp32 = max(x["achieved_gflops"] for x in sweep)
    checksums["fma_intensity_sweep"] = checksums["fp32_64"]
    result.update(fma_sweep=sweep, peak_fp32_gflops=peak_fp32, peak_fp32_tflops=peak_fp32 / 1000, peak_fp16_tflops=half["achieved_gflops"] / 1000, fp16_fma=half, ridge_flop_per_byte=peak_fp32 / bw)
    certifiable = not cache_assisted and all(len(b["samples_us"]) >= 7 and len(set(b["samples_us"])) > 1 for b in (result["stream_read_uvec4"], result["stream_copy_uvec4"], *layouts.values(), *sweep, half))
    result.update(dram_roof_certifiable=certifiable, empirical_dram_roof_gbps=bw if certifiable else None, calibration_status="valid_dram_bound" if certifiable else ("insufficient_budget" if cache_assisted else "uncalibrated_insufficient_samples"))
    return roof.validate_silicon_roof_receipt(result)


def validate_cuda_roof_receipt(data, *, probe_bin=None):
    data = roof._strict_dict(data, "CUDA roof receipt")
    manifest = roof._strict_dict(data.get("manifest"), "CUDA roof manifest")
    body = {k: v for k, v in data.items() if k not in ("manifest", "receipt_sha256")}
    roof.require(seal_receipt(body, manifest)["receipt_sha256"] == data.get("receipt_sha256"), "CUDA roof receipt hash mismatch")
    roof.require(body.get("backend") == "cuda", "CUDA roof backend mismatch")
    device, cfg = validate_device(body["device"]), roof._strict_dict(body.get("config"), "CUDA roof config")
    launched = body.get("validation_ok") is True
    for k, exp in (("probe_sha256", file_sha256(SOURCE)), ("header_sha256", file_sha256(HEADER))):
        roof.require(isinstance(manifest.get(k), str) and re.fullmatch("[0-9a-f]{64}", manifest[k]) and manifest[k] == exp, f"invalid CUDA manifest {k}")
    if launched or probe_bin is not None:
        bd = manifest.get("probe_binary_sha256")
        roof.require(isinstance(bd, str) and re.fullmatch("[0-9a-f]{64}", bd) and (probe_bin is None or bd == file_sha256(probe_bin)), "CUDA probe binary hash mismatch")
    roof.require(isinstance(manifest.get("nvcc_version"), str) and manifest["nvcc_version"].strip(), "invalid CUDA manifest nvcc_version")
    size, reps, cap = roof._strict_int(cfg.get("size_bytes"), "size_bytes"), roof._strict_int(cfg.get("reps"), "reps"), roof._strict_int(cfg.get("alloc_limit_bytes"), "alloc_limit_bytes")
    roof.require(manifest.get("arch") == device["arch"] and manifest.get("shape") == [size] and manifest.get("rounds") == reps, "CUDA manifest invocation mismatch")
    roof.require(0 < cap <= MAX_VRAM_MIB * MIB and cap % MIB == 0, "invalid CUDA receipt memory cap")
    if not launched:
        validate_timestamp(body.get("generated_at"))
        has_reason = isinstance(body.get("reason"), str) and bool(body["reason"].strip())
        roof.require(body.get("validation_ok") is False and size == 0 and body.get("calibration_status") == "insufficient_budget" and body.get("cache_assisted") is True and body.get("ceiling_proven") is False and body.get("dram_roof_certifiable") is False and body.get("empirical_dram_roof_gbps") is None and (_usable_probe_bytes(device, cap) < 4 * MIB or has_reason), "invalid CUDA insufficient-budget receipt")
        return data
    data = roof.validate_silicon_roof_receipt(body)
    meas = {n: data[n] for n in ("stream_read_uvec4", "stream_copy_uvec4")} | data["strided_modes"] | {f"fp32_{x['flops_per_byte']}": x for x in data["fma_sweep"]} | {"peak_half": data["fp16_fma"]}
    rebuilt = build_receipt({**data, **cfg, "measurements": meas, "fill_entropy": data["checksums"]["fill_entropy"]}, size_mib=cfg["size_mib"], max_vram_mib=cap // MIB, reps=reps, iters=cfg["iters"])
    def equal(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return type(a) is type(b) and a == b
    roof.require(equal(data, rebuilt), "inconsistent CUDA roof receipt")
    return seal_receipt(data, manifest)


def _usable_probe_bytes(device, cap):
    avail = min(cap - device["context_bytes"] - 8 * MIB, device.get("available_budget_bytes", device["device_local_available_bytes"] // 2))
    return avail // (5 if device["integrated"] else 2)


def run_probe(*, device=0, size_mib=None, max_vram_mib=128, reps=7, iters=2, discovery=None, probe_bin=None):
    roof.require(type(max_vram_mib) is int and 1 <= max_vram_mib <= MAX_VRAM_MIB, "CUDA VRAM cap must be between 1 and 149 MiB")
    dev = discovery if discovery is not None else discover_device(device)
    roof.require(size_mib is None or (type(size_mib) is int and 4 <= size_mib <= 2048), "CUDA roof size must be between 4 and 2048 MiB")
    cap = max_vram_mib * MIB
    size_mib = min(size_mib if size_mib is not None else max(4 * dev["l2_cache_size"] // MIB + 1, 24 if dev["integrated"] else 48), _usable_probe_bytes(dev, cap) // MIB)
    inv_id = uuid.uuid4().hex
    manifest = dict(probe_sha256=file_sha256(SOURCE), header_sha256=file_sha256(HEADER), nvcc_version=compiler_version(), arch=dev["arch"], invocation_id=inv_id, shape=[max(0, size_mib) * MIB], rounds=reps)
    if probe_bin is not None:
        manifest["probe_binary_sha256"] = file_sha256(probe_bin)

    def insuff(reason=None):
        manifest["shape"] = [0]
        body = dict(backend="cuda", device=dev, generated_at=datetime.now(timezone.utc).isoformat(), cache_assisted=True, ceiling_proven=False, calibration_status="insufficient_budget", validation_ok=False, empirical_dram_roof_gbps=None, dram_roof_certifiable=False, config=dict(size_bytes=0, alloc_limit_bytes=cap, reps=reps))
        if reason is not None:
            body["reason"] = reason
        return seal_receipt(body, manifest)

    if size_mib < 4:
        return insuff()
    with tempfile.TemporaryDirectory(prefix="sandrune-cuda-") as temp:
        binary = Path(probe_bin).resolve() if probe_bin else Path(temp) / "cuda_roof_probe"
        if probe_bin is None:
            compile_cuda(SOURCE, binary, arch=dev["arch"])
        manifest["probe_binary_sha256"] = file_sha256(binary)
        try:
            raw = invoke(binary, device, size_mib, max_vram_mib, reps, iters, inv_id)
        except CudaBudgetExceeded as exc:
            return insuff(str(exc))
    roof.require(raw.get("invocation_id") == inv_id, "CUDA roof invocation mismatch")
    roof.require(device_identity(raw["device"]) == device_identity(dev), "CUDA roof device mismatch")
    return seal_receipt(build_receipt(raw, size_mib=size_mib, max_vram_mib=max_vram_mib, reps=reps, iters=iters), manifest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (("--device", {"type": int, "default": 0}), ("--size-mib", {"type": int}), ("--max-vram-mib", {"type": int, "default": 128}), ("--reps", {"type": int, "default": 7}), ("--iters", {"type": int, "default": 2}), ("--probe-bin", {"type": Path}), ("--json-out", {"type": Path})):
        p.add_argument(flag, **kw)
    args = p.parse_args(argv)
    content = roof.canonical_json_dumps(run_probe(device=args.device, size_mib=args.size_mib, max_vram_mib=args.max_vram_mib, reps=args.reps, iters=args.iters, probe_bin=args.probe_bin), indent=2)
    if args.json_out:
        args.json_out.write_text(content + "\n", encoding="ascii")
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
