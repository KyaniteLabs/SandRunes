"""Measure and validate a native CUDA memory and arithmetic roof."""

import argparse
import hashlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
from functools import reduce
from operator import xor
import subprocess
import sys
import tempfile
import uuid

if __package__:
    from . import bench_memory_roof as roof
else:
    import bench_memory_roof as roof

SOURCE = Path(__file__).with_name("cuda_roof_probe.cu")
HEADER = SOURCE.with_name("cuda_bench.cuh")
MIB = 1 << 20
MAX_VRAM_MIB = 149
MAX_RECEIPT_AGE_HOURS = 24.0
CHECKSUM_BYTES = 64
LAYOUTS = dict(zip(roof.STRIDED_MODES, (144, 18, 34, 144)))


class CudaUnavailable(roof.BackendUnavailable):
    """The compiler or selected CUDA device is unavailable."""


class CudaBudgetExceeded(RuntimeError):
    """The native CUDA memory guard rejected the requested working set."""


def find_nvcc():
    path = shutil.which("nvcc")
    if path:
        return path
    roots = [Path.home() / "cuda", Path("/usr/local/cuda")]
    if os.environ.get("CUDA_HOME"):
        roots.insert(0, Path(os.environ["CUDA_HOME"]))
    for root in roots:
        candidate = root / "bin" / "nvcc"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise CudaUnavailable("nvcc not found on PATH or in a CUDA toolkit")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal_receipt(data, manifest):
    receipt = {**data, "manifest": manifest}
    receipt["receipt_sha256"] = hashlib.sha256(
        roof.canonical_json_dumps(receipt).encode("ascii")
    ).hexdigest()
    return receipt


def compiler_version():
    return subprocess.run([find_nvcc(), "--version"], check=True, capture_output=True,
                          text=True, timeout=15).stdout.strip()


def validate_timestamp(value, max_age_hours=MAX_RECEIPT_AGE_HOURS):
    roof.require(math.isfinite(max_age_hours) and max_age_hours > 0, "invalid receipt age limit")
    roof.require(isinstance(value, str) and re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", value,
    ) is not None, "invalid CUDA UTC receipt timestamp")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    age = (datetime.now(timezone.utc) - stamp).total_seconds()
    roof.require(-60 <= age <= max_age_hours * 3600, "CUDA receipt outside freshness window")


def device_identity(dev):
    return tuple(dev[key] for key in (
        "index", "name", "device_uuid", "arch", "integrated", "l2_cache_size",
        "driver_version", "api_version",
    ))


def validate_device(dev):
    roof._strict_str(dev.get("name"), "name")
    uuid = dev.get("device_uuid")
    roof.require(isinstance(uuid, str) and re.fullmatch("[0-9a-f]{32}", uuid) is not None
                 and int(uuid, 16) != 0, "invalid CUDA device UUID")
    for key in ("total_global_mem", "device_local_total_bytes", "multi_processor_count", "warp_size",
                "regs_per_block", "regs_per_multiprocessor", "shared_mem_per_block",
                "max_threads_per_multiprocessor", "max_threads_per_block", "max_blocks_per_multiprocessor"):
        roof.require(roof._strict_int(dev.get(key), key) > 0, f"invalid CUDA attribute {key}")
    for key in ("index", "major", "minor", "shared_mem_per_block_optin", "l2_cache_size",
                "device_local_available_bytes", "context_bytes"):
        roof.require(roof._strict_int(dev.get(key), key) >= 0, f"invalid CUDA attribute {key}")
    roof.require(dev["arch"] == f"sm_{dev['major']}{dev['minor']}", "CUDA architecture mismatch")
    roof.require(dev["device_local_available_bytes"] <= dev["device_local_total_bytes"],
                 "invalid CUDA memory availability")
    roof._strict_bool(dev.get("integrated"), "integrated")
    for key in ("driver_version", "api_version"):
        roof._strict_str(dev.get(key), key)
    return dev


def compile_cuda(source, output, *, arch=None, includes=(), nvcc=None):
    cmd = [nvcc or find_nvcc(), "-std=c++17", "-O3"]
    if arch is None:
        cmd += ["-DSANDRUNE_DISCOVERY"]
    else:
        roof.require(re.fullmatch(r"sm_[0-9]+", arch) is not None, "invalid CUDA architecture")
        cmd += [f"-arch={arch}", "--ptxas-options=-v"]
    for path in includes:
        cmd += ["-I", str(path)]
    link = ["-ldl"] if sys.platform.startswith("linux") else []
    proc = subprocess.run([*cmd, str(source), "-o", str(output), *link],
                          capture_output=True, text=True, timeout=300)
    if proc.returncode:
        raise CudaUnavailable(f"CUDA compilation failed: {proc.stderr.strip()}")
    return proc.stderr + proc.stdout


def invoke(binary, *args):
    proc = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True, timeout=300)
    err = proc.stderr.strip()
    if proc.returncode == 2:
        raise CudaUnavailable(err)
    if proc.returncode == 3 or (
        proc.returncode and ("exceed live memory budget" in err or "exceeds cap" in err)
    ):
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
    values = raw.get("samples_us")
    roof.require(isinstance(values, list) and len(values) == reps, "incomplete CUDA timings")
    times = [roof._strict_number(x, "sample") for x in values]
    roof.require(all(x > 0 for x in times), "nonpositive CUDA event sample")
    ordered = sorted(times)
    q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    actual = roof._strict_int(raw.get("checksum"), "checksum")
    expected = roof._strict_int(raw.get("expected_checksum"), "expected_checksum")
    roof.require(0 < actual <= 0xffffffff and actual == expected, "CUDA FNV-1a checksum mismatch")
    return dict(checksum=actual, expected_checksum=expected, samples_us=times,
                median_us=statistics.median(times), iqr_us=q3 - q1,
                p95_us=ordered[math.ceil(0.95 * len(ordered)) - 1])


def fnv_bytes(data):
    checksum = 2166136261
    for byte in data:
        checksum = ((checksum ^ byte) * 16777619) & 0xffffffff
    return checksum


def audit_checksums(size):
    """Reconstruct the first 64 GPU output bytes for every probe kernel."""
    mask = 0xffffffff

    def word(i):
        value = (i + 42) & mask
        value = ((value ^ (value >> 16)) * 0x7feb352d) & mask
        value = ((value ^ (value >> 15)) * 0x846ca68b) & mask
        return value ^ (value >> 16)

    def fnv(words):
        return fnv_bytes(struct.pack("<16I", *words))

    def rounded(value, fmt):
        return struct.unpack(fmt, struct.pack(fmt, value))[0]

    prefix = [word(i) for i in range(16)]
    hashes = {
        "stream_copy_uvec4": fnv(prefix),
        "stream_read_uvec4": fnv([
            reduce(xor, (word(i + plane * (size // 64)) for plane in range(16)))
            for i in range(16)
        ]),
    }
    for name, stride in LAYOUTS.items():
        if name == "sb8_144b":
            values = [
                reduce(xor, (word(4 * (i + plane * (size // stride)) + j)
                             for plane in range(9) for j in range(4)))
                for i in range(16)
            ]
        else:
            width = stride // 2
            values = [
                sum((word(j // 2) >> (16 * (j % 2))) & 65535
                    for j in range(i * width, (i + 1) * width))
                for i in range(16)
            ]
        hashes[name] = fnv(values)
    for fpb in roof.FMA_SWEEP_POINTS:
        lookup = []
        for value in range(32):
            factor = rounded(0.999, "<f")
            for _ in range(4 * fpb):
                value = rounded(value * factor + 0.25, "<f")
            lookup.append(struct.unpack("<I", struct.pack("<f", value))[0])
        hashes[f"fp32_{fpb}"] = fnv([lookup[value & 31] for value in prefix])
    half = []
    for value in range(32):
        for _ in range(512):
            value = rounded(value * 0.998046875 + 0.25, "<e")
        half.append(struct.unpack("<H", struct.pack("<e", value))[0])
    hashes["peak_half"] = fnv([half[value & 31] | (half[(value >> 5) & 31] << 16)
                               for value in prefix])
    return hashes


def build_receipt(raw, *, size_mib, max_vram_mib, reps, iters):
    dev = validate_device(raw["device"])
    size = size_mib * MIB
    roof.require(raw.get("validation_ok") is True, "missing CUDA CPU checksum validation")
    for key, value in dict(size_bytes=size, reps=reps, iters=iters,
                           alloc_limit_bytes=max_vram_mib * MIB).items():
        roof.require(roof._strict_int(raw.get(key), key) == value, f"CUDA roof invocation mismatch: {key}")
    validate_timestamp(raw.get("generated_at"))
    peak = roof._strict_int(raw.get("vram_peak_bytes"), "vram_peak_bytes")
    working = (5 if dev["integrated"] else 2) * size
    roof.require(working + dev["context_bytes"] <= peak <= max_vram_mib * MIB
                 and working <= dev.get("available_budget_bytes", dev["device_local_available_bytes"] // 2),
                 "CUDA roof peak exceeds VRAM cap")
    cache_assisted = not size > 4 * dev["l2_cache_size"] > 0
    measurements = raw["measurements"]
    checksums = {"fill_entropy": roof._strict_int(raw["fill_entropy"], "fill_entropy")}

    result = dict(
        schema_version=roof.SCHEMA_VERSION, backend="cuda", units="GB/s (decimal), GFLOP/s, us",
        generated_at=raw["generated_at"], validation_ok=True, checksum_algorithm="FNV-1a-32",
        checksum_bytes=CHECKSUM_BYTES,
        device={**dev, "vendor": "NVIDIA", "vendor_id": 0x10de, "device_id": 0,
                "driver_name": "cuda", "driver_info": dev["arch"],
                "device_type": "integrated_gpu" if dev["integrated"] else "discrete_gpu",
                "timing_source": "gpu_timestamp", "timestamp_period_ns": 500.0,
                "timestamp_valid_bits": 64, "memory_budget_supported": True},
        config=dict(size_mib=size_mib, size_bytes=size, reps=reps, iters=iters, warmup=1,
                    alloc_limit_bytes=max_vram_mib * MIB, requested_device_bytes=2 * size),
        l2_cache_size=dev["l2_cache_size"], working_set_bytes=size, cache_assisted=cache_assisted,
        ceiling_proven=False,
        vram_peak_bytes=peak, checksums=checksums,
    )

    audited = audit_checksums(size)
    roof.require(checksums["fill_entropy"] == audited["stream_copy_uvec4"], "CUDA copy checksum mismatch")

    def metric(name):
        block = summarize(measurements[name], reps)
        checksum = roof._strict_int(measurements[name].get("audit_checksum"), "audit_checksum")
        roof.require(checksum == block["checksum"] == audited[name], f"CUDA {name} Python FNV checksum mismatch")
        block["audit_checksum"] = checksum
        checksums[name] = block["checksum"]
        return block

    for kind, traffic in (("read", size), ("copy", 2 * size)):
        key = f"stream_{kind}_uvec4"
        block = metric(key)
        block.update(bytes=traffic, gbs=traffic / block["median_us"] / 1000)
        result[key] = block
        result[f"stream_{kind}_gbs"] = block["gbs"]
    roof.require(checksums["stream_copy_uvec4"] == checksums["fill_entropy"], "CUDA copy checksum mismatch")
    bandwidth = max(result["stream_read_gbs"], result["stream_copy_gbs"])
    result["measured_stream_gbps"] = bandwidth
    layouts = {}
    for name, stride in LAYOUTS.items():
        blocks = size // stride
        logical = blocks * stride
        block = metric(name)
        rate = logical / block["median_us"] / 1000
        block.update(block_bytes=stride, num_rows=1, blocks_per_row=blocks,
                     logical_bytes=logical, effective_gbs=rate,
                     layout_efficiency_pct=100 * rate / bandwidth)
        layouts[name] = block
    checksums["strided_qblock_read"] = checksums["sb8_144b"]
    result.update(strided_modes=layouts,
                  layout_efficiency_pct={key: value["layout_efficiency_pct"] for key, value in layouts.items()},
                  sb8_vs_aos18_ratio=layouts["sb8_144b"]["effective_gbs"] / layouts["aos_18b"]["effective_gbs"],
                  sb8_vs_aos34_ratio=layouts["sb8_144b"]["effective_gbs"] / layouts["aos_34b"]["effective_gbs"])

    def compute(name, intensity):
        block = metric(name)
        flops = 2 * size * intensity
        block.update(bytes=2 * size, flops=flops, flops_per_byte=intensity,
                     achieved_gbs=2 * size / block["median_us"] / 1000,
                     achieved_gflops=flops / block["median_us"] / 1000)
        return block

    sweep = [compute(f"fp32_{fpb}", fpb) for fpb in roof.FMA_SWEEP_POINTS]
    half = compute("peak_half", 256)
    peak_fp32 = max(x["achieved_gflops"] for x in sweep)
    checksums["fma_intensity_sweep"] = checksums["fp32_64"]
    result.update(fma_sweep=sweep, peak_fp32_gflops=peak_fp32,
                  peak_fp32_tflops=peak_fp32 / 1000, peak_fp16_tflops=half["achieved_gflops"] / 1000,
                  fp16_fma=half, ridge_flop_per_byte=peak_fp32 / bandwidth)
    certifiable = not cache_assisted and all(
        len(block["samples_us"]) >= 7 and len(set(block["samples_us"])) > 1
        for block in (result["stream_read_uvec4"], result["stream_copy_uvec4"], *layouts.values(), *sweep, half)
    )
    result.update(dram_roof_certifiable=certifiable,
                  empirical_dram_roof_gbps=bandwidth if certifiable else None,
                  calibration_status="valid_dram_bound" if certifiable else
                  "insufficient_budget" if cache_assisted else "uncalibrated_insufficient_samples")
    return roof.validate_silicon_roof_receipt(result)


def validate_cuda_roof_receipt(data, *, probe_bin=None):
    """Verify provenance, then reconstruct the checksum and timing evidence."""
    data = roof._strict_dict(data, "CUDA roof receipt")
    manifest = roof._strict_dict(data.get("manifest"), "CUDA roof manifest")
    body = {k: v for k, v in data.items() if k not in ("manifest", "receipt_sha256")}
    roof.require(seal_receipt(body, manifest)["receipt_sha256"] == data.get("receipt_sha256"),
                 "CUDA roof receipt hash mismatch")
    roof.require(body.get("backend") == "cuda", "CUDA roof backend mismatch")
    device = validate_device(body["device"])
    cfg = roof._strict_dict(body.get("config"), "CUDA roof config")
    launched = body.get("validation_ok") is True
    expected_hashes = {"probe_sha256": file_sha256(SOURCE), "header_sha256": file_sha256(HEADER)}
    for key, expected_digest in expected_hashes.items():
        roof.require(isinstance(manifest.get(key), str) and re.fullmatch("[0-9a-f]{64}", manifest[key])
                     and manifest[key] == expected_digest,
                     f"invalid CUDA manifest {key}")
    if launched or probe_bin is not None:
        binary_digest = manifest.get("probe_binary_sha256")
        roof.require(isinstance(binary_digest, str) and re.fullmatch("[0-9a-f]{64}", binary_digest),
                     "invalid CUDA manifest probe_binary_sha256")
        roof.require(probe_bin is None or binary_digest == file_sha256(probe_bin),
                     "CUDA probe binary hash mismatch")
    roof.require(isinstance(manifest.get("nvcc_version"), str) and manifest["nvcc_version"].strip(),
                 "invalid CUDA manifest nvcc_version")
    size = roof._strict_int(cfg.get("size_bytes"), "size_bytes")
    reps = roof._strict_int(cfg.get("reps"), "reps")
    cap = roof._strict_int(cfg.get("alloc_limit_bytes"), "alloc_limit_bytes")
    roof.require(manifest.get("arch") == device["arch"] and manifest.get("shape") == [size]
                 and manifest.get("rounds") == reps, "CUDA manifest invocation mismatch")
    roof.require(0 < cap <= MAX_VRAM_MIB * MIB and cap % MIB == 0, "invalid CUDA receipt memory cap")
    if not launched:
        validate_timestamp(body.get("generated_at"))
        has_native_reason = isinstance(body.get("reason"), str) and bool(body["reason"].strip())
        roof.require(body.get("validation_ok") is False and size == 0
                     and body.get("calibration_status") == "insufficient_budget"
                     and body.get("cache_assisted") is True and body.get("ceiling_proven") is False
                     and body.get("dram_roof_certifiable") is False
                     and body.get("empirical_dram_roof_gbps") is None
                     and (_usable_probe_bytes(device, cap) < 4 * MIB or has_native_reason),
                     "invalid CUDA insufficient-budget receipt")
        return data
    data = roof.validate_silicon_roof_receipt(body)
    measurements = {name: data[name] for name in ("stream_read_uvec4", "stream_copy_uvec4")}
    measurements.update(data["strided_modes"])
    measurements.update({f"fp32_{x['flops_per_byte']}": x for x in data["fma_sweep"]})
    measurements["peak_half"] = data["fp16_fma"]
    raw = {**data, **cfg, "measurements": measurements,
           "fill_entropy": data["checksums"]["fill_entropy"]}
    rebuilt = build_receipt(raw, size_mib=cfg["size_mib"], max_vram_mib=cfg["alloc_limit_bytes"] // MIB,
                            reps=cfg["reps"], iters=cfg["iters"])
    def equal(left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        return type(left) is type(right) and left == right
    roof.require(equal(data, rebuilt), "inconsistent CUDA roof receipt")
    return seal_receipt(data, manifest)


def _usable_probe_bytes(device, cap):
    available = min(cap - device["context_bytes"] - 8 * MIB,
                    device.get("available_budget_bytes", device["device_local_available_bytes"] // 2))
    return available // (5 if device["integrated"] else 2)


def run_probe(*, device=0, size_mib=None, max_vram_mib=128, reps=7, iters=2, discovery=None, probe_bin=None):
    roof.require(type(max_vram_mib) is int and 1 <= max_vram_mib <= MAX_VRAM_MIB,
                 "CUDA VRAM cap must be between 1 and 149 MiB")
    dev = discovery if discovery is not None else discover_device(device)
    roof.require(size_mib is None or type(size_mib) is int and 4 <= size_mib <= 2048,
                 "CUDA roof size must be between 4 and 2048 MiB")
    target = 24 if dev["integrated"] else 48
    cold_min = 4 * dev["l2_cache_size"] // MIB + 1
    cap = max_vram_mib * MIB
    size_mib = min(size_mib if size_mib is not None else max(cold_min, target),
                   _usable_probe_bytes(dev, cap) // MIB)
    invocation_id = uuid.uuid4().hex
    manifest = dict(probe_sha256=file_sha256(SOURCE), header_sha256=file_sha256(HEADER),
                    nvcc_version=compiler_version(), arch=dev["arch"], invocation_id=invocation_id,
                    shape=[max(0, size_mib) * MIB], rounds=reps)
    if probe_bin is not None:
        manifest["probe_binary_sha256"] = file_sha256(probe_bin)
    if size_mib < 4:
        manifest["shape"] = [0]
        return seal_receipt(dict(
            backend="cuda", device=dev, generated_at=datetime.now(timezone.utc).isoformat(),
            cache_assisted=True, ceiling_proven=False, calibration_status="insufficient_budget",
            validation_ok=False, empirical_dram_roof_gbps=None, dram_roof_certifiable=False,
            config=dict(size_bytes=0, alloc_limit_bytes=cap, reps=reps),
        ), manifest)
    with tempfile.TemporaryDirectory(prefix="sandrune-cuda-") as temp:
        binary = Path(probe_bin).resolve() if probe_bin else Path(temp) / "cuda_roof_probe"
        if probe_bin is None:
            compile_cuda(SOURCE, binary, arch=dev["arch"])
        manifest["probe_binary_sha256"] = file_sha256(binary)
        try:
            raw = invoke(binary, device, size_mib, max_vram_mib, reps, iters, invocation_id)
        except CudaBudgetExceeded as exc:
            manifest["shape"] = [0]
            return seal_receipt(dict(
                backend="cuda", device=dev, generated_at=datetime.now(timezone.utc).isoformat(),
                cache_assisted=True, ceiling_proven=False, calibration_status="insufficient_budget",
                validation_ok=False, empirical_dram_roof_gbps=None, dram_roof_certifiable=False,
                reason=str(exc), config=dict(size_bytes=0, alloc_limit_bytes=cap, reps=reps),
            ), manifest)
    roof.require(raw.get("invocation_id") == invocation_id, "CUDA roof invocation mismatch")
    roof.require(device_identity(raw["device"]) == device_identity(dev), "CUDA roof device mismatch")
    receipt = build_receipt(raw, size_mib=size_mib, max_vram_mib=max_vram_mib, reps=reps, iters=iters)
    return seal_receipt(receipt, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--size-mib", type=int)
    parser.add_argument("--max-vram-mib", type=int, default=128)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--probe-bin", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    data = run_probe(device=args.device, size_mib=args.size_mib, max_vram_mib=args.max_vram_mib,
                     reps=args.reps, iters=args.iters, probe_bin=args.probe_bin)
    content = roof.canonical_json_dumps(data, indent=2)
    if args.json_out:
        args.json_out.write_text(content + "\n", encoding="ascii")
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
