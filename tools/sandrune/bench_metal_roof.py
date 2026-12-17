"""Build/run on macOS, or validate a receipt exported from a signed iOS host.

For iOS, add metal_roof_probe.mm and evolve/metal_runner.mm to the app with
ARC, C++17 and SANDRUNE_EMBEDDED. Invoke the C entry points sandrune_metal_roof
and sandrune_metal_abba with argc/argv from a worker thread, supplying writable
--json-out paths. Use --metal-runner in Evolve for an external device adapter
that transfers both --source files and returns the app's JSON on stdout.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import bench_memory_roof as roof
    from .evolve.device_profiles import metal_slc_floor
else:
    import bench_memory_roof as roof
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.sandrune.evolve.device_profiles import metal_slc_floor

SCHEMA_VERSION = roof.SCHEMA_VERSION


def build_metal_binary(source: Path, output: Path) -> None:
    try:
        subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "clang++",
                "-std=c++17",
                "-O3",
                "-fobjc-arc",
                str(source),
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-o",
                str(output),
            ],
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise roof.BackendUnavailable(f"Metal compilation failed: {exc}") from exc


def validate_metal_roof_receipt(obj, max_receipt_age_hours=roof.DEFAULT_MAX_RECEIPT_AGE_HOURS):
    data = roof.validate_silicon_roof_receipt(obj, max_receipt_age_hours)
    dev = data["device"]
    roof.require(
        data.get("backend") == "metal"
        and dev["driver_name"] == "apple_metal"
        and dev["vendor_id"] == 0x106B,
        "expected Apple Metal receipt",
    )
    roof.require(
        data.get("checksum_algorithm") == "FNV-1a-32", "missing FNV-1a validation"
    )
    roof.require(data.get("throttled") is False and data.get("low_power") is False,
                 "Metal roof collected while throttled or in low-power mode")
    for key in ("power_before", "power_after"):
        power = roof._strict_dict(data.get(key), key)
        roof.require(roof._strict_int(power.get("thermal_state"), "thermal_state") in (0, 1)
                     and power.get("low_power") is False, "invalid Metal power telemetry")
    ck = data["checksums"]
    roof.require(
        ck["stream_copy_uvec4"] == ck["fill_entropy"], "copy checksum mismatch"
    )
    def verify(entry, name):
        entry = roof._strict_dict(entry, name)
        value = roof._strict_int(entry.get("checksum"), "checksum")
        expected = roof._strict_int(entry.get("expected_checksum"), "expected_checksum")
        roof.require(
            0 < value <= 0xFFFFFFFF and value == expected == roof._strict_int(ck.get(name), name),
            f"{name} FNV checksum mismatch",
        )

    size = data["config"]["size_bytes"]
    for name in ("stream_read_uvec4", "stream_read_contig", "stream_copy_uvec4"):
        verify(data[name], name)
    verify(data.get("fp16_fma"), "peak_half")
    for name, entry in data["strided_modes"].items():
        verify(entry, name)
    for entry in data["fma_sweep"]:
        verify(entry, f"fp32_{entry['flops_per_byte']}")
        roof.require(entry["bytes"] == 2 * size and math.isclose(
            entry["achieved_gbs"] * entry["flops_per_byte"], entry["achieved_gflops"], rel_tol=1e-6
        ), "wrong FP32 traffic or intensity")
    slc = metal_slc_floor(dev["name"])
    roof.require(data.get("working_set_bytes") == 2 * size > slc, "invalid Metal working set")
    roof.require(
        data["config"]["requested_device_bytes"] == 2 * data["config"]["size_bytes"],
        "wrong working set",
    )
    cold_threshold_bytes = max(slc // 2 + 1, 64 << 20)
    roof.independent_rates(data, fp16=False, cold_threshold_bytes=cold_threshold_bytes)
    bw, _, tf, _ = roof.independent_rates(data, fp16=True, cold_threshold_bytes=cold_threshold_bytes)
    for field, rate in (("ci95_low_gbps", bw), ("ci95_low_tflops", tf)):
        roof.require(
            math.isclose(
                roof._strict_number(data.get(field), field), rate, rel_tol=1e-6
            ),
            f"inconsistent {field}",
        )
    return data


def parse_receipt(text: str, max_receipt_age_hours=roof.DEFAULT_MAX_RECEIPT_AGE_HOURS):
    return validate_metal_roof_receipt(
        json.loads(text, parse_constant=roof._reject_json_constant), max_receipt_age_hours
    )


def run_probe(*, device=0, cold_pool_mib=128, iters=3, reps=11, probe_bin=None):
    with tempfile.TemporaryDirectory() as temp:
        binary = (
            Path(probe_bin).resolve() if probe_bin else Path(temp) / "metal_roof_probe"
        )
        if not probe_bin:
            build_metal_binary(Path(__file__).with_name("metal_roof_probe.mm"), binary)
        result = subprocess.run(
            [
                str(binary),
                "--device",
                str(device),
                "--cold-pool-mib",
                str(cold_pool_mib),
                "--iters",
                str(iters),
                "--reps",
                str(reps),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise roof.BackendUnavailable(result.stderr.strip() or "Metal probe failed")
        data = parse_receipt(result.stdout)
        cfg = data["config"]
        roof.require(
            (data["device"]["index"], cfg["size_mib"], cfg["iters"], cfg["reps"])
            == (device, cold_pool_mib, iters, reps),
            "probe configuration mismatch",
        )
        return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["metal", "vulkan"], default="metal")
    ap.add_argument("--max-receipt-age-hours", type=float, default=roof.DEFAULT_MAX_RECEIPT_AGE_HOURS)
    ap.add_argument("--roof-receipt", type=Path)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--cold-pool-mib", type=int, default=128)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--probe-bin", type=Path)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)
    if args.roof_receipt:
        data = roof.load_independent_roof(args.roof_receipt, args.backend, args.max_receipt_age_hours)
    elif args.backend == "vulkan":
        data = roof.run_probe(
            device=args.device,
            size_mib=args.cold_pool_mib,
            iters=args.iters,
            reps=args.reps,
            probe_bin=args.probe_bin,
        )
    else:
        data = run_probe(
            device=args.device,
            cold_pool_mib=args.cold_pool_mib,
            iters=args.iters,
            reps=args.reps,
            probe_bin=args.probe_bin,
        )
    text = roof.canonical_json_dumps(data, indent=2)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="ascii")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
