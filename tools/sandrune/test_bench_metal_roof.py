"""Metal and Vulkan share the same silicon roof contract."""

import json
import unittest
import sys
import subprocess
import tempfile
from pathlib import Path

from tools.sandrune import bench_memory_roof as roof, bench_metal_roof as metal
from tools.sandrune.test_bench_memory_roof import make_valid_receipt


def fixture(backend="metal"):
    data = make_valid_receipt()
    data.update(backend=backend, validation_ok=True)
    data["device"]["name"] = "Intel(R) UHD Graphics 630 (CML GT2)"
    size_mib = 128 if backend == "metal" else 256
    size = size_mib << 20
    data["config"].update(
        size_mib=size_mib, size_bytes=size, requested_device_bytes=2 * size
    )
    for name, work in (("stream_read_uvec4", size), ("stream_copy_uvec4", 2 * size)):
        block = data[name]
        med = work / block["gbs"] / 1000
        block.update(
            bytes=work,
            median_us=med,
            p95_us=med,
            samples_us=[med * (1 - 1e-8)] + [med] * 10,
            checksum=data["checksums"][name],
        )
    for block in data["fma_sweep"]:
        work = size * (2 if backend == "metal" else 1)
        us = work / block["achieved_gbs"] / 1000
        block.update(bytes=work, flops=work * block["flops_per_byte"], median_us=us,
                     p95_us=us, samples_us=[us * (1 - 1e-8)] + [us] * 10)
    if backend == "metal":
        data["device"].update(
            name="Apple A17 Pro GPU", driver_name="apple_metal", vendor_id=0x106B
        )
        data["stream_read_contig"] = dict(data["stream_read_uvec4"])
        data.update(throttled=False, low_power=False,
                    power_before={"thermal_state": 0, "low_power": False},
                    power_after={"thermal_state": 0, "low_power": False})
        data["checksums"].update(
            fill_entropy=data["checksums"]["stream_copy_uvec4"], peak_half=123
        )
        ops = 65536 * 1024 * 32
        us = ops / 2e6
        data.update(
            slc_bytes=24 << 20, working_set_bytes=2 * size,
            checksum_algorithm="FNV-1a-32",
            ci95_low_gbps=32.0,
            ci95_low_tflops=2.0,
            measured_peak_tflops=2.0,
            fp16_fma=dict(flops=ops, median_us=us, samples_us=[us * (1 - 1e-8)] + [us] * 10, checksum=123),
        )
        checks = data["checksums"]
        checks.pop("strided_qblock_read")
        checks.pop("fma_intensity_sweep")
        entries = {**data["strided_modes"], "peak_half": data["fp16_fma"],
                   **{f"fp32_{b['flops_per_byte']}": b for b in data["fma_sweep"]}}
        for name in ("stream_read_uvec4", "stream_read_contig", "stream_copy_uvec4"):
            entries[name] = data[name]
        for i, (name, entry) in enumerate(entries.items()):
            value = checks.setdefault(name, i + 1234)
            entry.update(checksum=value, expected_checksum=value)
    return data


class TestMetalRoof(unittest.TestCase):
    def test_schema_roundtrip(self):
        obj = fixture()
        self.assertEqual(
            metal.parse_receipt(json.dumps(obj)),
            roof.validate_silicon_roof_receipt(obj),
        )
        self.assertEqual(
            roof.validate_independent_roof(fixture("vulkan"), "vulkan")[
                "peak_fp32_gflops"
            ],
            400.0,
        )

    def test_all_cpu_references_required(self):
        for i in range(15):
            for field in ("checksum", "expected_checksum"):
                obj = fixture()
                entries = [obj["stream_read_uvec4"], obj["stream_copy_uvec4"], obj["stream_read_contig"], obj["fp16_fma"],
                           *obj["strided_modes"].values(), *obj["fma_sweep"]]
                with self.subTest(i=i, field=field):
                    entries[i][field] ^= 1
                    with self.assertRaises(RuntimeError):
                        metal.validate_metal_roof_receipt(obj)
                    del entries[i][field]
                    with self.assertRaises(RuntimeError):
                        metal.validate_metal_roof_receipt(obj)

    def test_shared_evidence_failures(self):
        from datetime import datetime, timedelta, timezone
        for backend in ("vulkan", "metal"):
            for change in (
                lambda d: d.pop("generated_at"),
                lambda d: d.update(generated_at="2001-01-01T00:00:00Z"),
                lambda d: d.update(generated_at="2026-02-31T00:00:00Z"),
                lambda d: d.update(generated_at="2099-01-01T00:00:00Z"),
                lambda d: d.update(cache_assisted=True),
                lambda d: d["device"].update(timing_source="host_wall_clock"),
                lambda d: d.update(stream_read_gbs=10**400),
            ):
                obj = fixture(backend)
                change(obj)
                with self.assertRaises(RuntimeError):
                    roof.validate_independent_roof(obj, backend)
            obj = fixture(backend)
            obj["generated_at"] = (datetime.now(timezone.utc) - timedelta(hours=169)).isoformat()
            roof.validate_independent_roof(obj, backend, max_receipt_age_hours=170)
            with self.assertRaises(RuntimeError):
                roof.validate_independent_roof(obj, backend)

    def test_legacy_calibrate_without_confidence(self):
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roof.json"
            path.write_text(json.dumps(fixture("vulkan")))
            for value in ("31.68", "32"):
                with redirect_stdout(StringIO()) as output:
                    roof.main(["calibrate", "--receipt", str(path), "--measured-gbs", value])
                data = json.loads(output.getvalue())
                self.assertEqual(data["saturation_band"], "unresolved")
                self.assertEqual(data["roof_verdict"], "unresolved")

    def test_standalone_receipt_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "receipt.json"
            for backend in ("metal", "vulkan"):
                obj = fixture(backend)
                command = [sys.executable, metal.__file__, "--backend", backend, "--roof-receipt", str(path)]
                for payload in (json.dumps(obj), '{"success":true', json.dumps(dict(obj, generated_at="old")),
                                json.dumps(obj)):
                    path.write_text(payload)
                    run = subprocess.run(command, cwd=temp, capture_output=True, text=True, timeout=10)
                    if payload == json.dumps(obj):
                        self.assertEqual(run.returncode, 0, run.stderr)
                        self.assertEqual(json.loads(run.stdout), obj)
                    else:
                        self.assertNotEqual(run.returncode, 0)
                        self.assertFalse(run.stdout)

    def test_rejects_thermal_and_low_power_evidence(self):
        for field in ("throttled", "low_power"):
            obj = fixture()
            obj[field] = True
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "throttled"):
                metal.validate_metal_roof_receipt(obj)

    def test_vulkan_small_apu_plateau_does_not_admit_rx_6900_xt(self):
        size = 64 << 20
        obj = fixture("vulkan")
        obj["config"].update(size_mib=64, size_bytes=size, requested_device_bytes=2 * size)
        for block in (obj["stream_read_uvec4"], obj["stream_copy_uvec4"], *obj["fma_sweep"]):
            for key in ("bytes", "median_us", "p95_us", "flops"):
                if key in block:
                    block[key] /= 4
                    if key in ("bytes", "flops"):
                        block[key] = int(block[key])
            block["samples_us"] = [t / 4 for t in block["samples_us"]]
        obj.update(empirical_cold_verified=True, cache_knee_bytes=0,
                   cache_knee_small_us=1000., cache_knee_large_us=2000.)
        roof.validate_independent_roof(obj, "vulkan")
        obj["device"].update(name="AMD Radeon RX 6900 XT", device_type="discrete_gpu",
                             vendor_id=0x1002, vendor="AMD")
        with self.assertRaisesRegex(RuntimeError, "invalid cold pool"):
            roof.validate_independent_roof(obj, "vulkan")

    def test_rejects_invariant_timings(self):
        obj = fixture()
        block = obj["stream_read_contig"]
        block["samples_us"] = [block["median_us"]] * obj["config"]["reps"]
        with self.assertRaisesRegex(RuntimeError, "invariant GPU timings"):
            metal.validate_metal_roof_receipt(obj)

    def test_invalid_evidence(self):
        for change in (
            lambda d: d.update(validation_ok=1),
            lambda d: d.update(cache_assisted=True),
            lambda d: d["checksums"].update(stream_read_uvec4=123),
            lambda d: d["checksums"].update(fill_entropy=1),
            lambda d: d["config"].update(
                size_mib=16, size_bytes=16 << 20, requested_device_bytes=32 << 20
            ),
            lambda d: d.update(ci95_low_gbps=42),
            lambda d: d.update(measured_peak_tflops=4.0),
            lambda d: d["fp16_fma"].update(samples_us=[]),
            lambda d: d["stream_read_uvec4"].update(samples_us=[False] * 11),
        ):
            obj = fixture()
            change(obj)
            with self.assertRaises(RuntimeError):
                metal.parse_receipt(json.dumps(obj))
        with self.assertRaises(RuntimeError):
            metal.parse_receipt('{"value":NaN}')

    @unittest.skipUnless(sys.platform == "darwin", "requires Xcode and Metal SDKs")
    def test_apple_sdk_builds(self):
        from tools.sandrune.evolve.kernel_space import KernelGenome
        from tools.sandrune.evolve.msl_emitter import compile_msl

        has_iphoneos = (
            subprocess.run(
                ["xcrun", "--sdk", "iphoneos", "--show-sdk-path"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
        root = Path(__file__).parent
        with tempfile.TemporaryDirectory() as tmp:
            for path in (
                root / "metal_roof_probe.mm",
                root / "evolve" / "metal_runner.mm",
            ):
                metal.build_metal_binary(path, Path(tmp) / path.stem)
                if has_iphoneos:
                    subprocess.run(
                        [
                            "xcrun",
                            "-sdk",
                            "iphoneos",
                            "clang++",
                            "-arch",
                            "arm64",
                            "-std=c++17",
                            "-fobjc-arc",
                            "-DSANDRUNE_EMBEDDED",
                            "-fsyntax-only",
                            str(path),
                        ],
                        check=True,
                    )
            for sdk in ("macosx", "iphoneos"):
                if (
                    subprocess.run(
                        ["xcrun", "-sdk", sdk, "-f", "metal"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    ).returncode
                    != 0
                ):
                    continue
                for op in ("mul_mat_vec_fp", "mul_mm_scalar"):
                    g = KernelGenome(op, "f16", "apple_a17_pro_metal")
                    self.assertTrue(
                        compile_msl(g, Path(tmp) / "kernel.metal", sdk).is_file()
                    )
                source = (
                    (root / "metal_roof_probe.mm")
                    .read_text()
                    .split('R"msl(')[1]
                    .split(')msl"')[0]
                )
                path = Path(tmp) / "roof.metal"
                path.write_text(source, encoding="ascii")
                subprocess.run(
                    [
                        "xcrun",
                        "-sdk",
                        sdk,
                        "metal",
                        "-c",
                        str(path),
                        "-o",
                        str(path.with_suffix(".air")),
                    ],
                    check=True,
                )
