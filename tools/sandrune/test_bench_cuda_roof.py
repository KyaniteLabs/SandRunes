"""Unit checks for the CUDA roof receipt contract."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.sandrune import bench_cuda_roof as cuda
from tools.sandrune import bench_memory_roof as roof


def raw_roof(size_mib=48):
    """Deterministic receipt data for exercising validators without a CUDA runtime."""
    dev = dict(
        index=0, name="CUDA test device", device_uuid="1" * 32, major=12, minor=0, context_bytes=0,
        arch="sm_120", integrated=False, total_global_mem=8 << 30,
        device_local_total_bytes=8 << 30, device_local_available_bytes=2 << 30,
        multi_processor_count=17, warp_size=32, regs_per_block=65536,
        regs_per_multiprocessor=65536, shared_mem_per_block_optin=65536,
        shared_mem_per_block=49152, max_threads_per_multiprocessor=1024,
        max_threads_per_block=1024, max_blocks_per_multiprocessor=16,
        driver_version="13000", api_version="13000", l2_cache_size=2 << 20,
    )
    names = ("stream_read_uvec4", "stream_copy_uvec4", *cuda.LAYOUTS,
             *(f"fp32_{x}" for x in roof.FMA_SWEEP_POINTS), "peak_half")
    stats = dict(samples_us=[150.0, 200.0, 170.0] * 2 + [175.0])
    size_bytes = size_mib << 20
    audit = cuda.audit_checksums(size_bytes)
    return dict(device=dev, generated_at=datetime.now(timezone.utc).isoformat(),
                validation_ok=True, vram_peak_bytes=2 * size_bytes, fill_entropy=audit["stream_copy_uvec4"],
                size_bytes=size_bytes, reps=7, iters=2, alloc_limit_bytes=128 << 20,
                measurements={name: dict(deepcopy(stats), checksum=audit[name], expected_checksum=audit[name], audit_checksum=audit[name]) for name in names})


def make_receipt(raw=None):
    raw = raw if raw is not None else raw_roof()
    data = cuda.build_receipt(raw, size_mib=raw["size_bytes"] >> 20,
                              max_vram_mib=128, reps=raw["reps"], iters=2)
    return reseal(data)


def reseal(data, **updates):
    body = {k: v for k, v in data.items() if k not in ("manifest", "receipt_sha256")}
    cfg = body["config"]
    manifest = data.get("manifest", dict(
        arch=body["device"]["arch"], shape=[cfg["size_bytes"]], rounds=cfg["reps"],
        invocation_id="1" * 32, probe_sha256=cuda.file_sha256(cuda.SOURCE),
        header_sha256=cuda.file_sha256(cuda.HEADER),
        probe_binary_sha256="d" * 64, nvcc_version="test",
    ))
    return cuda.seal_receipt(body, {**manifest, **updates})


class CudaRoofTests(unittest.TestCase):
    def test_shared_schema_and_loader(self):
        result = make_receipt()
        self.assertIs(cuda.validate_device(result["device"]), result["device"])
        self.assertEqual(result, cuda.validate_cuda_roof_receipt(result))
        self.assertEqual(result["config"]["requested_device_bytes"], 96 << 20)
        self.assertEqual(result["fma_sweep"][-1]["flops"], (96 << 20) * 64)
        self.assertEqual(result["fp16_fma"]["flops"], (96 << 20) * 256)
        self.assertGreater(result["stream_copy_gbs"], result["stream_read_gbs"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "receipt.json"
            path.write_text(json.dumps(result), encoding="ascii")
            self.assertEqual(roof.load_receipt_json(path), result)

    def test_coldness_strictly_exceeds_four_l2(self):
        raw = raw_roof()
        raw["device"]["l2_cache_size"] = 12 << 20
        result = make_receipt(raw)
        self.assertTrue(result["cache_assisted"])
        self.assertEqual(result["calibration_status"], "insufficient_budget")
        self.assertFalse(result["ceiling_proven"])
        self.assertFalse(result["dram_roof_certifiable"])

    def test_budget_too_small_to_launch_returns_status(self):
        device = {**raw_roof()["device"], "context_bytes": 126 << 20, "l2_cache_size": 48 << 20}
        with patch.object(cuda, "compile_cuda") as compile_cuda, patch.object(cuda, "compiler_version", return_value="test"):
            result = cuda.run_probe(discovery=device)
        self.assertEqual(result["calibration_status"], "insufficient_budget")
        self.assertIsNone(result["empirical_dram_roof_gbps"])
        self.assertTrue(result["cache_assisted"])
        self.assertFalse(result["ceiling_proven"])
        compile_cuda.assert_not_called()

    def test_uma_roof_live_cap_counts_host_staging(self):
        raw = raw_roof(16)
        raw["device"]["integrated"] = True
        with self.assertRaisesRegex(RuntimeError, "VRAM cap"):
            make_receipt(raw)
        raw["vram_peak_bytes"] = 5 * raw["size_bytes"]
        self.assertEqual(make_receipt(raw)["vram_peak_bytes"], 5 * raw["size_bytes"])

    def test_bad_checksum_or_copy_rejected(self):
        raw = raw_roof()
        raw["measurements"]["peak_half"]["expected_checksum"] = 17
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            make_receipt(raw)
        raw = raw_roof()
        raw["fill_entropy"] = 17
        with self.assertRaisesRegex(RuntimeError, "copy checksum"):
            make_receipt(raw)

    def test_audit_checksum_rejects_matching_forged_values(self):
        raw = raw_roof()
        raw["measurements"]["fp32_4"].update(checksum=17, expected_checksum=17, audit_checksum=17)
        with self.assertRaisesRegex(RuntimeError, "Python FNV checksum"):
            make_receipt(raw)

    def test_missing_samples_stale_receipt_and_memory_guard(self):
        raw = raw_roof()
        raw["measurements"]["fp32_4"]["samples_us"].pop()
        with self.assertRaisesRegex(RuntimeError, "incomplete CUDA timings"):
            make_receipt(raw)
        raw = raw_roof()
        raw["generated_at"] = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        with self.assertRaisesRegex(RuntimeError, "freshness"):
            make_receipt(raw)
        raw = raw_roof()
        raw["vram_peak_bytes"] = 129 << 20
        with self.assertRaisesRegex(RuntimeError, "VRAM cap"):
            make_receipt(raw)

    def test_manifest_hash_detects_tampering(self):
        sealed = make_receipt()
        self.assertEqual(cuda.validate_cuda_roof_receipt(sealed), sealed)
        sealed["manifest"]["invocation_id"] = "2" * 32
        with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
            cuda.validate_cuda_roof_receipt(sealed)

    def test_missing_seal_and_invalid_manifest_fields(self):
        for key in ("manifest", "receipt_sha256"):
            bad = make_receipt()
            del bad[key]
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                cuda.validate_cuda_roof_receipt(bad)
        for key in ("probe_sha256", "header_sha256", "probe_binary_sha256", "nvcc_version", "arch"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                cuda.validate_cuda_roof_receipt(reseal(make_receipt(), **{key: None}))

    def test_resealed_checksum_tamper(self):
        data = make_receipt()
        data["fp16_fma"].update(checksum=17, expected_checksum=17)
        data["checksums"]["peak_half"] = 17
        with self.assertRaisesRegex(RuntimeError, "Python FNV checksum"):
            cuda.validate_cuda_roof_receipt(reseal(data))

    def test_sample_count_and_variance(self):
        for reps, samples in ((3, [100.0] * 3), (7, [100.0] * 7), (3, [100.0, 101.0, 102.0])):
            raw = raw_roof()
            raw["reps"] = reps
            raw["measurements"]["stream_read_uvec4"]["samples_us"] = samples
            for block in raw["measurements"].values():
                block["samples_us"] = block["samples_us"][:reps]
            data = cuda.validate_cuda_roof_receipt(make_receipt(raw))
            self.assertFalse(data["dram_roof_certifiable"])
            self.assertIsNone(data["empirical_dram_roof_gbps"])
            self.assertEqual(data["calibration_status"], "uncalibrated_insufficient_samples")

    def test_derived_metrics_cannot_be_overridden(self):
        result = make_receipt()
        result["empirical_dram_roof_gbps"] *= 2
        with self.assertRaisesRegex(RuntimeError, "inconsistent CUDA roof"):
            cuda.validate_cuda_roof_receipt(reseal(result))

    def test_resealed_forged_source_or_header_hashes_rejected(self):
        for key in ("probe_sha256", "header_sha256"):
            forged = reseal(make_receipt(), **{key: "0" * 64})
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, f"invalid CUDA manifest {key}"):
                cuda.validate_cuda_roof_receipt(forged)

    def test_native_budget_exceeded_returns_structured_receipt(self):
        dev = raw_roof()["device"]
        with tempfile.TemporaryDirectory() as temp:
            fake_bin = Path(temp) / "cuda_roof_probe"
            fake_bin.write_bytes(b"fake-cuda-probe")
            other_bin = Path(temp) / "other_probe"
            other_bin.write_bytes(b"different-cuda-probe")
            with patch.object(cuda, "compiler_version", return_value="nvcc-test"), \
                 patch.object(cuda, "invoke", side_effect=cuda.CudaBudgetExceeded("CUDA live memory delta exceeds cap")):
                rec = cuda.run_probe(discovery=dev, max_vram_mib=128, probe_bin=fake_bin)
            self.assertEqual(rec["calibration_status"], "insufficient_budget")
            self.assertTrue(rec["cache_assisted"])
            self.assertFalse(rec["ceiling_proven"])
            self.assertFalse(rec["validation_ok"])
            self.assertEqual(cuda.validate_cuda_roof_receipt(rec, probe_bin=fake_bin), rec)
            with self.assertRaisesRegex(RuntimeError, "binary hash mismatch"):
                cuda.validate_cuda_roof_receipt(rec, probe_bin=other_bin)


if __name__ == "__main__":
    unittest.main()
