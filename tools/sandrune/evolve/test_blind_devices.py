"""Runtime discovery and ceiling regressions for devices absent from the tables."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from tools.sandrune.evolve import baremetal_cpu_eval as cpu
from tools.sandrune.evolve.bootstrap import (
    _parse_vulkaninfo_summary,
    load_probe_json,
    probe_host_device,
    seal_runtime_profile,
    verify_sealed_profile,
)
from tools.sandrune.evolve.cli import _ceiling_report
from tools.sandrune.evolve.device_profiles import matches_roof_device
from tools.sandrune.evolve.flywheel import diagnose_ceiling_gap
from tools.sandrune.evolve.hardware_eval import _vk_env_and_device_args
from tools.sandrune.evolve.kernel_space import KernelGenome
from tools.sandrune.test_bench_cuda_roof import make_receipt, raw_roof
from tools.sandrune.test_bench_metal_roof import fixture


class TestBlindDevices(unittest.TestCase):
    def test_vulkan_zero_uuid_is_absent(self):
        output = "GPU0:\n deviceName = Test GPU\n vendorID = 0x1002\n deviceUUID = " + "0" * 32
        self.assertEqual(_parse_vulkaninfo_summary(output)["device_uuid"], "")

    def test_unseen_occupancy_models_match_vendor(self):
        from tools.sandrune.evolve.device_profiles import compute_occupancy, get_device_profile

        for name in ("intel_uhd_gen9", "apple_agx_m1"):
            profile = get_device_profile(name)
            for regs in (64, 96, 128, 192):
                with self.subTest(name=name, regs=regs):
                    expected = compute_occupancy(profile, 128, regs, 4096)
                    self.assertEqual(compute_occupancy(replace(profile, name="unseen_model"),
                                                       128, regs, 4096), expected)

    def test_unseen_vulkan_probe_and_ceiling(self):
        for model, vendor in (
            ("NVIDIA GeForce RTX 5090", 0x10DE),
            ("Qualcomm Adreno 840", 0x5143),
            ("AMD Radeon RX 9070 XT", 0x1002),
        ):
            with self.subTest(model=model):
                uuid = "12345678-9abc-def0-1234-56789abcdef0"
                output = f"GPU0:\n deviceName = {model}\n vendorID = {vendor:#x}\n deviceUUID = {uuid}"
                with patch("tools.sandrune.evolve.bootstrap.shutil.which", return_value="vulkaninfo"), patch(
                    "tools.sandrune.evolve.bootstrap.subprocess.run"
                ) as run:
                    run.return_value.returncode = 0
                    run.return_value.stdout = output
                    probe = probe_host_device()
                self.assertEqual(_parse_vulkaninfo_summary(output)["device_name"], model)
                profile, _, _, _ = verify_sealed_profile(seal_runtime_profile(probe))
                self.assertEqual(_vk_env_and_device_args(0, profile)[1], ["--device-index", "0", "--device-uuid", profile.device_uuid])
                self.assertEqual(_vk_env_and_device_args(1, replace(profile, device_uuid=""))[1], ["--device-index", "1"])
                data = fixture("vulkan")
                data["device"].update(name=model, vendor_id=vendor, device_uuid=profile.device_uuid)
                self.assertTrue(matches_roof_device(profile, dict(data["device"], name=model.upper())))
                self.assertFalse(matches_roof_device(profile, dict(data["device"], device_uuid="f" * 32)))
                self.assertFalse(matches_roof_device(profile, dict(data["device"], vendor_id=0x106B)))
                args = (profile, "mul_mat_vec_fp", "f32", 4096, 1, 4096, 1000.)
                options = dict(roof_receipt=data, bytes_moved=32e6, flops=1e6, samples_us=[1000.] * 11)
                self.assertTrue(diagnose_ceiling_gap(*args, **options, cold_pool_bytes=256 << 20).ceiling_proven)
                self.assertFalse(diagnose_ceiling_gap(*args, **options, cold_pool_bytes=16 << 20).ceiling_proven)
                hotter = (replace(profile, slc_bytes_override=256 << 20), *args[1:])
                self.assertFalse(diagnose_ceiling_gap(*hotter, **options, cold_pool_bytes=128 << 20).ceiling_proven)
                genome = KernelGenome("mul_mat_vec_fp", "f32", profile.name)
                us = (4096 ** 2 * 4 + 4096 * 8) / 32000
                pair = dict(
                    ok=True, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True,
                    timing_source="gpu_timestamp", generated_at=data["generated_at"],
                    device_name=model, device_uuid=profile.device_uuid, b_median_us=us,
                    cold_pool_bytes=256 << 20, cache_assisted=False, samples_b_us=[us] * 11,
                )
                campaign = dict(
                    device=profile.name, backend="vulkan", eval_kind="hardware",
                    op=genome.op, quant=genome.quant_type, regime="4096x1x4096",
                    map_elites_best=dict(feasible=True, eval_kind="hardware", genome=genome.to_dict()),
                    map_elites_abba=pair,
                )
                self.assertFalse(_ceiling_report(campaign, data, "vulkan")["ceiling_proven"])
                pair["candidate_cold_pool_bytes"] = 256 << 20
                self.assertTrue(_ceiling_report(campaign, data, "vulkan")["ceiling_proven"])


    def test_unseen_cuda_identity_and_sealed_bootstrap(self):
        for name, major, minor, integrated in (
            ("NVIDIA GeForce RTX 5090", 12, 0, False),
            ("NVIDIA Jetson Thor", 11, 0, True),
        ):
            with self.subTest(name=name):
                raw = raw_roof(16 if integrated else 48)
                if integrated:
                    raw["vram_peak_bytes"] = 5 * raw["size_bytes"]
                arch = f"sm_{major}{minor}"
                raw["device"].update(name=name, major=major, minor=minor, arch=arch, integrated=integrated)
                roof = make_receipt(raw)
                profile, _, _, _ = verify_sealed_profile(seal_runtime_profile(load_probe_json(roof)))
                self.assertEqual((profile.device_name, profile.driver_backend, profile.arch), (name, "cuda", arch))
                self.assertTrue(matches_roof_device(profile, roof["device"]))
                self.assertFalse(matches_roof_device(profile, dict(roof["device"], device_uuid="f" * 32)))
                self.assertFalse(matches_roof_device(profile, dict(roof["device"], driver_name="nvidia")))

    def test_unseen_cpu_bootstrap_and_isa(self):
        for name, arch, features, isa in (
            ("ARM Neoverse-V3", "aarch64", "asimd", "neon"),
            ("AMD Zen 6", "x86_64", "avx2 fma", "avx2"),
        ):
            with self.subTest(name=name), patch(
                "tools.sandrune.evolve.bootstrap.platform.machine", return_value=arch
            ), patch("tools.sandrune.evolve.bootstrap.platform.system", return_value="Linux"), patch(
                "tools.sandrune.evolve.bootstrap.Path.is_file", return_value=True
            ), patch("tools.sandrune.evolve.bootstrap.Path.read_text", return_value=f"model name: {name}\nflags: {features}"):
                profile, fallback, _, _ = verify_sealed_profile(
                    seal_runtime_profile(probe_host_device(enable_vulkaninfo=False))
                )
                self.assertEqual(profile.device_name, name)
                self.assertTrue(profile.is_cpu)
                self.assertEqual(fallback.name, f"cpu_{isa}")
                self.assertEqual(cpu.detect_host_isa(), isa)

    def test_cpu_ceiling_requires_verified_cold_roof_and_samples(self):
        stamp = cpu.generated_at()
        aa = dict(
            noise_floor_pct=0., baseline_gbps=20., effective_working_set_bytes=128 << 20,
            effective_working_set_mib=128., cold_pool_visited_slots=32, cache_assisted=False,
            generated_at=stamp, candidate_weight_bytes=128 << 20, samples_us=(cpu.compute_cpu_matvec_traffic_bytes("q4_0", 512, 1024)["total_bytes"] / 20000,) * 7,
        )
        roof = dict(stream_read_gbps=20., empirical_dram_roof_gbps=20., generated_at=stamp,
                    validation_ok=True, cache_assisted=False, rounds=7)
        for change, expected in (({}, True), ({"validation_ok": False}, False), ({"cache_assisted": True}, False), ({"rounds": 6}, False), ({"generated_at": "2001-01-01T00:00:00Z"}, False)):
            with self.subTest(change=change), patch.object(cpu, "measure_aa_noise_floor", return_value=aa), patch.object(
                cpu, "measure_cpu_stream_roof", return_value=dict(roof, **change)
            ), patch.object(cpu, "generate_candidate_pool", return_value=[]), patch.object(cpu, "host_cache_bytes", return_value=8 << 20), patch.object(
                cpu.BaremetalCpuGenome, "mutate_axis", autospec=True, side_effect=lambda self, rng, axis: (self, axis)
            ):
                result = cpu.search_baremetal_cpu_kernels("q4_0", isa="scalar", budget=1)
                self.assertIs(result["ceiling_proven"], expected)
