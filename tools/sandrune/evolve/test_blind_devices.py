"""Runtime discovery and ceiling regressions for devices absent from the tables."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from tools.sandrune.evolve import baremetal_cpu_eval as cpu, bootstrap as bs, cli as ev_cli
from tools.sandrune.evolve import device_profiles as dp, flywheel as fw, hardware_eval as he, kernel_space as ks
from tools.sandrune.test_bench_cuda_roof import make_receipt, raw_roof
from tools.sandrune.test_bench_metal_roof import fixture


class TestBlindDevices(unittest.TestCase):
    def test_vulkan_zero_uuid_is_absent(self):
        out = "GPU0:\n deviceName = Test GPU\n vendorID = 0x1002\n deviceUUID = " + "0" * 32
        self.assertEqual(bs._parse_vulkaninfo_summary(out)["device_uuid"], "")

    def test_unseen_occupancy_models_match_vendor(self):
        for name in ("intel_uhd_gen9", "apple_agx_m1"):
            prof = dp.get_device_profile(name)
            for regs in (64, 96, 128, 192):
                with self.subTest(name=name, regs=regs):
                    self.assertEqual(dp.compute_occupancy(replace(prof, name="unseen_model"), 128, regs, 4096),
                                     dp.compute_occupancy(prof, 128, regs, 4096))

    def test_unseen_vulkan_probe_and_ceiling(self):
        uuid, us = "12345678-9abc-def0-1234-56789abcdef0", (4096 ** 2 * 4 + 4096 * 8) / 32000
        for model, vendor in (("NVIDIA GeForce RTX 5090", 0x10DE), ("Qualcomm Adreno 840", 0x5143), ("AMD Radeon RX 9070 XT", 0x1002)):
            with self.subTest(model=model):
                out = f"GPU0:\n deviceName = {model}\n vendorID = {vendor:#x}\n deviceUUID = {uuid}"
                with patch("tools.sandrune.evolve.bootstrap.shutil.which", return_value="vulkaninfo"), \
                        patch("tools.sandrune.evolve.bootstrap.subprocess.run") as run:
                    run.return_value.returncode, run.return_value.stdout = 0, out
                    probe = bs.probe_host_device()
                self.assertEqual(bs._parse_vulkaninfo_summary(out)["device_name"], model)
                prof = bs.verify_sealed_profile(bs.seal_runtime_profile(probe))[0]
                self.assertEqual(he._vk_env_and_device_args(0, prof)[1], ["--device-index", "0", "--device-uuid", prof.device_uuid])
                self.assertEqual(he._vk_env_and_device_args(1, replace(prof, device_uuid=""))[1], ["--device-index", "1"])
                data = fixture("vulkan")
                data["device"].update(name=model, vendor_id=vendor, device_uuid=prof.device_uuid)
                self.assertTrue(dp.matches_roof_device(prof, dict(data["device"], name=model.upper())))
                self.assertFalse(dp.matches_roof_device(prof, dict(data["device"], device_uuid="f" * 32)))
                self.assertFalse(dp.matches_roof_device(prof, dict(data["device"], vendor_id=0x106B)))
                args = (prof, "mul_mat_vec_fp", "f32", 4096, 1, 4096, 1000.)
                opts = dict(roof_receipt=data, bytes_moved=32e6, flops=1e6, samples_us=[1000.] * 11)
                self.assertTrue(fw.diagnose_ceiling_gap(*args, **opts, cold_pool_bytes=256 << 20).ceiling_proven)
                self.assertFalse(fw.diagnose_ceiling_gap(*args, **opts, cold_pool_bytes=16 << 20).ceiling_proven)
                self.assertFalse(fw.diagnose_ceiling_gap(replace(prof, slc_bytes_override=256 << 20), *args[1:], **opts, cold_pool_bytes=128 << 20).ceiling_proven)
                genome = ks.KernelGenome("mul_mat_vec_fp", "f32", prof.name)
                pair = dict(ok=True, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True, timing_source="gpu_timestamp",
                            generated_at=data["generated_at"], device_name=model, device_uuid=prof.device_uuid,
                            b_median_us=us, cold_pool_bytes=256 << 20, cache_assisted=False, samples_b_us=[us] * 11)
                camp = dict(device=prof.name, backend="vulkan", eval_kind="hardware", op=genome.op, quant=genome.quant_type,
                            regime="4096x1x4096", map_elites_best=dict(feasible=True, eval_kind="hardware", genome=genome.to_dict()),
                            map_elites_abba=pair)
                self.assertFalse(ev_cli._ceiling_report(camp, data, "vulkan")["ceiling_proven"])
                pair["candidate_cold_pool_bytes"] = 256 << 20
                self.assertTrue(ev_cli._ceiling_report(camp, data, "vulkan")["ceiling_proven"])

    def test_unseen_cuda_identity_and_sealed_bootstrap(self):
        for name, maj, mn, integ in (("NVIDIA GeForce RTX 5090", 12, 0, False), ("NVIDIA Jetson Thor", 11, 0, True)):
            with self.subTest(name=name):
                raw = raw_roof(16 if integ else 48)
                if integ:
                    raw["vram_peak_bytes"] = 5 * raw["size_bytes"]
                arch = f"sm_{maj}{mn}"
                raw["device"].update(name=name, major=maj, minor=mn, arch=arch, integrated=integ)
                roof = make_receipt(raw)
                prof = bs.verify_sealed_profile(bs.seal_runtime_profile(bs.load_probe_json(roof)))[0]
                self.assertEqual((prof.device_name, prof.driver_backend, prof.arch), (name, "cuda", arch))
                self.assertTrue(dp.matches_roof_device(prof, roof["device"]))
                self.assertFalse(dp.matches_roof_device(prof, dict(roof["device"], device_uuid="f" * 32)))
                self.assertFalse(dp.matches_roof_device(prof, dict(roof["device"], driver_name="nvidia")))

    def test_unseen_cpu_bootstrap_and_isa(self):
        for name, arch, feats, isa in (("ARM Neoverse-V3", "aarch64", "asimd", "neon"), ("AMD Zen 6", "x86_64", "avx2 fma", "avx2")):
            with self.subTest(name=name), patch("tools.sandrune.evolve.bootstrap.platform.machine", return_value=arch), \
                    patch("tools.sandrune.evolve.bootstrap.platform.system", return_value="Linux"), \
                    patch("tools.sandrune.evolve.bootstrap.Path.is_file", return_value=True), \
                    patch("tools.sandrune.evolve.bootstrap.Path.read_text", return_value=f"model name: {name}\nflags: {feats}"):
                prof, fb, _, _ = bs.verify_sealed_profile(bs.seal_runtime_profile(bs.probe_host_device(enable_vulkaninfo=False)))
                self.assertEqual((prof.device_name, prof.is_cpu, fb.name, cpu.detect_host_isa()), (name, True, f"cpu_{isa}", isa))

    def test_cpu_ceiling_requires_verified_cold_roof_and_samples(self):
        stamp = cpu.generated_at()
        aa = dict(noise_floor_pct=0., baseline_gbps=20., effective_working_set_bytes=128 << 20, effective_working_set_mib=128.,
                  cold_pool_visited_slots=32, cache_assisted=False, generated_at=stamp, candidate_weight_bytes=128 << 20,
                  samples_us=(cpu.compute_cpu_matvec_traffic_bytes("q4_0", 512, 1024)["total_bytes"] / 20000,) * 7)
        roof = dict(stream_read_gbps=20., empirical_dram_roof_gbps=20., generated_at=stamp, validation_ok=True, cache_assisted=False, rounds=7)
        for ch, exp in (({}, True), ({"validation_ok": False}, False), ({"cache_assisted": True}, False),
                        ({"rounds": 6}, False), ({"generated_at": "2001-01-01T00:00:00Z"}, False)):
            with self.subTest(change=ch), patch.object(cpu, "measure_aa_noise_floor", return_value=aa), \
                    patch.object(cpu, "measure_cpu_stream_roof", return_value=dict(roof, **ch)), \
                    patch.object(cpu, "generate_candidate_pool", return_value=[]), \
                    patch.object(cpu, "host_cache_bytes", return_value=8 << 20), \
                    patch.object(cpu.BaremetalCpuGenome, "mutate_axis", autospec=True, side_effect=lambda s, r, axis: (s, axis)):
                self.assertIs(cpu.search_baremetal_cpu_kernels("q4_0", isa="scalar", budget=1)["ceiling_proven"], exp)
