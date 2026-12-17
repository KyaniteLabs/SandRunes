"""CUDA emission, resource parsing and campaign gate regression checks."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.sandrune import bench_cuda_roof as cuda
from tools.sandrune.evolve import bootstrap, cuda_campaign
from tools.sandrune.evolve.map_elites import ConstrainedMapElitesArchive

from tools.sandrune.test_bench_cuda_roof import make_receipt, raw_roof
from tools.sandrune.evolve.bootstrap import bootstrap_cuda_device, discover_evolve_target
from tools.sandrune.evolve.cli import build_parser
from tools.sandrune.evolve.cuda_campaign import ResourceRejection, _ceiling, _evaluate_in, baseline, parse_ptxas
from tools.sandrune.evolve.cuda_emitter import BLOCK_FORMATS, emit_cuda, geometry
from tools.sandrune.evolve.gf2_layout import CuTeSwizzle


PTXAS = """ptxas info    : Compiling entry function 'candidate_b' for 'sm_120'
ptxas info    : Function properties for candidate_b
    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 56 registers, 16 bytes lmem, 2048 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'candidate_a' for 'sm_120'
ptxas info    : Function properties for candidate_a
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 28 registers, 392 bytes cmem[0], 64 bytes cmem[2]
"""


class CudaEvolveTests(unittest.TestCase):
    def setUp(self):
        self.roof = make_receipt()
        self.device = self.roof["device"]
        self.profile = bootstrap_cuda_device(self.device, self.roof, 128)

    def test_selected_runtime_profile_and_unknown_arch(self):
        self.assertEqual(self.profile.arch, "sm_120")
        self.assertEqual(self.profile.sm_count, self.device["multi_processor_count"])
        self.assertEqual(self.profile.peak_bw_gbs, self.roof["empirical_dram_roof_gbps"])
        device = raw_roof()["device"]
        device["device_uuid"] = "2" * 32
        with self.assertRaisesRegex(ValueError, "different devices"):
            bootstrap_cuda_device(device, self.roof, 128)

    def test_ptxas_resources_bind_to_entry(self):
        a = parse_ptxas(PTXAS, "candidate_a", "sm_120")
        with self.assertRaisesRegex(RuntimeError, "architecture mismatch"):
            parse_ptxas(PTXAS, "candidate_a", "sm_75")
        self.assertEqual(a["reg_count"], 28)
        self.assertEqual(a["cmem_bytes"], {"0": 392, "2": 64})
        self.assertEqual(a["spill_count"], 0)
        with self.assertRaises(ResourceRejection):
            parse_ptxas(PTXAS, "candidate_b", "sm_120")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            parse_ptxas(PTXAS.replace("0 bytes stack frame", "unknown frame"), "candidate_a", "sm_120")
        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
            parse_ptxas(PTXAS + PTXAS, "candidate_b", "sm_120")

    def test_ptxas_rejects_mismatched_properties_and_duplicate_bank(self):
        for old, new in (
            ("properties for candidate_a", "properties for candidate_b"),
            ("64 bytes cmem[2]", "64 bytes cmem[0]"),
        ):
            with self.subTest(new=new), self.assertRaisesRegex(RuntimeError, "ambiguous ptxas"):
                parse_ptxas(PTXAS.replace(old, new), "candidate_a", "sm_120")

    def test_swizzle_and_f16acc_reject_bool(self):
        with self.assertRaisesRegex(ValueError, "integers"):
            CuTeSwizzle(1, True, 0, 4, 4)
        genome = baseline(self.profile, "mul_mat_vec_fp", "f16")
        with self.assertRaisesRegex(ValueError, "f16acc"):
            geometry(replace(genome, f16acc=False))

    def test_high_context_budget_exhaustion_through_campaign_and_bootstrap(self):
        args = build_parser().parse_args([
            "evolve", "--backend", "cuda", "--op", "mul_mm_scalar",
            "--quant", "f16", "--m", "3072", "--n", "32", "--k", "4096",
        ])
        for l2 in (48, 50, 96):
            for context in (111, 126):
                device = {**self.device, "l2_cache_size": l2 << 20, "context_bytes": context << 20}
                raw = raw_roof(4)
                raw.update(device=device, vram_peak_bytes=(context + 8) << 20)
                with self.subTest(l2=l2, context=context), patch.object(
                    cuda, "discover_device", return_value=device
                ), patch.object(cuda, "compiler_version", return_value="test"), patch.object(
                    cuda, "compile_cuda", side_effect=lambda source, binary, **kw: binary.write_bytes(b"test binary")
                ) as compile_cuda, patch.object(
                    cuda, "invoke", side_effect=lambda binary, index, size, cap, reps, iters, invocation:
                    dict(raw, invocation_id=invocation)
                ):
                    result = cuda_campaign.run_cuda_campaign(ConstrainedMapElitesArchive(), device, args)
                    self.assertEqual(result["status"], "insufficient_budget")
                    self.assertIn("one slot", result["reason"])
                    self.assertFalse(result["admitted"])
                    self.assertFalse(result["ceiling_proven"])
                    result = bootstrap.run_bootstrap(backend="cuda")
                    self.assertEqual(result["gpu_profile"]["driver_backend"], "cuda")
                    self.assertEqual(result["calibration_status"], "insufficient_budget")
                    self.assertTrue(result["cache_assisted"])
                    self.assertFalse(result["ceiling_proven"])
                    self.assertEqual(compile_cuda.call_count, 2 if context == 111 else 0)

    def test_default_shapes_fit_live_budget(self):
        for quant in BLOCK_FORMATS:
            for integrated in (True, False):
                args = build_parser().parse_args(["evolve", "--op", "mul_mm_scalar", "--quant", quant])
                device = {**self.device, "integrated": integrated, "context_bytes": 126 << 20}
                shape = cuda_campaign._campaign_shape(device, args)
                a, slots, working, staged = cuda_campaign._allocation(device, quant, *shape, 128)
                self.assertGreaterEqual(a, 1)
                self.assertEqual(slots, 1)
                self.assertLessEqual(working + staged, 2 << 20)

    def test_rejected_candidate_clears_attainment(self):
        args = build_parser().parse_args([
            "evolve", "--op", "mul_mat_vecq", "--quant", "q8_0", "--budget", "1", "--no-random",
        ])
        pair = dict(b_gflops=1.0, b_median_us=2.0, a_median_us=1.0, b_reg_count=1,
                    b_shmem_bytes=0, b_stack_bytes=0, b_nmse=0.0, source_b_sha256="0" * 64,
                    invocation_id="test", shape=[64, 1, 64], rounds=7)
        with patch.object(cuda_campaign, "_evaluate_in", return_value=pair), patch.object(
            cuda_campaign, "_ceiling", return_value=dict(
                ceiling_proven=False, floor_met=True, goal_met=False, roof_verdict="floor_met",
            ),
        ), patch.object(cuda, "compiler_version", return_value="test"):
            receipt = cuda_campaign.run_cuda_campaign(ConstrainedMapElitesArchive(), self.device, args, roof=self.roof)
        for key in ("admitted", "ceiling_proven", "floor_met", "goal_met"):
            self.assertIs(receipt[key], False)
        self.assertEqual(receipt["roof_verdict"], "not_admitted")

    def test_bootstrap_auto_falls_back_from_broken_darwin_toolchains(self):
        with patch.object(bootstrap.sys, "platform", "darwin"), patch.object(
            cuda, "discover_device", side_effect=OSError("broken nvcc")
        ), patch("tools.sandrune.bench_metal_roof.run_probe", side_effect=FileNotFoundError("xcrun")), patch.object(
            bootstrap, "_probe_vulkan_device", return_value=None
        ):
            self.assertEqual(bootstrap.run_bootstrap(backend="auto")["gpu_profile"]["vendor"], "cpu")

    def test_vector_and_tiled_codegen_covers_three_quant_types(self):
        for quant in BLOCK_FORMATS:
            with self.subTest(quant=quant):
                vec = baseline(self.profile, "mul_mat_vecq", quant)
                source = emit_cuda(vec, "candidate_a")
                self.assertIn("__shfl_down_sync(warp_mask", source)
                self.assertNotIn("__activemask", source)
                with self.assertRaisesRegex(ValueError, "num_rows"):
                    emit_cuda(replace(vec, num_rows="1;"), "candidate_a")
                gemm = baseline(self.profile, "mul_mm_scalar", quant)
                swizzle = CuTeSwizzle(2, 0, 0, 4, 4)
                candidate = replace(gemm, swizzle_a=swizzle)
                code = emit_cuda(candidate, "candidate_b")
                self.assertIn("(col ^ (row & 3u))", code)
                self.assertIn("__syncthreads()", code)
                self.assertTrue(code.isascii())
                with self.assertRaises(ValueError):
                    geometry(replace(candidate, bk=8))

    def test_auto_is_default_and_cuda_selects_by_index(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["evolve"]).backend, "auto")
        cli = parser.parse_args(["evolve", "--backend", "cuda", "--gpu-index", "2"])
        self.assertEqual(cli.gpu_index, 2)
        self.assertIsNone(cli.device)

    def test_auto_falls_through_unavailable_native_toolchains(self):
        from tools.sandrune.bench_memory_roof import BackendUnavailable
        from tools.sandrune.evolve import bootstrap

        for platform, cuda_error, vk, expected in (
            ("linux", OSError("broken nvcc"), None, "cpu"),
            ("darwin", BackendUnavailable("broken nvcc"), None, "cpu"),
            ("linux", BackendUnavailable("missing nvcc"),
             {"device_type": "discrete_gpu", "device_index": 3}, "vulkan"),
        ):
            with self.subTest(platform=platform, backend=expected), patch.object(
                bootstrap.sys, "platform", platform
            ), patch("tools.sandrune.bench_cuda_roof.discover_device", side_effect=cuda_error), patch(
                "tools.sandrune.bench_metal_roof.run_probe", side_effect=FileNotFoundError("xcrun")
            ), patch.object(bootstrap, "_probe_vulkan_device", return_value=vk), patch.object(
                bootstrap, "_host_probe_data"
            ), patch.object(bootstrap, "synthesize_device_profile"), patch.object(
                bootstrap, "probe_host_device"
            ), patch.object(bootstrap, "synthesize_cpu_fallback_profile"):
                self.assertEqual(discover_evolve_target()[0], expected)

    def test_named_vulkan_preserves_legacy_remote_ordinal(self):
        backend, index, profile = discover_evolve_target("auto", device_name="nvidia_turing")
        self.assertEqual((backend, index, profile.name), ("vulkan", 1, "nvidia_turing"))

    def test_ridge_and_residency_gate(self):
        pair = dict(shape=[4096, 1024, 4096], a_weight_bytes=8 << 20, rounds=7,
                    cache_assisted=False, cold_pool_visited_bytes=32 << 20,
                    samples_b_us=[120.0, 125.0, 123.0, 120.0, 124.0, 122.0, 123.0])
        receipt = _ceiling(pair, self.roof)
        self.assertEqual(receipt["limiting_roof"], "compute")
        self.assertNotEqual(receipt["calibration_status"], "valid_dram_bound")
        pair["cold_pool_visited_bytes"] = 0
        self.assertEqual(_ceiling(pair, self.roof)["calibration_status"], "uncalibrated_cold_residency")
        pair["samples_b_us"] = [123.] * 7
        self.assertEqual(_ceiling(pair, self.roof)["calibration_status"], "uncalibrated_insufficient_samples")

    def test_tiny_shape_excess_launches_rejected_before_nvcc(self):
        baseline_genome = baseline(self.profile, "mul_mat_vec_fp", "f16")
        with patch("tools.sandrune.bench_cuda_roof.compile_cuda") as compile_cuda:
            with self.assertRaisesRegex(RuntimeError, "slot or launch limit"):
                _evaluate_in(Path("."), self.device, baseline_genome, baseline_genome,
                             m=1, n=1, k=1, rounds=7, iters=2, seed=0,
                             cold_pool_mib=12, max_vram_mib=128)
        compile_cuda.assert_not_called()

    def test_cache_assistance_and_sample_count_fail_closed(self):
        pair = dict(shape=[256, 17, 1024], a_weight_bytes=147456, rounds=3, cache_assisted=True,
                    samples_b_us=[120.0, 125.0, 123.0])
        receipt = _ceiling(pair, self.roof)
        self.assertEqual(receipt["calibration_status"], "cache_assisted")
        self.assertFalse(receipt["ceiling_proven"])
        pair["cache_assisted"] = False
        receipt = _ceiling(pair, self.roof)
        self.assertEqual(receipt["calibration_status"], "uncalibrated_insufficient_samples")
        self.assertFalse(receipt["floor_met"])

    def test_swizzle_from_dict_rejects_booleans(self):
        bad = {"kind": "cute_swizzle", "b_bits": 1, "m_base": True, "s_shift": 0, "row_bits": 4, "col_bits": 4}
        with self.assertRaisesRegex(ValueError, "strict int"):
            CuTeSwizzle.from_dict(bad)

    def test_native_cuda_budget_exceeded_propagates_structured_campaign(self):
        args = build_parser().parse_args([
            "evolve", "--backend", "cuda", "--op", "mul_mat_vec_fp", "--quant", "f16",
            "--m", "256", "--n", "1", "--k", "256", "--budget", "1", "--no-random",
        ])
        archive = ConstrainedMapElitesArchive()
        with patch.object(cuda_campaign, "_evaluate_in", side_effect=cuda.CudaBudgetExceeded("CUDA live memory delta exceeds cap")):
            res = cuda_campaign.run_cuda_campaign(archive, self.device, args, roof=self.roof)
        self.assertEqual(res["status"], "insufficient_budget")
        self.assertFalse(res["admitted"])
        self.assertFalse(res["ceiling_proven"])
        self.assertFalse(res["floor_met"])
        self.assertFalse(res["goal_met"])
        self.assertEqual(res["calibration_status"], "insufficient_budget")

    def test_bootstrap_handles_native_cuda_budget_exceeded(self):
        dev = dict(self.device, context_bytes=126 << 20)
        with patch.object(cuda, "discover_device", return_value=dev), \
             patch.object(cuda, "compile_cuda", return_value=""), \
             patch.object(cuda, "compiler_version", return_value="nvcc-test"), \
             patch.object(cuda, "invoke", side_effect=cuda.CudaBudgetExceeded("CUDA context and buffers exceed live memory budget")):
            res = bootstrap.run_bootstrap(backend="cuda")
        self.assertTrue(res["verified"])
        self.assertEqual(res["gpu_profile"]["driver_backend"], "cuda")


if __name__ == "__main__":
    unittest.main()
