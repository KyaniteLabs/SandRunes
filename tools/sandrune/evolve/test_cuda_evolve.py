"""CUDA emission, resource parsing and campaign gate regression checks."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tools.sandrune import bench_cuda_roof as cuda
from tools.sandrune.bench_memory_roof import BackendUnavailable
from tools.sandrune.evolve import bootstrap as bs, cli as ev_cli, cuda_campaign as cc, cuda_emitter as ce, gf2_layout as gf2, map_elites as me
from tools.sandrune.test_bench_cuda_roof import make_receipt, raw_roof

PTXAS = (
    "ptxas info    : Compiling entry function 'candidate_b' for 'sm_120'\n"
    "ptxas info    : Function properties for candidate_b\n"
    "    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n"
    "ptxas info    : Used 56 registers, 16 bytes lmem, 2048 bytes smem, 392 bytes cmem[0]\n"
    "ptxas info    : Compiling entry function 'candidate_a' for 'sm_120'\n"
    "ptxas info    : Function properties for candidate_a\n"
    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    "ptxas info    : Used 28 registers, 392 bytes cmem[0], 64 bytes cmem[2]\n"
)


class CudaEvolveTests(unittest.TestCase):
    def setUp(self):
        self.roof = make_receipt()
        self.device = self.roof["device"]
        self.profile = bs.bootstrap_cuda_device(self.device, self.roof, 128)

    def test_selected_runtime_profile_and_unknown_arch(self):
        self.assertEqual((self.profile.arch, self.profile.sm_count, self.profile.peak_bw_gbs),
                         ("sm_120", self.device["multi_processor_count"], self.roof["empirical_dram_roof_gbps"]))
        with self.assertRaisesRegex(ValueError, "different devices"):
            bs.bootstrap_cuda_device(dict(raw_roof()["device"], device_uuid="2" * 32), self.roof, 128)

    def test_ptxas_resources_bind_to_entry(self):
        a = cc.parse_ptxas(PTXAS, "candidate_a", "sm_120")
        self.assertEqual((a["reg_count"], a["cmem_bytes"], a["spill_count"]), (28, {"0": 392, "2": 64}, 0))
        with self.assertRaises(cc.ResourceRejection):
            cc.parse_ptxas(PTXAS, "candidate_b", "sm_120")
        for text, fn, arch, regex in (
            (PTXAS, "candidate_a", "sm_75", "architecture mismatch"),
            (PTXAS.replace("0 bytes stack frame", "unknown frame"), "candidate_a", "sm_120", "incomplete"),
            (PTXAS + PTXAS, "candidate_b", "sm_120", "ambiguous"),
        ):
            with self.subTest(regex=regex), self.assertRaisesRegex(RuntimeError, regex):
                cc.parse_ptxas(text, fn, arch)

    def test_ptxas_rejects_mismatched_properties_and_duplicate_bank(self):
        for old, new in (("properties for candidate_a", "properties for candidate_b"), ("64 bytes cmem[2]", "64 bytes cmem[0]")):
            with self.subTest(new=new), self.assertRaisesRegex(RuntimeError, "ambiguous ptxas"):
                cc.parse_ptxas(PTXAS.replace(old, new), "candidate_a", "sm_120")

    def test_swizzle_and_f16acc_reject_bool(self):
        with self.assertRaisesRegex(ValueError, "integers"):
            gf2.CuTeSwizzle(1, True, 0, 4, 4)
        with self.assertRaisesRegex(ValueError, "f16acc"):
            ce.geometry(replace(cc.baseline(self.profile, "mul_mat_vec_fp", "f16"), f16acc=False))

    def test_high_context_budget_exhaustion_through_campaign_and_bootstrap(self):
        args = ev_cli.build_parser().parse_args(["evolve", "--backend", "cuda", "--op", "mul_mm_scalar", "--quant", "f16", "--m", "3072", "--n", "32", "--k", "4096"])
        for l2 in (48, 50, 96):
            for ctx in (111, 126):
                dev = {**self.device, "l2_cache_size": l2 << 20, "context_bytes": ctx << 20}
                raw = dict(raw_roof(4), device=dev, vram_peak_bytes=(ctx + 8) << 20)
                with self.subTest(l2=l2, context=ctx), patch.object(cuda, "discover_device", return_value=dev), \
                        patch.object(cuda, "compiler_version", return_value="test"), \
                        patch.object(cuda, "compile_cuda", side_effect=lambda s, b, **kw: b.write_bytes(b"test binary")) as comp, \
                        patch.object(cuda, "invoke", side_effect=lambda b, i, sz, cap, reps, iters, inv: dict(raw, invocation_id=inv)):
                    res = cc.run_cuda_campaign(me.ConstrainedMapElitesArchive(), dev, args)
                    self.assertTrue(res["status"] == "insufficient_budget" and "one slot" in res["reason"]
                                    and not res["admitted"] and not res["ceiling_proven"])
                    bres = bs.run_bootstrap(backend="cuda")
                    self.assertEqual((bres["gpu_profile"]["driver_backend"], bres["calibration_status"],
                                      bres["cache_assisted"], bres["ceiling_proven"], comp.call_count),
                                     ("cuda", "insufficient_budget", True, False, 2 if ctx == 111 else 0))

    def test_default_shapes_fit_live_budget(self):
        for quant in ce.BLOCK_FORMATS:
            for integ in (True, False):
                args = ev_cli.build_parser().parse_args(["evolve", "--op", "mul_mm_scalar", "--quant", quant])
                dev = {**self.device, "integrated": integ, "context_bytes": 126 << 20}
                a, slots, working, staged = cc._allocation(dev, quant, *cc._campaign_shape(dev, args), 128)
                self.assertTrue(a >= 1 and slots == 1 and working + staged <= (2 << 20))

    def test_rejected_candidate_clears_attainment(self):
        args = ev_cli.build_parser().parse_args(["evolve", "--op", "mul_mat_vecq", "--quant", "q8_0", "--budget", "1", "--no-random"])
        pair = dict(b_gflops=1.0, b_median_us=2.0, a_median_us=1.0, b_reg_count=1, b_shmem_bytes=0, b_stack_bytes=0,
                    b_nmse=0.0, source_b_sha256="0" * 64, invocation_id="test", shape=[64, 1, 64], rounds=7)
        with patch.object(cc, "_evaluate_in", return_value=pair), \
                patch.object(cc, "_ceiling", return_value=dict(ceiling_proven=False, floor_met=True, goal_met=False, roof_verdict="floor_met")), \
                patch.object(cuda, "compiler_version", return_value="test"):
            r = cc.run_cuda_campaign(me.ConstrainedMapElitesArchive(), self.device, args, roof=self.roof)
        self.assertEqual((r["admitted"], r["ceiling_proven"], r["floor_met"], r["goal_met"], r["roof_verdict"]),
                         (False, False, False, False, "not_admitted"))

    def test_bootstrap_auto_falls_back_from_broken_darwin_toolchains(self):
        with patch.object(bs.sys, "platform", "darwin"), patch.object(cuda, "discover_device", side_effect=OSError("broken nvcc")), \
                patch("tools.sandrune.bench_metal_roof.run_probe", side_effect=FileNotFoundError("xcrun")), \
                patch.object(bs, "_probe_vulkan_device", return_value=None):
            self.assertEqual(bs.run_bootstrap(backend="auto")["gpu_profile"]["vendor"], "cpu")

    def test_vector_and_tiled_codegen_covers_three_quant_types(self):
        for quant in ce.BLOCK_FORMATS:
            with self.subTest(quant=quant):
                vec = cc.baseline(self.profile, "mul_mat_vecq", quant)
                src = ce.emit_cuda(vec, "candidate_a")
                self.assertTrue("__shfl_down_sync(warp_mask" in src and "__activemask" not in src)
                with self.assertRaisesRegex(ValueError, "num_rows"):
                    ce.emit_cuda(replace(vec, num_rows="1;"), "candidate_a")
                cand = replace(cc.baseline(self.profile, "mul_mm_scalar", quant), swizzle_a=gf2.CuTeSwizzle(2, 0, 0, 4, 4))
                code = ce.emit_cuda(cand, "candidate_b")
                self.assertTrue("(col ^ (row & 3u))" in code and "__syncthreads()" in code and code.isascii())
                with self.assertRaises(ValueError):
                    ce.geometry(replace(cand, bk=8))

    def test_auto_is_default_and_cuda_selects_by_index(self):
        p = ev_cli.build_parser()
        cli = p.parse_args(["evolve", "--backend", "cuda", "--gpu-index", "2"])
        self.assertEqual((p.parse_args(["evolve"]).backend, cli.gpu_index, cli.device), ("auto", 2, None))

    def test_auto_falls_through_unavailable_native_toolchains(self):
        for plat, cerr, vk, exp in (("linux", OSError("broken nvcc"), None, "cpu"),
                                    ("darwin", BackendUnavailable("broken nvcc"), None, "cpu"),
                                    ("linux", BackendUnavailable("missing nvcc"), {"device_type": "discrete_gpu", "device_index": 3}, "vulkan")):
            with self.subTest(platform=plat, backend=exp), patch.object(bs.sys, "platform", plat), \
                    patch("tools.sandrune.bench_cuda_roof.discover_device", side_effect=cerr), \
                    patch("tools.sandrune.bench_metal_roof.run_probe", side_effect=FileNotFoundError("xcrun")), \
                    patch.object(bs, "_probe_vulkan_device", return_value=vk), patch.object(bs, "_host_probe_data"), \
                    patch.object(bs, "synthesize_device_profile"), patch.object(bs, "probe_host_device"), \
                    patch.object(bs, "synthesize_cpu_fallback_profile"):
                self.assertEqual(bs.discover_evolve_target()[0], exp)

    def test_named_vulkan_preserves_legacy_remote_ordinal(self):
        b, idx, prof = bs.discover_evolve_target("auto", device_name="nvidia_turing")
        self.assertEqual((b, idx, prof.name), ("vulkan", 1, "nvidia_turing"))

    def test_ridge_and_residency_gate(self):
        pair = dict(shape=[4096, 1024, 4096], a_weight_bytes=8 << 20, rounds=7, cache_assisted=False,
                    cold_pool_visited_bytes=32 << 20, samples_b_us=[120.0, 125.0, 123.0, 120.0, 124.0, 122.0, 123.0])
        r = cc._ceiling(pair, self.roof)
        self.assertTrue(r["limiting_roof"] == "compute" and r["calibration_status"] != "valid_dram_bound")
        pair["cold_pool_visited_bytes"] = 0
        self.assertEqual(cc._ceiling(pair, self.roof)["calibration_status"], "uncalibrated_cold_residency")
        pair["samples_b_us"] = [123.] * 7
        self.assertEqual(cc._ceiling(pair, self.roof)["calibration_status"], "uncalibrated_insufficient_samples")

    def test_tiny_shape_excess_launches_rejected_before_nvcc(self):
        bg = cc.baseline(self.profile, "mul_mat_vec_fp", "f16")
        with patch("tools.sandrune.bench_cuda_roof.compile_cuda") as comp, self.assertRaisesRegex(RuntimeError, "slot or launch limit"):
            cc._evaluate_in(Path("."), self.device, bg, bg, m=1, n=1, k=1, rounds=7, iters=2, seed=0, cold_pool_mib=12, max_vram_mib=128)
        comp.assert_not_called()

    def test_cache_assistance_and_sample_count_fail_closed(self):
        pair = dict(shape=[256, 17, 1024], a_weight_bytes=147456, rounds=3, cache_assisted=True, samples_b_us=[120.0, 125.0, 123.0])
        r1 = cc._ceiling(pair, self.roof)
        pair["cache_assisted"] = False
        r2 = cc._ceiling(pair, self.roof)
        self.assertEqual((r1["calibration_status"], r1["ceiling_proven"], r2["calibration_status"], r2["floor_met"]),
                         ("cache_assisted", False, "uncalibrated_insufficient_samples", False))

    def test_swizzle_from_dict_rejects_booleans(self):
        with self.assertRaisesRegex(ValueError, "strict int"):
            gf2.CuTeSwizzle.from_dict({"kind": "cute_swizzle", "b_bits": 1, "m_base": True, "s_shift": 0, "row_bits": 4, "col_bits": 4})

    def test_native_cuda_budget_exceeded_propagates_structured_campaign(self):
        args = ev_cli.build_parser().parse_args(["evolve", "--backend", "cuda", "--op", "mul_mat_vec_fp", "--quant", "f16", "--m", "256", "--n", "1", "--k", "256", "--budget", "1", "--no-random"])
        with patch.object(cc, "_evaluate_in", side_effect=cuda.CudaBudgetExceeded("CUDA live memory delta exceeds cap")):
            res = cc.run_cuda_campaign(me.ConstrainedMapElitesArchive(), self.device, args, roof=self.roof)
        self.assertEqual((res["status"], res["calibration_status"], res["admitted"], res["ceiling_proven"], res["floor_met"], res["goal_met"]),
                         ("insufficient_budget", "insufficient_budget", False, False, False, False))

    def test_bootstrap_handles_native_cuda_budget_exceeded(self):
        dev = dict(self.device, context_bytes=126 << 20)
        with patch.object(cuda, "discover_device", return_value=dev), patch.object(cuda, "compile_cuda", return_value=""), \
                patch.object(cuda, "compiler_version", return_value="nvcc-test"), \
                patch.object(cuda, "invoke", side_effect=cuda.CudaBudgetExceeded("CUDA context and buffers exceed live memory budget")):
            res = bs.run_bootstrap(backend="cuda")
        self.assertEqual((res["verified"], res["gpu_profile"]["driver_backend"]), (True, "cuda"))


if __name__ == "__main__":
    unittest.main()
