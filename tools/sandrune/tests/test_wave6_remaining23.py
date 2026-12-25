#!/usr/bin/env python3
"""Comprehensive unit and execution test suite for Wave 6 remaining 23 multipliers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import asahi_udmabuf_probe as udm_probe  # noqa: E402
import engram_quant_bench as eq_bench  # noqa: E402
import multipliers_wave6 as mw6  # noqa: E402

ALL_23_IDS = frozenset(
    {
        "TP-07",
        "TP-09",
        "MO-07",
        "SP-06",
        "SP-10",
        "SP-11",
        "SP-12",
        "KV-06",
        "KV-09",
        "KV-10",
        "KV-12",
        "MO-06",
        "MO-09",
        "MO-10",
        "QT-08",
        "QT-09",
        "KE-04",
        "KE-07",
        "KE-08",
        "KE-09",
        "KE-10",
        "KE-12",
        "TP-11",
    }
)


class TestWave6RegistryMECE(unittest.TestCase):
    def test_all_23_ids_registered_mece(self) -> None:
        check = mw6.verify_registry_mece()
        self.assertTrue(check["mece_ok"], f"MECE check failed: {check}")
        self.assertEqual(check["total_registered"], 23)
        self.assertEqual(set(mw6.MULTIPLIER_REGISTRY.keys()), ALL_23_IDS)
        for eid, entry in mw6.MULTIPLIER_REGISTRY.items():
            self.assertIn(entry.classification, mw6.VALID_CLASSIFICATIONS, eid)
            self.assertTrue(entry.evidence_basis, eid)


class TestTP07TP09AsahiUdmabufProbe(unittest.TestCase):
    def test_live_host_probe_honest(self) -> None:
        report = udm_probe.probe_host()
        self.assertEqual(report["source_mode"], "live")
        self.assertGreater(report["page_size"]["bytes"], 0)
        self.assertIn(report["TP-07"]["classification"], mw6.VALID_CLASSIFICATIONS)
        self.assertIn(report["TP-09"]["classification"], mw6.VALID_CLASSIFICATIONS)
        # Never claim TP-07 enabled unless /dev/udmabuf actually opened.
        if not report["udmabuf"]["openable"]:
            self.assertFalse(report["TP-07"]["enabled"])
            self.assertEqual(report["TP-07"]["classification"], "HW_KERNEL_GATED")

    def test_linux_16k_fixture_gated_when_udmabuf_absent(self) -> None:
        fixture = {
            "os_name": "Linux",
            "arch": "aarch64",
            "kernel_release": "6.17.1-asahi",
            "page_size_bytes": 16384,
            "thp_enabled": "always [madvise] never",
            "kernel_config_text": (
                "# CONFIG_UDMABUF is not set\n"
                "CONFIG_DMA_SHARED_BUFFER=y\n"
                "CONFIG_TRANSPARENT_HUGEPAGE=y\n"
                "CONFIG_ARM64_16K_PAGES=y\n"
            ),
            "vulkaninfo_text": (
                "VK_KHR_external_memory_fd\n"
                "VK_EXT_memory_priority\n"
            ),
            "udmabuf": {
                "path": "/dev/udmabuf",
                "exists": False,
                "is_char_device": False,
                "openable": False,
                "status": "absent",
                "errno_name": "ENOENT",
            },
        }
        report = udm_probe.probe_host(fixture=fixture)
        self.assertTrue(report["page_size"]["is_16k_asahi_style"])
        self.assertEqual(report["thp"]["mode"], "madvise")
        self.assertEqual(report["kernel_config"]["flags"]["CONFIG_UDMABUF"], "n")
        self.assertFalse(report["TP-07"]["enabled"])
        self.assertEqual(report["TP-07"]["classification"], "HW_KERNEL_GATED")
        self.assertIn("VK_EXT_external_memory_dma_buf", report["TP-07"]["missing_prerequisites"])
        self.assertEqual(report["TP-09"]["classification"], "EXECUTABLE_TOOL")
        self.assertTrue(report["TP-09"]["is_16k_asahi_pages"])
        self.assertTrue(report["TP-09"]["vk_memory_priority"])
        self.assertFalse(report["TP-09"]["dma_buf_eligible"])

    def test_linux_16k_fixture_open_ready_when_all_present(self) -> None:
        fixture = {
            "os_name": "Linux",
            "arch": "aarch64",
            "kernel_release": "6.18.0-asahi",
            "page_size_bytes": 16384,
            "thp_enabled": "[always] madvise never",
            "kernel_config_text": "CONFIG_UDMABUF=m\nCONFIG_DMA_SHARED_BUFFER=y\n",
            "vulkaninfo_text": (
                "VK_EXT_external_memory_dma_buf\n"
                "VK_KHR_external_memory_fd\n"
                "VK_EXT_memory_priority\n"
            ),
            "udmabuf": {
                "path": "/dev/udmabuf",
                "exists": True,
                "is_char_device": True,
                "openable": True,
                "status": "openable",
            },
        }
        report = udm_probe.probe_host(fixture=fixture)
        self.assertTrue(report["TP-07"]["enabled"])
        self.assertEqual(report["TP-07"]["classification"], "EXECUTABLE_TOOL")
        self.assertTrue(report["TP-09"]["dma_buf_eligible"])
        recs = {r["knob"]: r["recommendation"] for r in report["TP-09"]["recommendations"]}
        self.assertEqual(recs["transparent_hugepage"], "switch_to_madvise")
        self.assertEqual(recs["page_alignment"], "align_16k")

    def test_fixture_openable_inconsistency_fails_closed(self) -> None:
        bad_fixture = {
            "os_name": "Linux",
            "page_size_bytes": 16384,
            "udmabuf": {"exists": False, "is_char_device": False, "openable": True, "status": "openable"},
        }
        with self.assertRaises(ValueError):
            udm_probe.probe_host(fixture=bad_fixture)

    def test_vulkan_dmabuf_runtime_wiring_contract(self) -> None:
        header = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-dmabuf-import.h").read_text(encoding="utf-8")
        buffers = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp").read_text(encoding="utf-8")
        vk_cpp = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
        self.assertIn('getenv("GGML_VK_DISABLE_DMABUF_IMPORT")', header)
        self.assertIn("UDMABUF_CREATE", header)
        self.assertIn("F_SEAL_SHRINK", header)
        self.assertIn("ggml_vk_create_buffer_dmabuf", buffers)
        self.assertIn("ImportMemoryFdInfoKHR", buffers)
        self.assertIn("eDmaBufEXT", buffers)
        self.assertIn("mmap_backed", buffers)
        self.assertIn("VK_EXT_external_memory_dma_buf", vk_cpp)
        self.assertIn("VK_KHR_external_memory_fd", vk_cpp)
        self.assertIn("external_memory_dma_buf", vk_cpp)

    def test_vulkan_dmabuf_fd_ownership_transfers_on_success(self) -> None:
        buffers = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp").read_text(encoding="utf-8")
        import_fn = buffers.split("static vk_buffer ggml_vk_create_buffer_dmabuf(", 1)[1].split("\n#endif", 1)[0]
        after_alloc = import_fn.split("buf->device_memory = device->device.allocateMemory(alloc_info);", 1)[1]
        success, failure = after_alloc.split("} catch (const vk::SystemError & e)", 1)
        # Successful VkImportMemoryFdInfoKHR import consumes the descriptor.
        self.assertIn("exp.dmabuf_fd = -1;", success)
        self.assertNotIn("close_fd(exp.dmabuf_fd)", after_alloc)
        # On failed import, ownership remains with the exporter.
        self.assertIn("ggml_vk_dmabuf::close_export(exp);", failure)
        self.assertIn("ggml_vk_dmabuf::close_fd(exp.memfd);", failure)


class TestMO07EngramQuantBench(unittest.TestCase):
    def test_keng_preamble_parser_valid_and_bad_magic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.keng"
            header = eq_bench.KENG_PREAMBLE_STRUCT.pack(
                b"KENG", 1, 1, 64, 64, 16, 80, 32, b"\xab" * 16
            )
            p.write_bytes(header + b"{}" * 8 + b"\x00" * 32)
            parsed = eq_bench.parse_keng_preamble(p)
            self.assertEqual(parsed.magic, "KENG")
            self.assertEqual(parsed.version, 1)
            self.assertEqual(parsed.payload_len, 32)

            bad = Path(td) / "bad.keng"
            bad.write_bytes(b"NOPE" + b"\x00" * 60)
            with self.assertRaises(eq_bench.EngramQuantError):
                eq_bench.parse_keng_preamble(bad)

    def test_q8_and_q4_roundtrip_and_bench(self) -> None:
        table = eq_bench.build_synthetic_engram_table(64, 128, seed=123, std=0.05)
        report = eq_bench.quantize_and_measure_table(
            table,
            formats=("fp32", "fp16", "q8_0", "q4_sym"),
            batch_size=16,
            num_batches=8,
            seed=7,
        )
        by_fmt = {r["fmt"]: r for r in report["results"]}
        self.assertGreater(by_fmt["q8_0"]["mean_cosine"], 0.999)
        self.assertGreater(by_fmt["q8_0"]["min_cosine"], 0.999)
        self.assertAlmostEqual(by_fmt["q8_0"]["compression_vs_fp32"], 128.0 / 34.0, places=3)

        self.assertGreater(by_fmt["q4_sym"]["mean_cosine"], 0.97)
        self.assertAlmostEqual(by_fmt["q4_sym"]["compression_vs_fp32"], 128.0 / 18.0, places=3)

        for r in report["results"]:
            self.assertGreater(r["us_per_batch"], 0.0)
            self.assertGreater(r["rows_per_sec"], 0.0)

    def test_non_finite_and_bad_dim_fail_closed(self) -> None:
        with self.assertRaises(eq_bench.EngramQuantError):
            eq_bench.quantize_row_q8_0([0.1] * 30)
        with self.assertRaises(eq_bench.EngramQuantError):
            eq_bench.quantize_row_q4_sym([float("nan")] * 32)


class TestWave6Speculative(unittest.TestCase):
    def test_sp06_batched_verify_buckets(self) -> None:
        reqs = [
            {"request_id": "a", "draft_len": 3},
            {"request_id": "b", "draft_len": 4},
            {"request_id": "c", "draft_len": 11},
            {"request_id": "d", "draft_len": 12},
        ]
        res = mw6.plan_batched_verify_buckets(reqs, max_batch_tokens=64, pad_multiple=4, max_len_delta=2)
        self.assertEqual(res["bucket_count"], 2)
        self.assertEqual(res["total_requests"], 4)
        self.assertGreater(res["padding_efficiency"], 0.7)
        with self.assertRaises(mw6.MultiplierError):
            mw6.plan_batched_verify_buckets([{"request_id": "x", "draft_len": -1}])

    def test_sp10_cow_kv_rollback(self) -> None:
        res = mw6.verify_cow_kv_rollback(
            committed_len=20,
            draft_tokens=16,
            accepted_count=6,
            block_size=16,
            policy_fingerprint="skvp-sha256-deadbeef",
        )
        self.assertTrue(res["verified"])
        self.assertEqual(res["leaked_blocks"], 0)
        self.assertTrue(res["prefix_intact"])
        self.assertTrue(res["fingerprint_preserved"])
        self.assertEqual(res["final_len"], 26)
        self.assertGreaterEqual(res["cow_copies"], 1)
        with self.assertRaises(mw6.MultiplierError):
            mw6.verify_cow_kv_rollback(10, 4, 5)

    def test_sp11_autotune_draft_ubatch_dry_and_mock(self) -> None:
        dry = mw6.autotune_draft_ubatch()
        self.assertEqual(dry["status"], "dry_plan")
        self.assertFalse(dry["measured"])

        def fake_runner(cmd, **kwargs):
            ub = int(cmd[cmd.index("-ub") + 1])
            tps = {1: 40.0, 4: 62.5, 8: 58.0}[ub]
            return subprocess.CompletedProcess(cmd, 0, stdout=f"eval: {tps} t/s\n", stderr="")

        measured = mw6.autotune_draft_ubatch(
            llama_bench_bin="llama-bench",
            model_path="model.gguf",
            candidate_ubatches=(1, 4, 8),
            runner=fake_runner,
        )
        self.assertEqual(measured["status"], "measured")
        self.assertEqual(measured["best_ubatch"], 4)
        self.assertAlmostEqual(measured["best_tps"], 62.5)

    def test_sp12_gpu_verify_sampling_audit(self) -> None:
        ok = mw6.check_gpu_verify_sampling_eligibility(repo_root=_REPO_ROOT, backend="vulkan")
        self.assertTrue(ok["flags"]["spec_draft_backend_sampling"])
        self.assertTrue(ok["eligible"])

        blocked = mw6.check_gpu_verify_sampling_eligibility(
            repo_root=_REPO_ROOT,
            backend="vulkan",
            sampling_params={"grammar": "root ::= 'ok'"},
        )
        self.assertFalse(blocked["eligible"])
        self.assertTrue(any("grammar" in b for b in blocked["blockers"]))


class TestWave6KVAndAllocator(unittest.TestCase):
    def test_kv06_paged_kv_swap_lru(self) -> None:
        seq = [0, 1, 2, 3, 0, 1, 4, 5, 2, 0]
        res = mw6.simulate_paged_kv_swap(
            seq,
            capacity_gpu_blocks=2,
            capacity_host_blocks=2,
            block_bytes=65536,
        )
        self.assertTrue(res["invariants_ok"])
        self.assertEqual(res["peak_gpu_blocks"], 2)
        self.assertEqual(res["total_accesses"], len(seq))
        self.assertGreater(res["evictions_to_host"], 0)
        self.assertGreater(res["evictions_to_nvme"], 0)

    def test_kv09_flash_attn_audit_and_mock_runner(self) -> None:
        def fake_runner(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

        res = mw6.audit_flash_attn_coverage(
            repo_root=_REPO_ROOT,
            test_backend_ops_bin="test-backend-ops",
            runner=fake_runner,
        )
        self.assertGreaterEqual(res["variants_covered"], 8)
        self.assertTrue(res["backend_ops_results"][0]["passed"])

    def test_kv10_dequant_transpose_audit(self) -> None:
        res = mw6.audit_dequant_transpose_coverage(repo_root=_REPO_ROOT)
        for kv_t in ("q8_0", "q4_0", "iq4_nl", "sph3_kv", "sph2_kv"):
            self.assertIn(kv_t, res["covered_types"])
        self.assertGreater(res["coverage_ratio"], 0.4)

    def test_kv12_shared_buffer_reuse(self) -> None:
        res = mw6.estimate_shared_buffer_reuse(
            10_000_000,
            2_500_000,
            rms_norm_in_place_bytes=512_000,
            scratch_arena_shapes=(1_000_000, 2_000_000),
            alignment=256,
        )
        self.assertGreater(res["saved_bytes"], 0)
        self.assertLess(res["shared_peak_bytes"], res["separate_peak_bytes"])
        with self.assertRaises(mw6.MultiplierError):
            mw6.estimate_shared_buffer_reuse(1024, 512, alignment=300)


class TestWave6MoEAndHybrid(unittest.TestCase):
    def test_mo06_capacity_flow_solver(self) -> None:
        histograms = [
            [100, 2, 1, 1, 1, 1, 1, 1],  # heavily skewed
            [12, 12, 13, 12, 13, 12, 13, 13],  # balanced
        ]
        res = mw6.tune_moe_load_balance(
            histograms,
            base_k=2,
            min_k=1,
            max_k=4,
            capacity_factor=1.5,
            num_tokens_per_step=8,
        )
        self.assertTrue(res["layers"][0]["flow_certified"])
        self.assertTrue(res["layers"][1]["flow_certified"])
        self.assertGreater(res["MINICPM5_LOOP_REPULSION_BETA"], 0.0)
        sched = [int(x) for x in res["MINICPM5_LAYER_K_SCHEDULE"].split(",")]
        self.assertEqual(len(sched), 2)
        self.assertEqual(sched[0], 1)  # skewed layer lowered from 2 -> 1
        self.assertEqual(sched[1], 3)  # balanced layer raised from 2 -> 3

    def test_mo09_gdn_chunk_size_tuner(self) -> None:
        res = mw6.tune_gdn_chunk_size(seq_len=512, state_dim=64, state_dtype_bytes=2, sram_budget_bytes=32768)
        self.assertIsNotNone(res["recommended_chunk_size"])
        self.assertEqual(res["state_compression_vs_f32"], 2.0)
        self.assertTrue(any(c["chunk_size"] == 16 and c["agx_8x8_aligned"] for c in res["candidates"]))

    def test_mo10_ssm_kernel_coverage_audit(self) -> None:
        res = mw6.audit_ssm_kernel_coverage(repo_root=_REPO_ROOT)
        self.assertTrue(res["features"]["ssm_conv_f32"])
        self.assertTrue(res["features"]["ssm_scan_f32"])
        self.assertTrue(res["features"]["gated_delta_net_f32"])
        self.assertGreaterEqual(res["features_present"], 9)


class TestWave6QuantAndVocab(unittest.TestCase):
    def test_qt08_quant_aux_ops_audit(self) -> None:
        res = mw6.audit_quant_aux_ops(repo_root=_REPO_ROOT)
        self.assertTrue(res["aux_shaders"]["get_rows_quant_comp"])
        self.assertTrue(res["aux_shaders"]["argsort_comp"])
        self.assertTrue(res["aux_shaders"]["topk_argsort_comp"])
        self.assertGreater(res["explicit_get_rows_count"], 5)

    def test_qt09_d2t_lossless_roundtrip(self) -> None:
        counts = {0: 5, 1: 0, 2: 100, 3: 0, 4: 42, 5: 0, 6: 9}
        mapping = mw6.build_lossless_d2t_vocab_map(
            counts,
            vocab_size=8,
            active_ids=(0, 7),
            min_count=2,
            hidden_dim=1024,
            dtype_bytes=2,
        )
        self.assertEqual(mapping["compact_vocab_size"], 5)  # 2, 4, 6, 0, 7
        self.assertGreater(mapping["saved_head_bytes"], 0)
        rt = mw6.verify_d2t_roundtrip(mapping, [2, 4, 0, 6, 7, 2])
        self.assertTrue(rt["verified"])
        with self.assertRaises(mw6.MultiplierError):
            mw6.verify_d2t_roundtrip(mapping, [1])  # pruned token fails closed


class TestWave6KernelBareMetalAndTP11(unittest.TestCase):
    def test_ke04_graph_concurrency_and_cycle_reject(self) -> None:
        dag = [
            {"id": "x", "deps": [], "cost_us": 2.0},
            {"id": "q", "deps": ["x"], "cost_us": 10.0},
            {"id": "k", "deps": ["x"], "cost_us": 10.0},
            {"id": "v", "deps": ["x"], "cost_us": 10.0},
            {"id": "attn", "deps": ["q", "k", "v"], "cost_us": 5.0},
        ]
        res = mw6.analyze_graph_concurrency(dag)
        self.assertAlmostEqual(res["serial_cost_us"], 37.0)
        self.assertAlmostEqual(res["critical_path_us"], 17.0)
        self.assertGreater(res["theoretical_overlap_ratio"], 2.0)
        self.assertTrue(res["independent_pairs"])

        cyclic = [
            {"id": "a", "deps": ["b"], "cost_us": 1.0},
            {"id": "b", "deps": ["a"], "cost_us": 1.0},
        ]
        with self.assertRaises(mw6.MultiplierError):
            mw6.analyze_graph_concurrency(cyclic)

    def test_ke07_shader_spec_audit(self) -> None:
        res = mw6.audit_shader_spec_and_flags(repo_root=_REPO_ROOT)
        self.assertTrue(res["vk_cpp_present"])
        self.assertGreater(res["pipeline_creation_callsites"], 10)
        self.assertGreater(res["push_descriptor_refs"], 0)

    def test_ke08_redundant_graph_ops(self) -> None:
        nodes = [
            {"id": "src", "op": "INPUT", "inputs": []},
            {"id": "dq1", "op": "DEQUANT", "inputs": ["src"], "dst_dtype": "f16"},
            {"id": "dq2", "op": "DEQUANT", "inputs": ["src"], "dst_dtype": "f16"},
            {"id": "cp1", "op": "CPY", "inputs": ["dq1"]},
            {"id": "cp2", "op": "CONT", "inputs": ["cp1"]},
            {"id": "out", "op": "ADD", "inputs": ["cp2", "dq2"]},
            {"id": "dead", "op": "MUL", "inputs": ["src"]},
        ]
        res = mw6.analyze_redundant_graph_ops(nodes, outputs=["out"])
        self.assertEqual(res["dead_nodes"], ["dead"])
        self.assertEqual(len(res["duplicate_dequants"]), 1)
        self.assertEqual(res["redundant_copies"], ["cp2"])
        self.assertIn("out", res["inplace_candidates"])

    def test_ke09_scratch_arena_aliasing_proof(self) -> None:
        allocs = [
            {"name": "a", "start_step": 0, "end_step": 2, "size_bytes": 1000},
            {"name": "b", "start_step": 1, "end_step": 3, "size_bytes": 1500},
            {"name": "c", "start_step": 3, "end_step": 5, "size_bytes": 900},
            {"name": "d", "start_step": 4, "end_step": 6, "size_bytes": 1200},
        ]
        res = mw6.check_scratch_arena_aliasing(allocs, alignment=256)
        self.assertTrue(res["alias_safe"])
        self.assertEqual(res["overlap_proof_checked_pairs"], 6)
        self.assertGreater(res["saved_bytes"], 0)
        self.assertLess(res["arena_peak_bytes"], res["naive_sum_bytes"])

    def test_ke10_host_per_token_profiler(self) -> None:
        res = mw6.profile_host_per_token_overhead(iters=40, vocab_size=128, top_k=8)
        self.assertGreater(res["total_p50_us"], 0.0)
        self.assertGreaterEqual(res["total_p99_us"], res["total_p50_us"])
        self.assertGreater(res["sampling_p50_us"], 0.0)
        self.assertGreater(res["detok_p50_us"], 0.0)

    def test_ke12_baremetal_targets_audit(self) -> None:
        res = mw6.audit_baremetal_targets(repo_root=_REPO_ROOT)
        self.assertTrue(res["baremetal_present"])
        self.assertIn("q4_0", res["covered_quants"])
        self.assertIn("q8_0", res["covered_quants"])
        self.assertIn("q4_K", res["covered_quants"])
        self.assertIn("q6_K", res["covered_quants"])
        self.assertTrue(any("avx2.c" in f for f in res["simd_files"]))
        self.assertTrue(any("simd_neon.c" in f for f in res["simd_files"]))
        self.assertTrue(any("amd_rdna2_pm4.c" in f for f in res["gpu_driver_files"]))

    def test_tp11_prewarm_pipeline_cache_mock_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "vk_cache.bin"
            captured: dict[str, object] = {}

            def ok_runner(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["env"] = kwargs["env"]
                Path(kwargs["env"]["SANDRUNE_PIPELINE_CACHE"]).write_bytes(b"CACHE" * 20)
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            res = mw6.prewarm_pipeline_cache(
                "/bin/llama-bench",
                "/models/demo.gguf",
                cache_path=cache_file,
                runner=ok_runner,
            )
            self.assertEqual(res["cmd"], ["/bin/llama-bench", "-m", "/models/demo.gguf", "-p", "1", "-n", "1", "-r", "1"])
            self.assertEqual(captured["env"]["SANDRUNE_PIPELINE_CACHE"], str(cache_file))
            self.assertTrue(res["cache_exists"])
            self.assertEqual(res["cache_bytes"], 100)

            def fail_runner(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom")

            with self.assertRaises(mw6.MultiplierError):
                mw6.prewarm_pipeline_cache(
                    "/bin/llama-bench",
                    "/models/demo.gguf",
                    cache_path=cache_file,
                    runner=fail_runner,
                )

            sym = Path(td) / "sym_cache.bin"
            os.symlink(cache_file, sym)
            with self.assertRaises(mw6.MultiplierError):
                mw6.prewarm_pipeline_cache(
                    "/bin/llama-bench",
                    "/models/demo.gguf",
                    cache_path=sym,
                    runner=ok_runner,
                )


class TestWave6CLISmoke(unittest.TestCase):
    def test_cli_entrypoints_emit_valid_json(self) -> None:
        cmds = [
            [sys.executable, str(_THIS_DIR / "asahi_udmabuf_probe.py"), "--json"],
            [sys.executable, str(_THIS_DIR / "engram_quant_bench.py"), "--rows", "32", "--dim", "64", "--batches", "4", "--json"],
            [sys.executable, str(_THIS_DIR / "multipliers_wave6.py"), "list", "--json"],
        ]
        for cmd in cmds:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(proc.returncode, 0, f"{cmd} failed: {proc.stderr}")
            parsed = json.loads(proc.stdout)
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
