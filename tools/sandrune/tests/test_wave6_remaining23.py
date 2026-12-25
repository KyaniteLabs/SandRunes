#!/usr/bin/env python3
"""Unit and execution tests for Wave 6 remaining 23 multipliers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import asahi_udmabuf_probe as udm_probe  # noqa: E402
import engram_quant_bench as eq_bench  # noqa: E402
import multipliers_wave6 as mw6  # noqa: E402

_THIS_DIR, _REPO_ROOT = _ts.SANDRUNE_DIR, _ts.REPO_ROOT
ALL_23_IDS = frozenset({"TP-07", "TP-09", "MO-07", "SP-06", "SP-10", "SP-11", "SP-12", "KV-06", "KV-09", "KV-10", "KV-12", "MO-06", "MO-09", "MO-10", "QT-08", "QT-09", "KE-04", "KE-07", "KE-08", "KE-09", "KE-10", "KE-12", "TP-11"})


class TestWave6RegistryAndProbes(unittest.TestCase):
    def test_all_23_ids_registered_mece(self) -> None:
        check = mw6.verify_registry_mece()
        self.assertTrue(check["mece_ok"] and check["total_registered"] == 23 and set(mw6.MULTIPLIER_REGISTRY) == ALL_23_IDS, check)
        for eid, entry in mw6.MULTIPLIER_REGISTRY.items():
            self.assertTrue(entry.classification in mw6.VALID_CLASSIFICATIONS and entry.evidence_basis, eid)

    def test_asahi_udmabuf_probe_and_dmabuf_contract(self) -> None:
        live = udm_probe.probe_host()
        self.assertTrue(live["source_mode"] == "live" and live["page_size"]["bytes"] > 0 and live["TP-07"]["classification"] in mw6.VALID_CLASSIFICATIONS and live["TP-09"]["classification"] in mw6.VALID_CLASSIFICATIONS)
        if not live["udmabuf"]["openable"]:
            self.assertEqual((live["TP-07"]["enabled"], live["TP-07"]["classification"]), (False, "HW_KERNEL_GATED"))
        gated = udm_probe.probe_host(fixture={
            "os_name": "Linux", "arch": "aarch64", "kernel_release": "6.17.1-asahi", "page_size_bytes": 16384,
            "thp_enabled": "always [madvise] never",
            "kernel_config_text": "# CONFIG_UDMABUF is not set\nCONFIG_DMA_SHARED_BUFFER=y\nCONFIG_TRANSPARENT_HUGEPAGE=y\nCONFIG_ARM64_16K_PAGES=y\n",
            "vulkaninfo_text": "VK_KHR_external_memory_fd\nVK_EXT_memory_priority\n",
            "udmabuf": {"path": "/dev/udmabuf", "exists": False, "is_char_device": False, "openable": False, "status": "absent", "errno_name": "ENOENT"},
        })
        self.assertTrue(gated["page_size"]["is_16k_asahi_style"] and gated["thp"]["mode"] == "madvise" and gated["kernel_config"]["flags"]["CONFIG_UDMABUF"] == "n" and not gated["TP-07"]["enabled"] and gated["TP-07"]["classification"] == "HW_KERNEL_GATED" and "VK_EXT_external_memory_dma_buf" in gated["TP-07"]["missing_prerequisites"] and gated["TP-09"]["classification"] == "EXECUTABLE_TOOL" and gated["TP-09"]["is_16k_asahi_pages"] and gated["TP-09"]["vk_memory_priority"] and not gated["TP-09"]["dma_buf_eligible"])
        ready = udm_probe.probe_host(fixture={
            "os_name": "Linux", "arch": "aarch64", "kernel_release": "6.18.0-asahi", "page_size_bytes": 16384,
            "thp_enabled": "[always] madvise never", "kernel_config_text": "CONFIG_UDMABUF=m\nCONFIG_DMA_SHARED_BUFFER=y\n",
            "vulkaninfo_text": "VK_EXT_external_memory_dma_buf\nVK_KHR_external_memory_fd\nVK_EXT_memory_priority\n",
            "udmabuf": {"path": "/dev/udmabuf", "exists": True, "is_char_device": True, "openable": True, "status": "openable"},
        })
        recs = {r["knob"]: r["recommendation"] for r in ready["TP-09"]["recommendations"]}
        self.assertTrue(ready["TP-07"]["enabled"] and ready["TP-07"]["classification"] == "EXECUTABLE_TOOL" and ready["TP-09"]["dma_buf_eligible"] and recs["transparent_hugepage"] == "switch_to_madvise" and recs["page_alignment"] == "align_16k")
        with self.assertRaises(ValueError):
            udm_probe.probe_host(fixture={"os_name": "Linux", "page_size_bytes": 16384, "udmabuf": {"exists": False, "is_char_device": False, "openable": True, "status": "openable"}})
        header = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-dmabuf-import.h").read_text(encoding="utf-8")
        buffers = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp").read_text(encoding="utf-8")
        vk_cpp = (_REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
        for s in ('getenv("GGML_VK_DISABLE_DMABUF_IMPORT")', "UDMABUF_CREATE", "F_SEAL_SHRINK"):
            self.assertIn(s, header)
        for s in ("ggml_vk_create_buffer_dmabuf", "ImportMemoryFdInfoKHR", "eDmaBufEXT", "mmap_backed"):
            self.assertIn(s, buffers)
        for s in ("VK_EXT_external_memory_dma_buf", "VK_KHR_external_memory_fd", "external_memory_dma_buf"):
            self.assertIn(s, vk_cpp)
        after = buffers.split("static vk_buffer ggml_vk_create_buffer_dmabuf(", 1)[1].split("\n#endif", 1)[0].split("buf->device_memory = device->device.allocateMemory(alloc_info);", 1)[1]
        ok_b, fail_b = after.split("} catch (const vk::SystemError & e)", 1)
        self.assertTrue("exp.dmabuf_fd = -1;" in ok_b and "close_fd(exp.dmabuf_fd)" not in after and "ggml_vk_dmabuf::close_export(exp);" in fail_b and "ggml_vk_dmabuf::close_fd(exp.memfd);" in fail_b)

    def test_engram_quant_bench(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, bad = Path(td) / "sample.keng", Path(td) / "bad.keng"
            p.write_bytes(eq_bench.KENG_PREAMBLE_STRUCT.pack(b"KENG", 1, 1, 64, 64, 16, 80, 32, b"\xab" * 16) + b"{}" * 8 + b"\x00" * 32)
            bad.write_bytes(b"NOPE" + b"\x00" * 60)
            parsed = eq_bench.parse_keng_preamble(p)
            self.assertEqual((parsed.magic, parsed.version, parsed.payload_len), ("KENG", 1, 32))
            with self.assertRaises(eq_bench.EngramQuantError):
                eq_bench.parse_keng_preamble(bad)
        rep = eq_bench.quantize_and_measure_table(eq_bench.build_synthetic_engram_table(64, 128, seed=123, std=0.05), formats=("fp32", "fp16", "q8_0", "q4_sym"), batch_size=16, num_batches=8, seed=7)
        by_f = {r["fmt"]: r for r in rep["results"]}
        self.assertTrue(by_f["q8_0"]["mean_cosine"] > 0.999 and by_f["q8_0"]["min_cosine"] > 0.999 and by_f["q4_sym"]["mean_cosine"] > 0.97 and all(r["us_per_batch"] > 0 and r["rows_per_sec"] > 0 for r in rep["results"]))
        self.assertAlmostEqual(by_f["q8_0"]["compression_vs_fp32"], 128.0 / 34.0, places=3)
        self.assertAlmostEqual(by_f["q4_sym"]["compression_vs_fp32"], 128.0 / 18.0, places=3)
        for fn in (lambda: eq_bench.quantize_row_q8_0([0.1] * 30), lambda: eq_bench.quantize_row_q4_sym([float("nan")] * 32)):
            with self.assertRaises(eq_bench.EngramQuantError):
                fn()


class TestWave6RemainingMultipliers(unittest.TestCase):
    def test_speculative_kv_moe_quant_and_kernel_multipliers(self) -> None:
        rb = mw6.plan_batched_verify_buckets([{"request_id": "a", "draft_len": 3}, {"request_id": "b", "draft_len": 4}, {"request_id": "c", "draft_len": 11}, {"request_id": "d", "draft_len": 12}], max_batch_tokens=64, pad_multiple=4, max_len_delta=2)
        self.assertTrue(rb["bucket_count"] == 2 and rb["total_requests"] == 4 and rb["padding_efficiency"] > 0.7)
        with self.assertRaises(mw6.MultiplierError):
            mw6.plan_batched_verify_buckets([{"request_id": "x", "draft_len": -1}])
        rc = mw6.verify_cow_kv_rollback(committed_len=20, draft_tokens=16, accepted_count=6, block_size=16, policy_fingerprint="skvp-sha256-deadbeef")
        self.assertTrue(rc["verified"] and rc["leaked_blocks"] == 0 and rc["prefix_intact"] and rc["fingerprint_preserved"] and rc["final_len"] == 26 and rc["cow_copies"] >= 1)
        with self.assertRaises(mw6.MultiplierError):
            mw6.verify_cow_kv_rollback(10, 4, 5)
        self.assertEqual((mw6.autotune_draft_ubatch()["status"], mw6.autotune_draft_ubatch()["measured"]), ("dry_plan", False))
        tps_map = {1: 40.0, 4: 62.5, 8: 58.0}

        def fake_ub_runner(cmd, **k):
            ub = int(cmd[cmd.index("-ub") + 1])
            return subprocess.CompletedProcess(cmd, 0, stdout=f"eval: {tps_map[ub]} t/s\n", stderr="")

        ms = mw6.autotune_draft_ubatch(llama_bench_bin="llama-bench", model_path="model.gguf", candidate_ubatches=(1, 4, 8), runner=fake_ub_runner)
        self.assertEqual((ms["status"], ms["best_ubatch"], ms["best_tps"]), ("measured", 4, 62.5))
        sp_ok = mw6.check_gpu_verify_sampling_eligibility(repo_root=_REPO_ROOT, backend="vulkan")
        sp_bl = mw6.check_gpu_verify_sampling_eligibility(repo_root=_REPO_ROOT, backend="vulkan", sampling_params={"grammar": "root ::= 'ok'"})
        self.assertTrue(sp_ok["flags"]["spec_draft_backend_sampling"] and sp_ok["eligible"] and not sp_bl["eligible"] and any("grammar" in b for b in sp_bl["blockers"]))

        seq = [0, 1, 2, 3, 0, 1, 4, 5, 2, 0]
        rk = mw6.simulate_paged_kv_swap(seq, capacity_gpu_blocks=2, capacity_host_blocks=2, block_bytes=65536)
        self.assertTrue(rk["invariants_ok"] and rk["peak_gpu_blocks"] == 2 and rk["total_accesses"] == len(seq) and rk["evictions_to_host"] > 0 and rk["evictions_to_nvme"] > 0)
        fa = mw6.audit_flash_attn_coverage(repo_root=_REPO_ROOT, test_backend_ops_bin="test-backend-ops", runner=lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr=""))
        self.assertTrue(fa["variants_covered"] >= 8 and fa["backend_ops_results"][0]["passed"])
        dt = mw6.audit_dequant_transpose_coverage(repo_root=_REPO_ROOT)
        self.assertTrue(all(t in dt["covered_types"] for t in ("q8_0", "q4_0", "iq4_nl", "sph3_kv", "sph2_kv")) and dt["coverage_ratio"] > 0.4)
        sb = mw6.estimate_shared_buffer_reuse(10_000_000, 2_500_000, rms_norm_in_place_bytes=512_000, scratch_arena_shapes=(1_000_000, 2_000_000), alignment=256)
        self.assertTrue(sb["saved_bytes"] > 0 and sb["shared_peak_bytes"] < sb["separate_peak_bytes"])
        with self.assertRaises(mw6.MultiplierError):
            mw6.estimate_shared_buffer_reuse(1024, 512, alignment=300)

        rm = mw6.tune_moe_load_balance([[100, 2, 1, 1, 1, 1, 1, 1], [12, 12, 13, 12, 13, 12, 13, 13]], base_k=2, min_k=1, max_k=4, capacity_factor=1.5, num_tokens_per_step=8)
        self.assertTrue(all(ly["flow_certified"] for ly in rm["layers"]) and rm["MINICPM5_LOOP_REPULSION_BETA"] > 0.0 and [int(x) for x in rm["MINICPM5_LAYER_K_SCHEDULE"].split(",")] == [1, 3])
        rg = mw6.tune_gdn_chunk_size(seq_len=512, state_dim=64, state_dtype_bytes=2, sram_budget_bytes=32768)
        self.assertTrue(rg["recommended_chunk_size"] is not None and rg["state_compression_vs_f32"] == 2.0 and any(c["chunk_size"] == 16 and c["agx_8x8_aligned"] for c in rg["candidates"]))
        rs = mw6.audit_ssm_kernel_coverage(repo_root=_REPO_ROOT)
        self.assertTrue(rs["features"]["ssm_conv_f32"] and rs["features"]["ssm_scan_f32"] and rs["features"]["gated_delta_net_f32"] and rs["features_present"] >= 9)
        rq = mw6.audit_quant_aux_ops(repo_root=_REPO_ROOT)
        self.assertTrue(all(rq["aux_shaders"][k] for k in ("get_rows_quant_comp", "argsort_comp", "topk_argsort_comp")) and rq["explicit_get_rows_count"] > 5)
        dm = mw6.build_lossless_d2t_vocab_map({0: 5, 1: 0, 2: 100, 3: 0, 4: 42, 5: 0, 6: 9}, vocab_size=8, active_ids=(0, 7), min_count=2, hidden_dim=1024, dtype_bytes=2)
        self.assertTrue(dm["compact_vocab_size"] == 5 and dm["saved_head_bytes"] > 0 and mw6.verify_d2t_roundtrip(dm, [2, 4, 0, 6, 7, 2])["verified"])
        with self.assertRaises(mw6.MultiplierError):
            mw6.verify_d2t_roundtrip(dm, [1])

    def test_ke04_to_ke12_tp11_and_cli_smoke(self) -> None:
        cg = mw6.analyze_graph_concurrency([{"id": "x", "deps": [], "cost_us": 2.0}, {"id": "q", "deps": ["x"], "cost_us": 10.0}, {"id": "k", "deps": ["x"], "cost_us": 10.0}, {"id": "v", "deps": ["x"], "cost_us": 10.0}, {"id": "attn", "deps": ["q", "k", "v"], "cost_us": 5.0}])
        self.assertTrue(cg["serial_cost_us"] == 37.0 and cg["critical_path_us"] == 17.0 and cg["theoretical_overlap_ratio"] > 2.0 and cg["independent_pairs"])
        with self.assertRaises(mw6.MultiplierError):
            mw6.analyze_graph_concurrency([{"id": "a", "deps": ["b"], "cost_us": 1.0}, {"id": "b", "deps": ["a"], "cost_us": 1.0}])
        ke7 = mw6.audit_shader_spec_and_flags(repo_root=_REPO_ROOT)
        self.assertTrue(ke7["vk_cpp_present"] and ke7["pipeline_creation_callsites"] > 10 and ke7["push_descriptor_refs"] > 0)
        ke8 = mw6.analyze_redundant_graph_ops([{"id": "src", "op": "INPUT", "inputs": []}, {"id": "dq1", "op": "DEQUANT", "inputs": ["src"], "dst_dtype": "f16"}, {"id": "dq2", "op": "DEQUANT", "inputs": ["src"], "dst_dtype": "f16"}, {"id": "cp1", "op": "CPY", "inputs": ["dq1"]}, {"id": "cp2", "op": "CONT", "inputs": ["cp1"]}, {"id": "out", "op": "ADD", "inputs": ["cp2", "dq2"]}, {"id": "dead", "op": "MUL", "inputs": ["src"]}], outputs=["out"])
        self.assertTrue((ke8["dead_nodes"], len(ke8["duplicate_dequants"]), ke8["redundant_copies"]) == (["dead"], 1, ["cp2"]) and "out" in ke8["inplace_candidates"])
        ke9 = mw6.check_scratch_arena_aliasing([{"name": "a", "start_step": 0, "end_step": 2, "size_bytes": 1000}, {"name": "b", "start_step": 1, "end_step": 3, "size_bytes": 1500}, {"name": "c", "start_step": 3, "end_step": 5, "size_bytes": 900}, {"name": "d", "start_step": 4, "end_step": 6, "size_bytes": 1200}], alignment=256)
        self.assertTrue(ke9["alias_safe"] and ke9["overlap_proof_checked_pairs"] == 6 and ke9["saved_bytes"] > 0 and ke9["arena_peak_bytes"] < ke9["naive_sum_bytes"])
        ke10 = mw6.profile_host_per_token_overhead(iters=40, vocab_size=128, top_k=8)
        self.assertTrue(ke10["total_p50_us"] > 0 and ke10["total_p99_us"] >= ke10["total_p50_us"] and ke10["sampling_p50_us"] > 0 and ke10["detok_p50_us"] > 0)
        ke12 = mw6.audit_baremetal_targets(repo_root=_REPO_ROOT)
        self.assertTrue(ke12["baremetal_present"] and all(q in ke12["covered_quants"] for q in ("q4_0", "q8_0", "q4_K", "q6_K")) and any("avx2.c" in f for f in ke12["simd_files"]) and any("simd_neon.c" in f for f in ke12["simd_files"]) and any("amd_rdna2_pm4.c" in f for f in ke12["gpu_driver_files"]))
        with tempfile.TemporaryDirectory() as td:
            cf = Path(td) / "vk_cache.bin"
            cap: dict[str, object] = {}

            def ok_run(cmd, **kw):
                cap["env"] = kw["env"]
                Path(kw["env"]["SANDRUNE_PIPELINE_CACHE"]).write_bytes(b"CACHE" * 20)
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            res = mw6.prewarm_pipeline_cache("/bin/llama-bench", "/models/demo.gguf", cache_path=cf, runner=ok_run)
            self.assertEqual((res["cmd"], cap["env"]["SANDRUNE_PIPELINE_CACHE"], res["cache_exists"], res["cache_bytes"]), (["/bin/llama-bench", "-m", "/models/demo.gguf", "-p", "1", "-n", "1", "-r", "1"], str(cf), True, 100))
            with self.assertRaises(mw6.MultiplierError):
                mw6.prewarm_pipeline_cache("/bin/llama-bench", "/models/demo.gguf", cache_path=cf, runner=lambda c, **k: subprocess.CompletedProcess(c, 2, stdout="", stderr="boom"))
            sym = Path(td) / "sym_cache.bin"
            os.symlink(cf, sym)
            with self.assertRaises(mw6.MultiplierError):
                mw6.prewarm_pipeline_cache("/bin/llama-bench", "/models/demo.gguf", cache_path=sym, runner=ok_run)
        for cmd in (
            [sys.executable, str(_THIS_DIR / "asahi_udmabuf_probe.py"), "--json"],
            [sys.executable, str(_THIS_DIR / "engram_quant_bench.py"), "--rows", "32", "--dim", "64", "--batches", "4", "--json"],
            [sys.executable, str(_THIS_DIR / "multipliers_wave6.py"), "list", "--json"],
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            self.assertTrue(proc.returncode == 0 and isinstance(json.loads(proc.stdout), dict), proc.stderr)


if __name__ == "__main__":
    unittest.main()
