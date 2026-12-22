#!/usr/bin/env python3
"""Wave 2 Lane 2B tests: live ISA probing (KE-11, TP-10) and QT-07 -> KE-05 seeding."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

from tools.sandrune import arm_simd_planner as tp10
from tools.sandrune import cpu_vec_planner as ke11
from tools.sandrune.evolve import autotune_db as ke05
from tools.sandrune.evolve import vendor_matrix_profiles as qt07

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMIT_SHA = "2ca91fe000000000000000000000000000000000"
STAMP = "2026-12-20T23:10:00Z"

# Representative Linux /proc/cpuinfo fixtures.
EPYC_9354P_CPUINFO = """\
processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: AMD EPYC 9354P 32-Core Processor
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep avx avx2 fma f16c bmi2 avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_bf16
processor\t: 1
vendor_id\t: AuthenticAMD
model name\t: AMD EPYC 9354P 32-Core Processor
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep avx avx2 fma f16c bmi2 avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_bf16
"""

JETSON_ORIN_CPUINFO = """\
processor\t: 0
BogoMIPS\t: 62.50
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp i8mm bf16
Hardware\t: NVIDIA Orin Cortex-A78AE
processor\t: 1
BogoMIPS\t: 62.50
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp i8mm bf16
Hardware\t: NVIDIA Orin Cortex-A78AE
"""


def _fake_runner_for_outputs(outputs: list[tuple[int, str, str]]):
    idx = {"i": 0}

    def _run(cmd, **kwargs):
        i = idx["i"]
        idx["i"] += 1
        rc, out, err = outputs[min(i, len(outputs) - 1)]
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err)

    return _run


def _darwin_sysctl_bool(key: str) -> bool:
    proc = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip() == "1"


class TestLiveMacOSAppleM4ISA(unittest.TestCase):
    @unittest.skipUnless(platform.system() == "Darwin", "requires macOS sysctl")
    def test_live_macos_sysctl_ke11_detects_m4_features(self) -> None:
        info = ke11.detect_host_isa()
        has_i8mm = _darwin_sysctl_bool("hw.optional.arm.FEAT_I8MM")
        has_bf16 = _darwin_sysctl_bool("hw.optional.arm.FEAT_BF16")
        self.assertEqual(info["source"], "macos_sysctl")
        self.assertEqual(info["arch"], "arm64")
        self.assertIn("dotprod", info["features"])
        if has_i8mm:
            self.assertIn("i8mm", info["features"])
        else:
            self.assertNotIn("i8mm", info["features"])
        self.assertIn("neon", info["features"])
        self.assertIn("fp16", info["extended_features"])
        if has_bf16:
            self.assertIn("bf16", info["extended_features"])
        else:
            self.assertNotIn("bf16", info["extended_features"])
        if "Apple M4" in info.get("brand", ""):
            self.assertIn("sme", info["features"])
            self.assertIn("sme2", info["extended_features"])
            self.assertEqual(info["sme_svl_bits"], 512)
            self.assertGreaterEqual(info["p_cores"], 4)
            self.assertGreaterEqual(info["e_cores"], 4)

    @unittest.skipUnless(platform.system() == "Darwin", "requires macOS sysctl")
    def test_live_macos_sysctl_tp10_detects_m4_profile(self) -> None:
        profile = tp10.detect_host_cpu_profile()
        has_i8mm = _darwin_sysctl_bool("hw.optional.arm.FEAT_I8MM")
        self.assertEqual(profile.arch, "aarch64")
        self.assertIn("dotprod", profile.features)
        if has_i8mm:
            self.assertIn("i8mm", profile.features)
        else:
            self.assertNotIn("i8mm", profile.features)
        self.assertIn("fp16", profile.features)
        self.assertIn("neon", profile.features)
        if "Apple M4" in profile.name:
            self.assertIn("sme", profile.features)
            self.assertIn("sme2", profile.features)
            self.assertEqual(profile.sme_svl_bits, 512)

    @unittest.skipUnless(platform.system() == "Darwin", "requires macOS sysctl")
    def test_live_cli_probe_host_json(self) -> None:
        has_i8mm = _darwin_sysctl_bool("hw.optional.arm.FEAT_I8MM")
        proc_ke = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.cpu_vec_planner", "--probe-host", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_ke.returncode, 0, proc_ke.stderr)
        data_ke = json.loads(proc_ke.stdout)
        self.assertIn("dotprod", data_ke["features"])
        if has_i8mm:
            self.assertIn("i8mm", data_ke["features"])
        else:
            self.assertNotIn("i8mm", data_ke["features"])

        proc_tp = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.arm_simd_planner", "probe", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_tp.returncode, 0, proc_tp.stderr)
        data_tp = json.loads(proc_tp.stdout)
        self.assertIn("dotprod", data_tp["profile"]["features"])
        if has_i8mm:
            self.assertIn("i8mm", data_tp["profile"]["features"])
        else:
            self.assertNotIn("i8mm", data_tp["profile"]["features"])

    def test_m4_probe_bin_detects_missing_i8mm_and_sme(self) -> None:
        m4_sysctl = (
            "machdep.cpu.brand_string: Apple M4\n"
            "hw.optional.arm64: 1\n"
            "hw.optional.arm.AdvSIMD: 1\n"
            "hw.optional.arm.FEAT_FP16: 1\n"
            "hw.optional.arm.FEAT_DotProd: 1\n"
            "hw.optional.arm.FEAT_I8MM: 1\n"
            "hw.optional.arm.FEAT_SME: 1\n"
            "hw.optional.arm.FEAT_SME2: 1\n"
            "hw.optional.arm.sme_max_svl_b: 64\n"
            "hw.ncpu: 10\n"
        )
        banner_missing = "CPU : NEON = 1 | FP16_VA = 1 | DOTPROD = 1 | MATMUL_INT8 = 0 | SME = 0\n"
        receipt_ke = ke11.probe_live_cpu_isa(
            "/fake/llama-bench",
            sysctl_text=m4_sysctl,
            runner=_fake_runner_for_outputs([(0, banner_missing, "")]),
        )
        self.assertEqual(receipt_ke["status"], "GAP")
        self.assertIn("i8mm", receipt_ke["missing_compiled_features"])
        self.assertIn("sme", receipt_ke["missing_compiled_features"])
        self.assertEqual(len(receipt_ke["receipt_sha256"]), 64)

        receipt_tp = tp10.probe_live_cpu_isa(
            "/fake/llama-bench",
            sysctl_text=m4_sysctl,
            runner=_fake_runner_for_outputs([(0, banner_missing, "")]),
        )
        self.assertEqual(receipt_tp["status"], "GAP")
        self.assertIn("i8mm", receipt_tp["missing_compiled_features"])
        self.assertIn("sme", receipt_tp["missing_compiled_features"])


class TestLinuxCpuinfoFixturesAndGaps(unittest.TestCase):
    def test_epyc_9354p_avx512_vnni_bf16_detection_and_gap(self) -> None:
        host = ke11.parse_linux_cpuinfo_isa(EPYC_9354P_CPUINFO)
        self.assertEqual(host["arch"], "x86_64")
        self.assertIn("avx2", host["features"])
        self.assertIn("avx512", host["features"])
        self.assertIn("avx512_vnni", host["features"])
        self.assertIn("avx512f", host["extended_features"])
        self.assertIn("avx512_bf16", host["extended_features"])
        self.assertEqual(host["p_cores"], 2)

        # Binary compiled with AVX2 only -> flags AVX-512 / VNNI / BF16 gap.
        banner_gap = "CPU : AVX2 = 1 | AVX512 = 0 | AVX512_VNNI = 0 | AVX512_BF16 = 0\n"
        rec_gap = ke11.probe_live_cpu_isa(
            "/fake/llama-bench",
            cpuinfo_text=EPYC_9354P_CPUINFO,
            runner=_fake_runner_for_outputs([(0, banner_gap, "")]),
        )
        self.assertEqual(rec_gap["status"], "GAP")
        for flag in ("avx512", "avx512f", "avx512_vnni", "avx512_bf16"):
            self.assertIn(flag, rec_gap["missing_compiled_features"])
        self.assertIn("-DGGML_AVX512=ON", rec_gap["recommended_cmake_flags"])
        self.assertIn("-DGGML_AVX512_VNNI=ON", rec_gap["recommended_cmake_flags"])
        self.assertIn("-DGGML_AVX512_BF16=ON", rec_gap["recommended_cmake_flags"])

        # Binary compiled with full EPYC flags -> PASS.
        banner_ok = "CPU : AVX2 = 1 | AVX512 = 1 | AVX512F = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1\n"
        rec_ok = ke11.probe_live_cpu_isa(
            "/fake/llama-bench",
            cpuinfo_text=EPYC_9354P_CPUINFO,
            runner=_fake_runner_for_outputs([(0, banner_ok, "")]),
        )
        self.assertEqual(rec_ok["status"], "PASS")
        self.assertEqual(rec_ok["missing_compiled_features"], [])

        # TP-10 extended detection agrees on EPYC flags.
        tp_ext = tp10.detect_extended_features_from_cpuinfo(EPYC_9354P_CPUINFO)
        self.assertEqual(tp_ext["arch"], "x86_64")
        self.assertIn("avx512f", tp_ext["extended_features"])
        self.assertIn("avx512_vnni", tp_ext["extended_features"])
        self.assertIn("avx512_bf16", tp_ext["extended_features"])

    def test_jetson_orin_cortex_a78ae_detection_and_gap(self) -> None:
        host = ke11.parse_linux_cpuinfo_isa(JETSON_ORIN_CPUINFO)
        self.assertEqual(host["arch"], "arm64")
        self.assertEqual(set(host["features"]), {"neon", "dotprod", "i8mm"})
        self.assertIn("fp16", host["extended_features"])
        self.assertIn("bf16", host["extended_features"])

        banner_no_i8mm = "CPU : NEON = 1 | FP16_VA = 1 | DOTPROD = 1 | MATMUL_INT8 = 0 | BF16 = 1\n"
        rec_gap = ke11.probe_live_cpu_isa(
            "/fake/test-backend-ops",
            cpuinfo_text=JETSON_ORIN_CPUINFO,
            runner=_fake_runner_for_outputs([(0, "", banner_no_i8mm)]),
        )
        self.assertEqual(rec_gap["status"], "GAP")
        self.assertEqual(rec_gap["missing_compiled_features"], ["i8mm"])
        self.assertIn("-DGGML_CPU_KLEIDIAI=ON", rec_gap["recommended_cmake_flags"])

        tp_prof = tp10.detect_host_cpu_profile(cpuinfo_text=JETSON_ORIN_CPUINFO)
        self.assertEqual(tp_prof.arch, "aarch64")
        self.assertIn("dotprod", tp_prof.features)
        self.assertIn("i8mm", tp_prof.features)
        self.assertNotIn("sme", tp_prof.features)

        rec_tp_ok = tp10.probe_live_cpu_isa(
            "/fake/llama-bench",
            cpuinfo_text=JETSON_ORIN_CPUINFO,
            runner=_fake_runner_for_outputs(
                [(0, "CPU : NEON = 1 | FP16_VA = 1 | DOTPROD = 1 | MATMUL_INT8 = 1 | BF16 = 1\n", "")]
            ),
        )
        self.assertEqual(rec_tp_ok["status"], "PASS")
        self.assertEqual(rec_tp_ok["missing_extended_features"], [])


class TestVendorMatrixProfilesToAutotuneDB(unittest.TestCase):
    def test_emit_agx_0x6f_includes_128x16_s_warptile_mmqid_and_blocks_bf16_128x128(self) -> None:
        cands = qt07.emit_autotune_seed_entries("agx_0x6f", op="mul_mm_cm1", quant="q4_K")
        self.assertGreaterEqual(len(cands), 4)
        pipelines = [c["config"]["pipeline_name"] for c in cands]
        self.assertIn("mul_mat_id_s_128x16_bk32", pipelines)
        s_entry = next(c for c in cands if c["config"]["pipeline_name"] == "mul_mat_id_s_128x16_bk32")
        self.assertEqual(s_entry["config"]["tile_bm"], 128)
        self.assertEqual(s_entry["config"]["tile_bn"], 16)
        self.assertEqual(s_entry["config"]["tile_bk"], 32)
        self.assertEqual(s_entry["config"]["n_warps"], 8)
        self.assertEqual(s_entry["config"]["env_overrides"]["GGML_VK_AGX_ID_S_128X16"], "1")
        # Never emit fake WIN verdicts.
        for c in cands:
            self.assertEqual(c["schema"], ke05.AUTOTUNE_DB_SCHEMA)
            self.assertEqual(c["status"], "CANDIDATE_UNVERIFIED")
            self.assertNotEqual(c["verdict"], "WIN")
            self.assertEqual(set(c["key"].keys()), set(ke05.KEY_FIELDS))

        # BF16 must never emit 128x128 on AGX (GPR spill falsification).
        bf16_cands = qt07.emit_autotune_seed_entries("apple_agx_m1", op="mul_mm_cm1", quant="bf16")
        for c in bf16_cands:
            self.assertFalse(c["config"]["tile_bm"] == 128 and c["config"]["tile_bn"] == 128)

    def test_emit_all_target_gpu_profiles(self) -> None:
        for pid, quant in (
            ("amd_rdna2", "f16"),
            ("amd_rdna3", "f16"),
            ("amd_rdna4", "fp8_e4m3"),
            ("nvidia_turing", "q4_K"),
            ("nvidia_ada", "fp8_e4m3"),
            ("nvidia_blackwell", "mxfp4"),
            ("intel_xe2", "f16"),
        ):
            with self.subTest(profile=pid, quant=quant):
                cands = qt07.emit_autotune_seed_entries(pid, quant=quant, max_candidates=2)
                self.assertGreaterEqual(len(cands), 1)
                for c in cands:
                    self.assertEqual(c["status"], "CANDIDATE_UNVERIFIED")
                    self.assertEqual(c["verdict"], "INCONCLUSIVE")
                    for req in ("tile_bm", "tile_bn", "tile_bk", "n_warps", "split_k", "pipeline_name", "env_overrides"):
                        self.assertIn(req, c["config"])
        # Existing falsified regime stays intact.
        with self.assertRaises(qt07.VendorMatrixProfileError):
            qt07.emit_autotune_seed_entries("amd_rdna3", quant="fp8_e4m3")

    def test_autotune_db_rejects_unverified_seed_candidate(self) -> None:
        cand = qt07.emit_autotune_seed_entries("nvidia_ada", quant="f16", max_candidates=1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            db = ke05.ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            with self.assertRaises(ke05.AutotuneDBError):
                db.record_seed_candidate(
                    cand,
                    baseline_us=100.0,
                    candidate_us=80.0,
                    verdict=cand["verdict"],
                    receipt_sha256="b" * 64,
                    commit=COMMIT_SHA,
                    recorded_at=STAMP,
                )
            self.assertEqual(len(db), 0)

    def test_run_abba_seed_writes_only_statistically_winning_entries(self) -> None:
        cands = qt07.emit_autotune_seed_entries("agx_0x6f", op="mul_mm_id", quant="q4_K", max_candidates=3)
        # Candidate 0: clear ABBA WIN (1000, 1002 vs 850, 848)
        # Candidate 1: clear LOSS (1000, 1001 vs 1120, 1118)
        # Candidate 2: INCONCLUSIVE / NOISE (1000, 1200 vs 990, 1100)
        outputs = [
            (0, "    10 runs -  1000.00 us/run - 1.0 TFLOPS\n", ""),
            (0, "    10 runs -   850.00 us/run - 1.2 TFLOPS\n", ""),
            (0, "    10 runs -   848.00 us/run - 1.2 TFLOPS\n", ""),
            (0, "    10 runs -  1002.00 us/run - 1.0 TFLOPS\n", ""),
            (0, "    10 runs -  1000.00 us/run - 1.0 TFLOPS\n", ""),
            (0, "    10 runs -  1120.00 us/run - 0.9 TFLOPS\n", ""),
            (0, "    10 runs -  1118.00 us/run - 0.9 TFLOPS\n", ""),
            (0, "    10 runs -  1001.00 us/run - 1.0 TFLOPS\n", ""),
            (0, "    10 runs -  1000.00 us/run - 1.0 TFLOPS\n", ""),
            (0, "    10 runs -   990.00 us/run - 1.0 TFLOPS\n", ""),
            (0, "    10 runs -  1100.00 us/run - 0.9 TFLOPS\n", ""),
            (0, "    10 runs -  1200.00 us/run - 0.8 TFLOPS\n", ""),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "autotune_seed.json"
            summary = qt07.run_abba_seed(
                cands,
                bench_bin="/fake/test-backend-ops",
                db_path=db_path,
                commit=COMMIT_SHA,
                recorded_at=STAMP,
                runner=_fake_runner_for_outputs(outputs),
            )
            self.assertEqual(summary["promoted_count"], 1)
            self.assertEqual(summary["rejected_count"], 2)
            self.assertEqual([r["verdict"] for r in summary["results"]], ["WIN", "LOSS", "NOISE"])
            self.assertTrue(db_path.is_file())

            # Reload strictly through ShapeSpecializedAutotuneDB and check schema round-trip.
            reloaded = ke05.ShapeSpecializedAutotuneDB(db_path)
            self.assertEqual(len(reloaded), 1)
            hit = reloaded.lookup(cands[0]["key"])
            self.assertEqual(hit["status"], "hit")
            self.assertEqual(hit["entry"]["verdict"], "WIN")
            self.assertEqual(hit["entry"]["config"]["tile_bm"], 128)
            self.assertEqual(hit["entry"]["config"]["tile_bn"], 16)
            self.assertEqual(
                reloaded.export_env_overrides(cands[0]["key"]),
                {"GGML_VK_AGX_ID_S_128X16": "1"},
            )
            raw = json.loads(db_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema"], "sandrune.autotune_db_ke05.v1")
            for ent in raw["entries"].values():
                self.assertEqual(ent["verdict"], "WIN")
                self.assertLess(ent["candidate_us"], ent["baseline_us"])

    def test_run_abba_seed_llama_bench_jsonl_parsing(self) -> None:
        cand = qt07.emit_autotune_seed_entries("nvidia_ada", quant="q4_K", max_candidates=1)[0]
        outputs = [
            (0, json.dumps({"avg_ns": 5_000_000.0, "avg_ts": 200.0}) + "\n", ""),
            (0, json.dumps({"avg_ns": 4_000_000.0, "avg_ts": 250.0}) + "\n", ""),
            (0, json.dumps({"avg_ns": 4_050_000.0, "avg_ts": 246.9}) + "\n", ""),
            (0, json.dumps({"avg_ns": 5_020_000.0, "avg_ts": 199.2}) + "\n", ""),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "lb_db.json"
            summary = qt07.run_abba_seed(
                [cand],
                bench_bin="/fake/llama-bench",
                db_path=db_path,
                commit=COMMIT_SHA,
                model_path="/fake/model.gguf",
                recorded_at=STAMP,
                runner=_fake_runner_for_outputs(outputs),
            )
            self.assertEqual(summary["mode"], "llama-bench")
            self.assertEqual(summary["promoted_count"], 1)
            reloaded = ke05.ShapeSpecializedAutotuneDB(db_path)
            hit = reloaded.lookup(cand["key"])
            self.assertEqual(hit["status"], "hit")
            self.assertAlmostEqual(hit["entry"]["baseline_us"], 5010.0)
            self.assertAlmostEqual(hit["entry"]["candidate_us"], 4025.0)
            self.assertIsNotNone(hit["entry"]["candidate_t_s"])

    def test_vendor_seed_cli_json(self) -> None:
        proc = subprocess.run(
            [
                sys.executable, "-m", "tools.sandrune.evolve.vendor_matrix_profiles",
                "seed", "--profile", "agx_0x6f", "--op", "mul_mm_id", "--quant", "q4_K", "--json",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], "sandrune.autotune_db_ke05.v1")
        self.assertEqual(payload["candidates"][0]["config"]["tile_bm"], 128)
        self.assertEqual(payload["candidates"][0]["config"]["tile_bn"], 16)
        self.assertEqual(payload["candidates"][0]["verdict"], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
