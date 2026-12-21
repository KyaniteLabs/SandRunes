"""Unit tests for QT-07 vendor matrix-core device profiles and tile genomes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.sandrune.evolve.device_profiles import DEVICE_PROFILES, DeviceProfile
from tools.sandrune.evolve.vendor_matrix_profiles import (
    FALSIFIED_NON_COOPMAT_PROFILES,
    SCHEMA,
    TileGenome,
    VENDOR_MATRIX_PROFILES,
    VendorMatrixProfileError,
    compute_operational_intensity,
    estimate_regs_per_thread,
    generate_valid_tile_genomes,
    get_vendor_matrix_profile,
    list_vendor_matrix_profiles,
    validate_tile_genome,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.sandrune.evolve.vendor_matrix_profiles", *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def _valid_ada_fp8_genome(**overrides) -> dict:
    base = {
        "profile_id": "nvidia_ada",
        "quant": "fp8_e4m3",
        "bm": 128,
        "bn": 128,
        "bk": 64,
        "wm": 64,
        "wn": 32,
        "mma_m": 16,
        "mma_n": 16,
        "mma_k": 16,
        "n_warps": 8,
        "num_stages": 2,
        "stage_bytes": 16384,
        "elem_bytes": 1.0,
        "acc_dtype": "f32",
    }
    base.update(overrides)
    return base


class TestVendorMatrixProfiles(unittest.TestCase):
    def test_schema_and_all_five_profiles_registered(self):
        self.assertEqual(SCHEMA, "sandrune.vendor_matrix_profiles_qt07.v1")
        expected = [
            "amd_rdna3",
            "amd_rdna4",
            "intel_xe2",
            "nvidia_ada",
            "nvidia_blackwell",
        ]
        self.assertEqual(list_vendor_matrix_profiles(), expected)
        self.assertEqual(sorted(VENDOR_MATRIX_PROFILES), expected)

    def test_nvidia_ada_profile_specs(self):
        p = get_vendor_matrix_profile("nvidia_ada")
        self.assertEqual(p.vendor, "nvidia")
        self.assertEqual(p.arch, "sm_89")
        self.assertEqual(p.coopmat_extension, "VK_KHR_cooperative_matrix")
        self.assertEqual(p.warp_size, 32)
        self.assertEqual(p.max_shmem_bytes, 100 * 1024)
        self.assertTrue(p.supports_fp8)
        self.assertTrue(p.supports_fp8_e4m3)
        self.assertFalse(p.supports_fp4)
        self.assertFalse(p.supports_mxfp4)
        self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant("f16")], [(16, 16, 16)])
        self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant("bf16")], [(16, 16, 16)])
        self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant("fp8")], [(16, 16, 16)])
        self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant("int8")], [(16, 16, 32)])

    def test_nvidia_blackwell_profile_specs(self):
        p = get_vendor_matrix_profile("nvidia_blackwell")
        self.assertEqual(p.vendor, "nvidia")
        self.assertIn("sm_100", p.supported_arches)
        self.assertIn("sm_120", p.supported_arches)
        self.assertEqual(p.coopmat_extension, "VK_NV_cooperative_matrix2")
        self.assertEqual(p.warp_size, 32)
        self.assertEqual(p.max_shmem_bytes, 228 * 1024)
        self.assertTrue(p.supports_fp8)
        self.assertTrue(p.supports_fp4)
        self.assertTrue(p.supports_mxfp4)
        self.assertTrue(p.supports_quant("fp8")[0])
        self.assertTrue(p.supports_quant("fp4")[0])
        self.assertTrue(p.supports_quant("mxfp4")[0])
        self.assertTrue(p.supports_quant("f16")[0])
        self.assertTrue(p.supports_quant("bf16")[0])

    def test_amd_rdna3_profile_specs_and_device_parity(self):
        p = get_vendor_matrix_profile("amd_rdna3")
        base = DEVICE_PROFILES["amd_rdna3"]
        self.assertEqual(p.vendor, "amd")
        self.assertEqual(p.arch, "gfx11")
        self.assertEqual(p.coopmat_extension, "VK_KHR_cooperative_matrix")
        self.assertEqual(p.warp_size, 32)
        self.assertEqual(p.max_shmem_bytes, 64 * 1024)
        self.assertFalse(p.supports_fp8)
        self.assertFalse(p.supports_fp4)
        self.assertEqual(p.regs_per_sm, base.regs_per_sm)
        self.assertEqual(p.max_regs_per_thread, base.max_regs_per_thread)
        self.assertEqual(p.sm_count, base.sm_count)
        for q in ("f16", "bf16", "int8"):
            self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant(q)], [(16, 16, 16)])

    def test_amd_rdna4_profile_specs(self):
        p = get_vendor_matrix_profile("amd_rdna4")
        self.assertEqual(p.vendor, "amd")
        self.assertEqual(p.arch, "gfx12")
        self.assertEqual(p.coopmat_extension, "VK_KHR_cooperative_matrix")
        self.assertEqual(p.warp_size, 32)
        self.assertEqual(p.max_shmem_bytes, 64 * 1024)
        self.assertTrue(p.supports_fp8)
        self.assertTrue(p.supports_fp8_e4m3)
        self.assertFalse(p.supports_fp4)
        self.assertFalse(p.supports_mxfp4)
        for q in ("f16", "bf16", "fp8", "int8"):
            self.assertEqual([s.as_tuple() for s in p.mma_shapes_for_quant(q)], [(16, 16, 16)])

    def test_intel_xe2_profile_specs(self):
        p = get_vendor_matrix_profile("intel_xe2")
        self.assertEqual(p.vendor, "intel")
        self.assertIn("BMG", p.supported_arches)
        self.assertIn("LNL", p.supported_arches)
        self.assertEqual(p.coopmat_extension, "VK_KHR_cooperative_matrix")
        self.assertEqual(p.warp_size, 16)
        self.assertEqual(p.max_shmem_bytes, 128 * 1024)
        self.assertFalse(p.supports_fp8)
        self.assertFalse(p.supports_fp4)
        shapes = [s.as_tuple() for s in p.mma_shapes_for_quant("f16")]
        self.assertEqual(shapes, [(8, 16, 16), (16, 16, 16)])
        self.assertEqual(shapes, [s.as_tuple() for s in p.mma_shapes_for_quant("bf16")])
        self.assertEqual(shapes, [s.as_tuple() for s in p.mma_shapes_for_quant("int8")])

    def test_to_device_profile_matches_identity(self):
        for pid in list_vendor_matrix_profiles():
            vp = get_vendor_matrix_profile(pid)
            dp = vp.to_device_profile()
            self.assertIsInstance(dp, DeviceProfile)
            self.assertEqual(dp.identity_tuple(), vp.identity_tuple())
            self.assertEqual(dp.max_shmem_bytes, vp.max_shmem_bytes)
            self.assertEqual(dp.warp_size, vp.warp_size)
            self.assertTrue(dp.coopmat_support)

    def test_tile_divisibility_invariants_enforced(self):
        cases = [
            ({"bm": 120, "wm": 60}, "bm (120) not divisible by mma_m"),
            ({"bn": 120, "wn": 30}, "bn (120) not divisible by mma_n"),
            ({"bk": 24}, "bk (24) not divisible by mma_k"),
            ({"n_warps": 4}, "warp grid"),
            ({"wm": 48, "wn": 32}, "not divisible by warp tile"),
        ]
        for patch, needle in cases:
            with self.subTest(patch=patch):
                res = validate_tile_genome("nvidia_ada", _valid_ada_fp8_genome(**patch))
                self.assertFalse(res.valid)
                self.assertTrue(any(needle in r for r in res.reasons), res.reasons)

    def test_shmem_exact_formula_and_custom_cap(self):
        ada = get_vendor_matrix_profile("nvidia_ada")
        # (128*64 + 64*128) * 1.0 = 16384; exact limit passes, +1 fails.
        exact_stage = ada.max_shmem_bytes - 16384
        ok = validate_tile_genome(ada, _valid_ada_fp8_genome(stage_bytes=exact_stage))
        self.assertTrue(ok.valid, ok.reasons)
        self.assertEqual(ok.shmem_bytes, ada.max_shmem_bytes)

        over = validate_tile_genome(ada, _valid_ada_fp8_genome(stage_bytes=exact_stage + 1))
        self.assertFalse(over.valid)
        self.assertTrue(any("shmem_bytes" in r for r in over.reasons), over.reasons)

        capped = validate_tile_genome(ada, _valid_ada_fp8_genome(stage_bytes=0), max_shmem_bytes=16383)
        self.assertFalse(capped.valid)
        with self.assertRaises(VendorMatrixProfileError):
            validate_tile_genome(ada, _valid_ada_fp8_genome(), max_shmem_bytes=ada.max_shmem_bytes + 1)

    def test_register_pressure_budget_and_acc_dtype(self):
        # On RDNA3 wave32 (max 256 regs/thread), wm=128 wn=128 f32 acc needs 512 regs -> reject.
        huge_regs = {
            "profile_id": "amd_rdna3",
            "quant": "f16",
            "bm": 256,
            "bn": 128,
            "bk": 32,
            "wm": 128,
            "wn": 128,
            "mma_m": 16,
            "mma_n": 16,
            "mma_k": 16,
            "n_warps": 2,
            "num_stages": 1,
            "stage_bytes": 0,
            "elem_bytes": 2.0,
            "acc_dtype": "f32",
        }
        res = validate_tile_genome("amd_rdna3", huge_regs)
        self.assertFalse(res.valid)
        self.assertTrue(any("regs/thread" in r for r in res.reasons), res.reasons)

        g_f32 = TileGenome.from_dict(_valid_ada_fp8_genome(acc_dtype="f32"))
        g_f16 = TileGenome.from_dict(_valid_ada_fp8_genome(acc_dtype="f16"))
        self.assertLess(estimate_regs_per_thread(g_f16, 32), estimate_regs_per_thread(g_f32, 32))

    def test_n_warps_bounds_enforced(self):
        too_few = validate_tile_genome(
            "nvidia_ada",
            _valid_ada_fp8_genome(bm=64, bn=64, wm=64, wn=64, n_warps=1),
        )
        self.assertFalse(too_few.valid)
        self.assertTrue(any("n_warps" in r for r in too_few.reasons), too_few.reasons)

        too_many = validate_tile_genome(
            "nvidia_ada",
            _valid_ada_fp8_genome(bm=256, bn=128, wm=32, wn=32, n_warps=32, stage_bytes=0),
        )
        self.assertFalse(too_many.valid)
        self.assertTrue(any("n_warps" in r for r in too_many.reasons), too_many.reasons)

    def test_fp8_capability_gating(self):
        for pid in ("nvidia_ada", "nvidia_blackwell", "amd_rdna4"):
            with self.subTest(allowed=pid):
                cands = generate_valid_tile_genomes(pid, "fp8_e4m3", limit=5)
                self.assertGreater(len(cands), 0)
                self.assertTrue(all(validate_tile_genome(pid, c.genome).valid for c in cands))

        for pid in ("amd_rdna3", "intel_xe2"):
            with self.subTest(blocked=pid):
                with self.assertRaises(VendorMatrixProfileError):
                    generate_valid_tile_genomes(pid, "fp8")
                bad = _valid_ada_fp8_genome(profile_id=pid, quant="fp8_e4m3", stage_bytes=0)
                res = validate_tile_genome(pid, bad)
                self.assertFalse(res.valid)
                self.assertTrue(any("FP8" in r for r in res.reasons), res.reasons)

    def test_fp4_and_mxfp4_capability_gating(self):
        for q in ("fp4", "mxfp4", "nvfp4"):
            cands = generate_valid_tile_genomes("nvidia_blackwell", q, limit=5)
            self.assertGreater(len(cands), 0)
            self.assertTrue(all(c.genome.elem_bytes == 0.5 for c in cands))
            self.assertTrue(all(validate_tile_genome("nvidia_blackwell", c.genome).valid for c in cands))

        for pid in ("nvidia_ada", "amd_rdna3", "amd_rdna4", "intel_xe2"):
            for q in ("fp4", "mxfp4"):
                with self.subTest(profile=pid, quant=q):
                    with self.assertRaises(VendorMatrixProfileError):
                        generate_valid_tile_genomes(pid, q)
                    bad = _valid_ada_fp8_genome(
                        profile_id=pid,
                        quant=q,
                        elem_bytes=0.5,
                        mma_k=32 if pid == "nvidia_ada" else 16,
                        stage_bytes=0,
                    )
                    res = validate_tile_genome(pid, bad)
                    self.assertFalse(res.valid)
                    self.assertTrue(any("FP4" in r for r in res.reasons), res.reasons)

    def test_falsified_non_coopmat_profiles_blocked(self):
        for fid in sorted(FALSIFIED_NON_COOPMAT_PROFILES):
            with self.subTest(falsified=fid):
                with self.assertRaises(VendorMatrixProfileError):
                    get_vendor_matrix_profile(fid)
                with self.assertRaises(VendorMatrixProfileError):
                    generate_valid_tile_genomes(fid, "f16")
                res = validate_tile_genome(fid, _valid_ada_fp8_genome(profile_id=fid, quant="f16", elem_bytes=2.0))
                self.assertFalse(res.valid)
                self.assertTrue(any("Falsified regime" in r for r in res.reasons), res.reasons)

        for dev_id in ("amd_rdna2", "intel_uhd_gen9", "cpu_avx2_neon"):
            dp = DEVICE_PROFILES[dev_id]
            res = validate_tile_genome(dp, _valid_ada_fp8_genome(profile_id=dev_id, quant="f16", elem_bytes=2.0))
            self.assertFalse(res.valid)
            self.assertTrue(any("Falsified regime" in r for r in res.reasons), res.reasons)

    def test_agx_falsified_regimes_blocked(self):
        agx = DEVICE_PROFILES["apple_agx_m1"]
        bf16_128 = {
            "profile_id": "apple_agx_m1",
            "quant": "bf16",
            "bm": 128,
            "bn": 128,
            "bk": 32,
            "wm": 32,
            "wn": 32,
            "mma_m": 8,
            "mma_n": 8,
            "mma_k": 8,
            "n_warps": 16,
            "num_stages": 1,
            "stage_bytes": 0,
            "elem_bytes": 2.0,
            "acc_dtype": "f16",
        }
        res_bf16 = validate_tile_genome(agx, bf16_128)
        self.assertFalse(res_bf16.valid)
        self.assertTrue(any("AGX falsified" in r for r in res_bf16.reasons), res_bf16.reasons)

        cm16 = dict(bf16_128, quant="f16", bm=64, bn=64, n_warps=4, mma_m=16, mma_n=16, mma_k=16)
        res_cm16 = validate_tile_genome(agx, cm16)
        self.assertFalse(res_cm16.valid)
        self.assertTrue(any("16x16x16" in r for r in res_cm16.reasons), res_cm16.reasons)

    def test_dequant_f16_quants_and_elem_bytes_mismatch(self):
        cands = generate_valid_tile_genomes("amd_rdna3", "q4_K", limit=5)
        self.assertGreater(len(cands), 0)
        self.assertTrue(all(c.genome.elem_bytes == 2.0 for c in cands))
        # q4_K global bytes per elem are smaller than FP16 staging bytes.
        top = cands[0].genome
        f16_equiv = TileGenome.from_dict(dict(top.canonical_dict(), quant="f16"))
        self.assertGreater(compute_operational_intensity(top), compute_operational_intensity(f16_equiv))

        with self.assertRaises(VendorMatrixProfileError):
            TileGenome.from_dict(_valid_ada_fp8_genome(quant="q4_K", elem_bytes=0.5))

    def test_deterministic_ranking_and_metrics(self):
        first = generate_valid_tile_genomes("nvidia_blackwell", "mxfp4", limit=25)
        second = generate_valid_tile_genomes("nvidia_blackwell", "mxfp4", limit=25)
        self.assertEqual(len(first), 25)
        self.assertEqual([c.genome.genome_id() for c in first], [c.genome.genome_id() for c in second])
        self.assertEqual([c.rank for c in first], list(range(1, 26)))
        scores = [c.score for c in first]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for c in first:
            self.assertLessEqual(c.shmem_bytes, c.shmem_limit)
            self.assertGreater(c.occupancy, 0.0)
            self.assertGreater(c.operational_intensity, 0.0)

    def test_large_balanced_tile_outranks_small_tile(self):
        all_cands = generate_valid_tile_genomes("nvidia_ada", "f16")
        top = all_cands[0]
        small = [c for c in all_cands if c.genome.bm <= 32 and c.genome.bn <= 32]
        self.assertGreater(len(small), 0)
        self.assertGreater(top.genome.bm, 32)
        self.assertGreater(top.genome.bn, 32)
        self.assertGreater(top.score, small[0].score)
        self.assertGreater(top.operational_intensity, small[0].operational_intensity)

    def test_genome_canonical_roundtrip_and_strict_keys(self):
        g1 = TileGenome.from_dict(_valid_ada_fp8_genome())
        g2 = TileGenome.from_dict(g1.canonical_dict())
        self.assertEqual(g1.genome_id(), g2.genome_id())
        self.assertEqual(g1.to_dict()["shmem_bytes"], 32768)

        with self.assertRaises(VendorMatrixProfileError):
            TileGenome.from_dict(dict(_valid_ada_fp8_genome(), bogus=1))
        missing = _valid_ada_fp8_genome()
        del missing["bk"]
        with self.assertRaises(VendorMatrixProfileError):
            TileGenome.from_dict(missing)

    def test_fail_closed_numeric_edge_cases(self):
        bad_values = [True, False, float("nan"), float("inf"), float("-inf"), 10**400, 0, -16, 16.5, "128"]
        for bad in bad_values:
            with self.subTest(bad=repr(bad)[:40]):
                with self.assertRaises(VendorMatrixProfileError):
                    TileGenome.from_dict(_valid_ada_fp8_genome(bm=bad))

        for bad_elem in (True, False, float("nan"), float("inf"), float("-inf"), 10**400, -1.0, 0.0, 3.0):
            with self.subTest(bad_elem=repr(bad_elem)[:40]):
                with self.assertRaises(VendorMatrixProfileError):
                    TileGenome.from_dict(_valid_ada_fp8_genome(elem_bytes=bad_elem))

        for bad_cap in (True, False, 0, -1, 10**400):
            with self.subTest(bad_cap=repr(bad_cap)[:40]):
                with self.assertRaises(VendorMatrixProfileError):
                    generate_valid_tile_genomes("nvidia_ada", "f16", max_shmem_bytes=bad_cap)

    def test_fail_closed_string_and_control_chars(self):
        for bad_str in ("", "  ", "nvidia_ada\n", "nvidia\x00ada", "amd_rdna3\t", "intel_xe2\x7f", " nvidia_ada"):
            with self.subTest(bad_str=repr(bad_str)):
                with self.assertRaises(VendorMatrixProfileError):
                    get_vendor_matrix_profile(bad_str)
                with self.assertRaises(VendorMatrixProfileError):
                    generate_valid_tile_genomes(bad_str, "f16")

        for bad_q in ("", "fp8\n", "fp2", "f32", "q1_0", "f16\x00", 123):
            with self.subTest(bad_q=repr(bad_q)):
                with self.assertRaises(VendorMatrixProfileError):
                    generate_valid_tile_genomes("nvidia_ada", bad_q)  # type: ignore[arg-type]

    def test_cli_list_json_and_falsified(self):
        proc = _run_cli("list", "--json", "--include-falsified")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["schema"], SCHEMA)
        self.assertEqual(data["count"], 5)
        names = [p["name"] for p in data["profiles"]]
        self.assertEqual(
            names,
            ["amd_rdna3", "amd_rdna4", "intel_xe2", "nvidia_ada", "nvidia_blackwell"],
        )
        self.assertIn("amd_rdna2", data["falsified_non_coopmat"])
        self.assertIn("intel_uhd_gen9", data["falsified_non_coopmat"])

    def test_cli_generate_json_and_error_exit2(self):
        ok = _run_cli("generate", "--profile", "nvidia_blackwell", "--quant", "mxfp4", "--limit", "3", "--json")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        payload = json.loads(ok.stdout)
        self.assertEqual(payload["schema"], SCHEMA)
        self.assertEqual(payload["count"], 3)
        self.assertEqual(payload["candidates"][0]["rank"], 1)

        bad_fp8 = _run_cli("generate", "--profile", "amd_rdna3", "--quant", "fp8", "--json")
        self.assertEqual(bad_fp8.returncode, 2)
        self.assertIn("FP8", bad_fp8.stderr)

        bad_rdna2 = _run_cli("generate", "--profile", "amd_rdna2", "--quant", "f16", "--json")
        self.assertEqual(bad_rdna2.returncode, 2)
        self.assertIn("Falsified regime", bad_rdna2.stderr)

        huge_cap = _run_cli("generate", "--profile", "nvidia_ada", "--quant", "f16", "--max-shmem-bytes", "1" + "0" * 400)
        self.assertEqual(huge_cap.returncode, 2)
        self.assertIn("ERROR:", huge_cap.stderr)

    def test_cli_validate_roundtrip_and_poisoned_json(self):
        valid_json = json.dumps(_valid_ada_fp8_genome())
        ok = _run_cli("validate", "--profile", "nvidia_ada", "--genome", valid_json, "--json")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        parsed = json.loads(ok.stdout)
        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["shmem_bytes"], 32768)

        # Invalid genome returns exit 2 with JSON payload and stderr reason.
        invalid_json = json.dumps(_valid_ada_fp8_genome(profile_id="intel_xe2", quant="fp8"))
        inv = _run_cli("validate", "--profile", "intel_xe2", "--genome", invalid_json, "--json")
        self.assertEqual(inv.returncode, 2)
        inv_data = json.loads(inv.stdout)
        self.assertFalse(inv_data["valid"])
        self.assertIn("FP8", inv.stderr)

        # NaN, Infinity, duplicate keys, 1e500, and 10**400 fail closed with exit 2.
        poisoned_payloads = [
            valid_json.replace('"elem_bytes": 1.0', '"elem_bytes": NaN'),
            valid_json.replace('"elem_bytes": 1.0', '"elem_bytes": Infinity'),
            valid_json.replace('"bm": 128', '"bm": 1e500'),
            valid_json.replace('"bm": 128', '"bm": 1' + '0' * 400),
            valid_json.replace('"bm": 128', '"bm": true'),
            '{"bm": 64, "bm": 128}',
            '{"profile_id": "nvidia_ada\\n", "quant": "f16"}',
        ]
        for poisoned in poisoned_payloads:
            with self.subTest(poisoned=poisoned[:60]):
                proc = _run_cli("validate", "--profile", "nvidia_ada", "--genome", poisoned, "--json")
                self.assertEqual(proc.returncode, 2, f"Expected exit 2 for {poisoned!r}, got {proc.returncode}")
                self.assertIn("ERROR:", proc.stderr)

    def test_cli_validate_genome_file_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "genome.json"
            p.write_text(json.dumps(_valid_ada_fp8_genome()), encoding="ascii")
            ok = _run_cli("validate", "--profile", "nvidia_ada", "--genome-file", str(p), "--json")
            self.assertEqual(ok.returncode, 0, ok.stderr)

            link = Path(tmp) / "link.json"
            os.symlink(p, link)
            bad = _run_cli("validate", "--profile", "nvidia_ada", "--genome-file", str(link), "--json")
            self.assertEqual(bad.returncode, 2)
            self.assertIn("symlink", bad.stderr.lower())


if __name__ == "__main__":
    unittest.main()
