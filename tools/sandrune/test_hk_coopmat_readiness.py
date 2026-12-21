#!/usr/bin/env python3
"""Unit tests for tools/sandrune/hk_coopmat_readiness.py (TP-06)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

from tools.sandrune import hk_coopmat_readiness as mod

REPO_ROOT = Path(__file__).resolve().parents[2]
RFC_PATCH_PATH = REPO_ROOT / "docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch"


def _full_passing_cts() -> dict[str, dict[str, int]]:
    return {
        "f16_f16": {"passed": 120, "failed": 0, "skipped": 0},
        "f16_f32": {"passed": 120, "failed": 0, "skipped": 0},
        "f32_f32": {"passed": 96, "failed": 0, "skipped": 0},
        "khr_8x8x8": {"passed": 64, "failed": 0, "skipped": 0},
        "khr_16x16x16": {"passed": 64, "failed": 0, "skipped": 0},
        "register_pressure_zero_spill": {"passed": 12, "failed": 0, "spills": 0},
    }


class TestRegalloc(unittest.TestCase):
    def test_valid_disjoint_f16(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(0, 2, 2, 2, 4, 2, 6, 2, False, False)
        self.assertEqual(res["schema"], mod.SCHEMA)
        self.assertTrue(res["ok"])
        self.assertEqual(res["verdict"], "PASS")
        self.assertFalse(res["in_place_c"])

    def test_valid_in_place_killed_c_f32(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(8, 4, 0, 4, 4, 4, 8, 4, True, True)
        self.assertTrue(res["ok"])
        self.assertTrue(res["in_place_c"])
        self.assertTrue(res["d_overlaps_c"])
        self.assertTrue(res["c_disjoint_from_ab"])

    def test_reject_d_overlaps_a(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(0, 4, 2, 4, 8, 4, 12, 4, True, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("D_OVERLAPS_A" in v for v in res["violations"]))

    def test_reject_d_overlaps_b(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(4, 4, 0, 4, 6, 4, 12, 4, True, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("D_OVERLAPS_B" in v for v in res["violations"]))

    def test_reject_d_overlaps_live_c(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(8, 4, 0, 4, 4, 4, 8, 4, False, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("D_OVERLAPS_LIVE_C" in v for v in res["violations"]))

    def test_reject_killed_c_overlapping_a(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(2, 4, 0, 4, 8, 4, 2, 4, True, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("C_NOT_DISJOINT_FROM_AB" in v for v in res["violations"]))

    def test_reject_partial_d_c_overlap(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(10, 4, 0, 4, 4, 4, 8, 4, True, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("PARTIAL_D_C_OVERLAP" in v for v in res["violations"]))

    def test_reject_odd_f32_alignment_and_count(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(1, 3, 4, 4, 8, 4, 12, 4, False, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("D_UNALIGNED_F32_PAIR" in v for v in res["violations"]))
        self.assertTrue(any("D_ODD_F32_COUNT" in v for v in res["violations"]))

    def test_reject_out_of_range_reg(self) -> None:
        res = mod.validate_agx_0x6f_regalloc(254, 4, 0, 4, 4, 4, 8, 4, False, True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("D_OUT_OF_RANGE" in v for v in res["violations"]))

    def test_reject_bool_negative_zero_overflow(self) -> None:
        with self.assertRaises(ValueError):
            mod.validate_agx_0x6f_regalloc(True, 2, 2, 2, 4, 2, 6, 2, False, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mod.validate_agx_0x6f_regalloc(-2, 2, 2, 2, 4, 2, 6, 2, False, False)
        with self.assertRaises(ValueError):
            mod.validate_agx_0x6f_regalloc(0, 0, 2, 2, 4, 2, 6, 2, False, False)
        with self.assertRaises(ValueError):
            mod.validate_agx_0x6f_regalloc(0, 10**400, 2, 2, 4, 2, 6, 2, False, False)
        with self.assertRaises(ValueError):
            mod.validate_agx_0x6f_regalloc(0, 2, 2, 2, 4, 2, 6, 2, 1, False)  # type: ignore[arg-type]


class TestTileAudit(unittest.TestCase):
    def test_valid_16warp_128x128_bk64_exact_32kib(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=128, bn=128, bk=64, wm=32, wn=32, num_warps=16,
            elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=False,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["total_shmem_bytes"], 32768)
        self.assertTrue(res["alias_stage_effective"])
        self.assertTrue(res["is_preferred_l_tile"])
        self.assertEqual(res["wgs_per_core_shmem"], 1)

    def test_valid_4warp_64x64_bk64_16kib_2wg(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=64, bn=64, bk=64, wm=32, wn=32, num_warps=4,
            elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=False,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["total_shmem_bytes"], 16384)
        self.assertEqual(res["wgs_per_core_shmem"], 2)

    def test_reject_spilling_4warp_wm64_wn64(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=128, bn=128, bk=32, wm=64, wn=64, num_warps=4,
            elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=False,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(any("SPILLING_4WARP_64X64_TILE" in v for v in res["violations"]))

    def test_reject_bf16_mul_mat_l_and_alias(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=128, bn=128, bk=32, wm=32, wn=32, num_warps=16,
            elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=True,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(any("BF16_MUL_MAT_L_FORBIDDEN" in v for v in res["violations"]))
        self.assertTrue(any("BF16_STAGE_ALIAS_FORBIDDEN" in v for v in res["violations"]))
        self.assertFalse(res["alias_stage_effective"])

    def test_reject_f32acc_bk64_and_over_32kib(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=128, bn=128, bk=64, wm=32, wn=32, num_warps=16,
            elem_bytes=2, is_f32_acc=True, alias_stage=False, has_lut=False, is_bf16=False,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["recommended_bk"], 32)
        self.assertGreater(res["total_shmem_bytes"], 32768)
        self.assertTrue(any("BK_CLAMP_REQUIRED" in v for v in res["violations"]))
        self.assertTrue(any("SHMEM_EXCEEDS_32KIB" in v for v in res["violations"]))

    def test_valid_f32acc_clamped_bk32(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=128, bn=128, bk=32, wm=32, wn=32, num_warps=16,
            elem_bytes=2, is_f32_acc=True, alias_stage=False, has_lut=False, is_bf16=False,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["total_shmem_bytes"], 20480)
        self.assertFalse(res["bk_clamped_required"])

    def test_reject_lut_bk64_requires_clamp(self) -> None:
        res = mod.audit_hk_tile_config(
            bm=128, bn=128, bk=64, wm=32, wn=32, num_warps=16,
            elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=True, is_bf16=False,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["recommended_bk"], 32)
        self.assertTrue(any("BK_CLAMP_REQUIRED" in v for v in res["violations"]))

    def test_reject_invalid_elem_bytes_and_bool_dim(self) -> None:
        with self.assertRaises(ValueError):
            mod.audit_hk_tile_config(
                128, 128, 32, 32, 32, 16, 3, False, True, False, False
            )
        with self.assertRaises(ValueError):
            mod.audit_hk_tile_config(
                True, 128, 32, 32, 32, 16, 2, False, True, False, False  # type: ignore[arg-type]
            )


class TestCTSGate(unittest.TestCase):
    def test_full_pass_ready_for_upstream_mr(self) -> None:
        res = mod.evaluate_upstream_cts_gate(
            _full_passing_cts(), {"files_touched": 13, "additions": 588, "deletions": 6}
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["ready_for_upstream_mr"])
        self.assertEqual(res["verdict"], "READY_FOR_UPSTREAM_MR")
        self.assertEqual(res["total_failed"], 0)
        self.assertEqual(res["spills_detected"], 0)

    def test_hold_on_missing_bucket(self) -> None:
        cts = _full_passing_cts()
        del cts["f32_f32"]
        res = mod.evaluate_upstream_cts_gate(cts, {"files_touched": 13})
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "HOLD_CTS_INCOMPLETE")
        self.assertEqual(res["missing_buckets"], ["f32_f32"])

    def test_hold_on_zero_passed_bucket(self) -> None:
        cts = _full_passing_cts()
        cts["khr_8x8x8"] = {"passed": 0, "failed": 0, "skipped": 5}
        res = mod.evaluate_upstream_cts_gate(cts, {"files_touched": 13})
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "HOLD_CTS_INCOMPLETE")
        self.assertEqual(res["incomplete_buckets"], ["khr_8x8x8"])

    def test_hold_on_cts_failure(self) -> None:
        cts = _full_passing_cts()
        cts["f16_f32"]["failed"] = 1
        res = mod.evaluate_upstream_cts_gate(cts, {"files_touched": 13})
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "HOLD_CTS_FAILURE")
        self.assertEqual(res["failed_buckets"], ["f16_f32"])

    def test_hold_on_spills_detected(self) -> None:
        cts = _full_passing_cts()
        cts["register_pressure_zero_spill"]["spills"] = 2
        res = mod.evaluate_upstream_cts_gate(cts, {"files_touched": 13})
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "HOLD_SPILLS_DETECTED")
        self.assertEqual(res["spills_detected"], 2)

    def test_reject_nan_and_bool_in_cts_stats(self) -> None:
        cts = _full_passing_cts()
        cts["f16_f16"]["passed"] = True  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            mod.evaluate_upstream_cts_gate(cts, {"files_touched": 13})
        cts_nan = _full_passing_cts()
        cts_nan["extra_metric"] = {"val": math.nan}  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            mod.evaluate_upstream_cts_gate(cts_nan, {"files_touched": 13})


class TestICDAudit(unittest.TestCase):
    def test_valid_isolated_prefix(self) -> None:
        manifest = {
            "file_format_version": "1.0.1",
            "ICD": {
                "library_path": "/opt/sandrune/mesa-hk-coopmat/lib/libvulkan_asahi.so",
                "api_version": "1.4.363",
            },
        }
        res = mod.audit_preview_icd_manifest(manifest, "/opt/sandrune/mesa-hk-coopmat")
        self.assertTrue(res["ok"])
        self.assertEqual(
            res["activation_env"]["VK_DRIVER_FILES"],
            "/opt/sandrune/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json",
        )
        self.assertEqual(res["activation_env"]["HK_ENABLE_COOPMAT"], "1")

    def test_reject_system_usr_and_lib_prefixes(self) -> None:
        manifest = {
            "file_format_version": "1.0.0",
            "ICD": {"library_path": "libvulkan_asahi.so", "api_version": "1.4.0"},
        }
        for bad_prefix in ("/", "//", "/share", "/opt", "/usr", "/usr/local", "/lib", "/lib64", "/bin", "/sbin"):
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(manifest, bad_prefix)

    def test_reject_traversal_and_control_chars(self) -> None:
        manifest_trav = {
            "file_format_version": "1.0.0",
            "ICD": {"library_path": "../lib/libvulkan_asahi.so", "api_version": "1.4.0"},
        }
        with self.assertRaises(ValueError):
            mod.audit_preview_icd_manifest(manifest_trav, "/opt/hk")
        with self.assertRaises(ValueError):
            mod.audit_preview_icd_manifest(manifest_trav, "/opt/hk/../usr")
        manifest_ctrl = {
            "file_format_version": "1.0.0",
            "ICD": {"library_path": "libvulkan_asahi.so\n", "api_version": "1.4.0"},
        }
        with self.assertRaises(ValueError):
            mod.audit_preview_icd_manifest(manifest_ctrl, "/opt/hk")

    def test_reject_symlink_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = Path(tmp) / "real-prefix"
            real_dir.mkdir()
            link_dir = Path(tmp) / "link-prefix"
            os.symlink(real_dir, link_dir)
            manifest = {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "libvulkan_asahi.so", "api_version": "1.4.0"},
            }
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(manifest, str(link_dir))

            sys_link = Path(tmp) / "to-usr"
            os.symlink("/usr", sys_link)
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(manifest, str(sys_link / "local" / "mesa"))

            abs_lib_manifest = {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": str(sys_link / "lib" / "libvulkan_asahi.so"), "api_version": "1.4.0"},
            }
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(abs_lib_manifest, str(sys_link))

            rel_lib_manifest = {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "sub/libvulkan_asahi.so", "api_version": "1.4.0"},
            }
            sub_link = real_dir / "sub"
            os.symlink("/usr/lib", sub_link)
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(rel_lib_manifest, str(real_dir))

            nested_under_link = link_dir / "nested" / "deep"
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(manifest, str(nested_under_link))


class TestPatchAndCLI(unittest.TestCase):
    def test_inspect_real_rfc_patch(self) -> None:
        if not RFC_PATCH_PATH.is_file():
            self.skipTest("RFC patch artifact not present")
        text = RFC_PATCH_PATH.read_text(encoding="utf-8")
        res = mod.inspect_rfc_patch_text(text)
        self.assertTrue(res["ok"])
        self.assertEqual(res["files_touched"], 13)
        self.assertGreater(res["additions"], 500)
        self.assertEqual(res["deletions"], 6)
        self.assertTrue(res["coverage"]["agx_register_allocate"])
        self.assertTrue(res["coverage"]["hk_physical_device"])
        self.assertTrue(res["coverage"]["HK_ENABLE_COOPMAT"])
        self.assertTrue(res["coverage"]["cmat_muladd_agx"])
        self.assertTrue(res["coverage"]["hk_nir_lower_cooperative_matrix"])
        self.assertTrue(res["coverage"]["agx_pack_0x6f"])
        self.assertTrue(res["coverage"]["try_kill_early_sources_guard"])

    def test_reject_nul_in_patch_text_and_nan_json(self) -> None:
        with self.assertRaises(ValueError):
            mod.inspect_rfc_patch_text("diff --git a/x b/x\x00")
        with self.assertRaises(ValueError):
            mod._strict_json_loads('{"x": NaN}')
        with self.assertRaises(ValueError):
            mod._strict_json_loads('{"x": Infinity}')
        with self.assertRaises(ValueError):
            mod._strict_json_loads('{"x": -Infinity}')
        with self.assertRaises(ValueError):
            mod._strict_json_loads('{"x": 1e9999}')
        with self.assertRaises(ValueError):
            mod._strict_json_loads('{"x": 1, "x": 2}')
        with self.assertRaises(ValueError):
            mod._strict_json_loads("[" * 5000 + "]" * 5000)

    def test_cli_json_roundtrips_and_exit2(self) -> None:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc = mod.main([
                "regalloc",
                "--d-reg", "8", "--d-count", "4",
                "--a-reg", "0", "--a-count", "4",
                "--b-reg", "4", "--b-count", "4",
                "--c-reg", "8", "--c-count", "4",
                "--c-killed", "--f32-acc", "--json",
            ])
        self.assertEqual(rc, 0)
        data = json.loads(buf_out.getvalue())
        self.assertEqual(data["schema"], mod.SCHEMA)
        self.assertTrue(data["in_place_c"])

        buf_out2 = io.StringIO()
        buf_err2 = io.StringIO()
        with contextlib.redirect_stdout(buf_out2), contextlib.redirect_stderr(buf_err2):
            rc2 = mod.main([
                "regalloc",
                "--d-reg", str(10**400), "--d-count", "2",
                "--a-reg", "0", "--a-count", "2",
                "--b-reg", "2", "--b-count", "2",
                "--c-reg", "4", "--c-count", "2",
                "--json",
            ])
        self.assertEqual(rc2, 2)
        self.assertTrue(buf_err2.getvalue().startswith("ERROR: "))
        self.assertEqual(len(buf_err2.getvalue().strip().splitlines()), 1)

    def test_cli_cts_icd_tile_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cts_file = Path(tmp) / "cts.json"
            cts_file.write_text(json.dumps(_full_passing_cts()), encoding="utf-8")
            icd_file = Path(tmp) / "icd.json"
            icd_file.write_text(
                json.dumps({
                    "file_format_version": "1.0.0",
                    "ICD": {"library_path": "libvulkan_asahi.so", "api_version": "1.4.363"},
                }),
                encoding="utf-8",
            )
            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text('{"f16_f16": {"passed": NaN, "failed": 0}}', encoding="utf-8")

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = mod.main([
                    "tile", "--bm", "128", "--bn", "128", "--bk", "64",
                    "--wm", "32", "--wn", "32", "--num-warps", "16",
                    "--alias-stage", "--json",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out.getvalue())["total_shmem_bytes"], 32768)

            out_icd = io.StringIO()
            with contextlib.redirect_stdout(out_icd):
                rc_icd = mod.main(["icd", "--manifest", str(icd_file), "--prefix", "/opt/hk", "--json"])
            self.assertEqual(rc_icd, 0)
            self.assertEqual(json.loads(out_icd.getvalue())["activation_env"]["HK_ENABLE_COOPMAT"], "1")

            err_root = io.StringIO()
            with contextlib.redirect_stderr(err_root):
                rc_root = mod.main(["icd", "--manifest", str(icd_file), "--prefix", "/", "--json"])
            self.assertEqual(rc_root, 2)
            self.assertTrue(err_root.getvalue().startswith("ERROR: "))

            err_bad = io.StringIO()
            with contextlib.redirect_stderr(err_bad):
                rc_bad = mod.main(["cts", "--cts-json", str(bad_json), "--patch", str(RFC_PATCH_PATH)])
            self.assertEqual(rc_bad, 2)
            self.assertTrue(err_bad.getvalue().startswith("ERROR: "))

            if RFC_PATCH_PATH.is_file():
                out_cts = io.StringIO()
                with contextlib.redirect_stdout(out_cts):
                    rc_cts = mod.main([
                        "cts", "--cts-json", str(cts_file),
                        "--patch", str(RFC_PATCH_PATH), "--json",
                    ])
                self.assertEqual(rc_cts, 0)
                self.assertEqual(json.loads(out_cts.getvalue())["verdict"], "READY_FOR_UPSTREAM_MR")


if __name__ == "__main__":
    unittest.main()
