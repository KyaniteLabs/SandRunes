#!/usr/bin/env python3
"""Unit tests for tools/sandrune/hk_coopmat_readiness.py (TP-06)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
from tools.sandrune import hk_coopmat_readiness as mod  # noqa: E402

RFC_PATCH_PATH = _ts.REPO_ROOT / "docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch"


def _full_passing_cts() -> dict[str, dict[str, int]]:
    return {
        "f16_f16": {"passed": 120, "failed": 0, "skipped": 0},
        "f16_f32": {"passed": 120, "failed": 0, "skipped": 0},
        "f32_f32": {"passed": 96, "failed": 0, "skipped": 0},
        "khr_8x8x8": {"passed": 64, "failed": 0, "skipped": 0},
        "khr_16x16x16": {"passed": 64, "failed": 0, "skipped": 0},
        "register_pressure_zero_spill": {"passed": 12, "failed": 0, "spills": 0},
    }


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mod.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestRegallocAndTiles(unittest.TestCase):
    def test_regalloc_valid_and_violations(self) -> None:
        r_ok = mod.validate_agx_0x6f_regalloc(0, 2, 2, 2, 4, 2, 6, 2, False, False)
        self.assertEqual((r_ok["schema"], r_ok["ok"], r_ok["verdict"], r_ok["in_place_c"]), (mod.SCHEMA, True, "PASS", False))
        r_ip = mod.validate_agx_0x6f_regalloc(8, 4, 0, 4, 4, 4, 8, 4, True, True)
        self.assertTrue(r_ip["ok"] and r_ip["in_place_c"] and r_ip["d_overlaps_c"] and r_ip["c_disjoint_from_ab"])

        cases = (
            ((0, 4, 2, 4, 8, 4, 12, 4, True, True), ("D_OVERLAPS_A",)),
            ((4, 4, 0, 4, 6, 4, 12, 4, True, True), ("D_OVERLAPS_B",)),
            ((8, 4, 0, 4, 4, 4, 8, 4, False, True), ("D_OVERLAPS_LIVE_C",)),
            ((2, 4, 0, 4, 8, 4, 2, 4, True, True), ("C_NOT_DISJOINT_FROM_AB",)),
            ((10, 4, 0, 4, 4, 4, 8, 4, True, True), ("PARTIAL_D_C_OVERLAP",)),
            ((1, 3, 4, 4, 8, 4, 12, 4, False, True), ("D_UNALIGNED_F32_PAIR", "D_ODD_F32_COUNT")),
            ((254, 4, 0, 4, 4, 4, 8, 4, False, True), ("D_OUT_OF_RANGE",)),
        )
        for args, tokens in cases:
            with self.subTest(tokens=tokens):
                res = mod.validate_agx_0x6f_regalloc(*args)
                self.assertFalse(res["ok"])
                for tok in tokens:
                    self.assertTrue(any(tok in v for v in res["violations"]), res["violations"])

        for bad in ((True, 2, 2, 2, 4, 2, 6, 2, False, False), (-2, 2, 2, 2, 4, 2, 6, 2, False, False),
                    (0, 0, 2, 2, 4, 2, 6, 2, False, False), (0, 10**400, 2, 2, 4, 2, 6, 2, False, False),
                    (0, 2, 2, 2, 4, 2, 6, 2, 1, False)):
            with self.subTest(bad=repr(bad)[:40]), self.assertRaises(ValueError):
                mod.validate_agx_0x6f_regalloc(*bad)  # type: ignore[arg-type]

    def test_tile_audit_matrix(self) -> None:
        t16 = mod.audit_hk_tile_config(bm=128, bn=128, bk=64, wm=32, wn=32, num_warps=16, elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=False)
        self.assertEqual((t16["ok"], t16["total_shmem_bytes"], t16["alias_stage_effective"], t16["is_preferred_l_tile"], t16["wgs_per_core_shmem"]), (True, 32768, True, True, 1))
        t4 = mod.audit_hk_tile_config(bm=64, bn=64, bk=64, wm=32, wn=32, num_warps=4, elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=False)
        self.assertEqual((t4["ok"], t4["total_shmem_bytes"], t4["wgs_per_core_shmem"]), (True, 16384, 2))
        tf32_ok = mod.audit_hk_tile_config(bm=128, bn=128, bk=32, wm=32, wn=32, num_warps=16, elem_bytes=2, is_f32_acc=True, alias_stage=False, has_lut=False, is_bf16=False)
        self.assertEqual((tf32_ok["ok"], tf32_ok["total_shmem_bytes"], tf32_ok["bk_clamped_required"]), (True, 20480, False))

        bad_tiles = (
            (dict(bm=128, bn=128, bk=32, wm=64, wn=64, num_warps=4, elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=False), ("SPILLING_4WARP_64X64_TILE",), None),
            (dict(bm=128, bn=128, bk=32, wm=32, wn=32, num_warps=16, elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=False, is_bf16=True), ("BF16_MUL_MAT_L_FORBIDDEN", "BF16_STAGE_ALIAS_FORBIDDEN"), None),
            (dict(bm=128, bn=128, bk=64, wm=32, wn=32, num_warps=16, elem_bytes=2, is_f32_acc=True, alias_stage=False, has_lut=False, is_bf16=False), ("BK_CLAMP_REQUIRED", "SHMEM_EXCEEDS_32KIB"), 32),
            (dict(bm=128, bn=128, bk=64, wm=32, wn=32, num_warps=16, elem_bytes=2, is_f32_acc=False, alias_stage=True, has_lut=True, is_bf16=False), ("BK_CLAMP_REQUIRED",), 32),
        )
        for kw, toks, rec_bk in bad_tiles:
            with self.subTest(toks=toks):
                res = mod.audit_hk_tile_config(**kw)
                self.assertFalse(res["ok"])
                for tok in toks:
                    self.assertTrue(any(tok in v for v in res["violations"]), res["violations"])
                if rec_bk is not None:
                    self.assertEqual(res["recommended_bk"], rec_bk)
                if kw["is_bf16"]:
                    self.assertFalse(res["alias_stage_effective"])
                if kw["is_f32_acc"]:
                    self.assertGreater(res["total_shmem_bytes"], 32768)

        for args in ((128, 128, 32, 32, 32, 16, 3, False, True, False, False), (True, 128, 32, 32, 32, 16, 2, False, True, False, False)):
            with self.assertRaises(ValueError):
                mod.audit_hk_tile_config(*args)  # type: ignore[arg-type]


class TestCTSICDAndCLI(unittest.TestCase):
    def test_cts_gate_matrix(self) -> None:
        ok = mod.evaluate_upstream_cts_gate(_full_passing_cts(), {"files_touched": 13, "additions": 588, "deletions": 6})
        self.assertEqual((ok["ok"], ok["ready_for_upstream_mr"], ok["verdict"], ok["total_failed"], ok["spills_detected"]), (True, True, "READY_FOR_UPSTREAM_MR", 0, 0))

        c_miss = _full_passing_cts()
        del c_miss["f32_f32"]
        c_zero = _full_passing_cts()
        c_zero["khr_8x8x8"] = {"passed": 0, "failed": 0, "skipped": 5}
        c_fail = _full_passing_cts()
        c_fail["f16_f32"]["failed"] = 1
        c_sp = _full_passing_cts()
        c_sp["register_pressure_zero_spill"]["spills"] = 2
        for cts, verdict, key, val in (
            (c_miss, "HOLD_CTS_INCOMPLETE", "missing_buckets", ["f32_f32"]),
            (c_zero, "HOLD_CTS_INCOMPLETE", "incomplete_buckets", ["khr_8x8x8"]),
            (c_fail, "HOLD_CTS_FAILURE", "failed_buckets", ["f16_f32"]),
            (c_sp, "HOLD_SPILLS_DETECTED", "spills_detected", 2),
        ):
            with self.subTest(verdict=verdict):
                res = mod.evaluate_upstream_cts_gate(cts, {"files_touched": 13})
                self.assertEqual((res["ok"], res["verdict"], res[key]), (False, verdict, val))

        c_bool, c_nan = _full_passing_cts(), _full_passing_cts()
        c_bool["f16_f16"]["passed"] = True  # type: ignore[assignment]
        c_nan["extra_metric"] = {"val": math.nan}  # type: ignore[assignment]
        for bad in (c_bool, c_nan):
            with self.assertRaises(ValueError):
                mod.evaluate_upstream_cts_gate(bad, {"files_touched": 13})

    def test_icd_audit_and_symlink_guards(self) -> None:
        m_ok = {"file_format_version": "1.0.1", "ICD": {"library_path": "/opt/sandrune/mesa-hk-coopmat/lib/libvulkan_asahi.so", "api_version": "1.4.363"}}
        res = mod.audit_preview_icd_manifest(m_ok, "/opt/sandrune/mesa-hk-coopmat")
        self.assertEqual((res["ok"], res["activation_env"]["VK_DRIVER_FILES"], res["activation_env"]["HK_ENABLE_COOPMAT"]),
                         (True, "/opt/sandrune/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json", "1"))

        base_m = {"file_format_version": "1.0.0", "ICD": {"library_path": "libvulkan_asahi.so", "api_version": "1.4.0"}}
        for bad_prefix in ("/", "//", "/share", "/opt", "/usr", "/usr/local", "/lib", "/lib64", "/bin", "/sbin"):
            with self.subTest(prefix=bad_prefix), self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(base_m, bad_prefix)
        for manifest, prefix in (
            ({"file_format_version": "1.0.0", "ICD": {"library_path": "../lib/libvulkan_asahi.so", "api_version": "1.4.0"}}, "/opt/hk"),
            ({"file_format_version": "1.0.0", "ICD": {"library_path": "../lib/libvulkan_asahi.so", "api_version": "1.4.0"}}, "/opt/hk/../usr"),
            ({"file_format_version": "1.0.0", "ICD": {"library_path": "libvulkan_asahi.so\n", "api_version": "1.4.0"}}, "/opt/hk"),
        ):
            with self.assertRaises(ValueError):
                mod.audit_preview_icd_manifest(manifest, prefix)

        with tempfile.TemporaryDirectory() as tmp:
            real_dir, link_dir, sys_link = Path(tmp) / "real-prefix", Path(tmp) / "link-prefix", Path(tmp) / "to-usr"
            real_dir.mkdir()
            os.symlink(real_dir, link_dir)
            os.symlink("/usr", sys_link)
            os.symlink("/usr/lib", real_dir / "sub")
            for m, p in (
                (base_m, str(link_dir)),
                (base_m, str(sys_link / "local" / "mesa")),
                ({"file_format_version": "1.0.0", "ICD": {"library_path": str(sys_link / "lib" / "libvulkan_asahi.so"), "api_version": "1.4.0"}}, str(sys_link)),
                ({"file_format_version": "1.0.0", "ICD": {"library_path": "sub/libvulkan_asahi.so", "api_version": "1.4.0"}}, str(real_dir)),
                (base_m, str(link_dir / "nested" / "deep")),
            ):
                with self.subTest(prefix=p), self.assertRaises(ValueError):
                    mod.audit_preview_icd_manifest(m, p)

    def test_patch_strict_json_and_cli(self) -> None:
        with self.assertRaises(ValueError):
            mod.inspect_rfc_patch_text("diff --git a/x b/x\x00")
        for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e9999}', '{"x": 1, "x": 2}', "[" * 5000 + "]" * 5000):
            with self.subTest(raw=raw[:20]), self.assertRaises(ValueError):
                mod._strict_json_loads(raw)

        rc, out, _ = _run_main(["regalloc", "--d-reg", "8", "--d-count", "4", "--a-reg", "0", "--a-count", "4", "--b-reg", "4", "--b-count", "4", "--c-reg", "8", "--c-count", "4", "--c-killed", "--f32-acc", "--json"])
        self.assertEqual((rc, json.loads(out)["schema"], json.loads(out)["in_place_c"]), (0, mod.SCHEMA, True))
        rc2, _, err2 = _run_main(["regalloc", "--d-reg", str(10**400), "--d-count", "2", "--a-reg", "0", "--a-count", "2", "--b-reg", "2", "--b-count", "2", "--c-reg", "4", "--c-count", "2", "--json"])
        self.assertEqual((rc2, err2.startswith("ERROR: "), len(err2.strip().splitlines())), (2, True, 1))

        with tempfile.TemporaryDirectory() as tmp:
            cts_f, icd_f, bad_f = Path(tmp) / "cts.json", Path(tmp) / "icd.json", Path(tmp) / "bad.json"
            cts_f.write_text(json.dumps(_full_passing_cts()), encoding="utf-8")
            icd_f.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": "libvulkan_asahi.so", "api_version": "1.4.363"}}), encoding="utf-8")
            bad_f.write_text('{"f16_f16": {"passed": NaN, "failed": 0}}', encoding="utf-8")

            rt, ot, _ = _run_main(["tile", "--bm", "128", "--bn", "128", "--bk", "64", "--wm", "32", "--wn", "32", "--num-warps", "16", "--alias-stage", "--json"])
            self.assertEqual((rt, json.loads(ot)["total_shmem_bytes"]), (0, 32768))
            ri, oi, _ = _run_main(["icd", "--manifest", str(icd_f), "--prefix", "/opt/hk", "--json"])
            self.assertEqual((ri, json.loads(oi)["activation_env"]["HK_ENABLE_COOPMAT"]), (0, "1"))
            for argv in (["icd", "--manifest", str(icd_f), "--prefix", "/", "--json"], ["cts", "--cts-json", str(bad_f), "--patch", str(RFC_PATCH_PATH)]):
                rb, _, eb = _run_main(argv)
                self.assertEqual((rb, eb.startswith("ERROR: ")), (2, True))

            if RFC_PATCH_PATH.is_file():
                rp = mod.inspect_rfc_patch_text(RFC_PATCH_PATH.read_text(encoding="utf-8"))
                self.assertTrue(rp["ok"] and rp["files_touched"] == 13 and rp["additions"] > 500 and rp["deletions"] == 6)
                for key in ("agx_register_allocate", "hk_physical_device", "HK_ENABLE_COOPMAT", "cmat_muladd_agx", "hk_nir_lower_cooperative_matrix", "agx_pack_0x6f", "try_kill_early_sources_guard"):
                    self.assertTrue(rp["coverage"][key], key)
                rcs, ocs, _ = _run_main(["cts", "--cts-json", str(cts_f), "--patch", str(RFC_PATCH_PATH), "--json"])
                self.assertEqual((rcs, json.loads(ocs)["verdict"]), (0, "READY_FOR_UPSTREAM_MR"))
            else:
                self.skipTest("RFC patch artifact not present")


if __name__ == "__main__":
    unittest.main()
