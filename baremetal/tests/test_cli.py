#!/usr/bin/env python3
"""CLI regression tests for tools/sandrune/sandrune and baremetal/cli.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SANDRUNE_CLI = _REPO_ROOT / "tools" / "sandrune" / "sandrune"
if str(_REPO_ROOT / "baremetal") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "baremetal"))

import cli as bm_cli  # noqa: E402


class TestBaremetalCli(unittest.TestCase):
    def test_inspect_pe32plus_fails_closed_without_llvm_objdump(self) -> None:
        fake_readobj_out = (
            "Format: COFF-ARM64\n"
            "Subsystem: IMAGE_SUBSYSTEM_EFI_APPLICATION (0xA)\n"
            "  Section {\n"
            "    Name: .text\n"
            "    IMAGE_SCN_MEM_EXECUTE\n"
            "  }\n"
            "DIR64\n"
        )
        fake_cp = subprocess.CompletedProcess(args=["llvm-readobj"], returncode=0, stdout=fake_readobj_out, stderr="")

        def fake_which(name: str) -> str | None:
            if name == "llvm-readobj":
                return "/usr/bin/llvm-readobj"
            if name == "llvm-objdump":
                return None
            return None

        with mock.patch.object(bm_cli.shutil, "which", side_effect=fake_which), \
             mock.patch.object(bm_cli, "_run_checked", return_value=fake_cp):
            with self.assertRaises(SystemExit) as cm:
                bm_cli._inspect_pe32plus(Path("/tmp/BOOTAA64.EFI"), arch="aarch64", ci_mode=False)
            self.assertIn("llvm-objdump", str(cm.exception))

    def test_inspect_pe32plus_arm64_psci_audit(self) -> None:
        fake_readobj_out = (
            "Format: COFF-ARM64\n"
            "Subsystem: IMAGE_SUBSYSTEM_EFI_APPLICATION (0xA)\n"
            "  Section {\n"
            "    Name: .text\n"
            "    IMAGE_SCN_MEM_EXECUTE\n"
            "  }\n"
            "DIR64\n"
        )
        valid_disasm = (
            "14000c00c: d2800060  mov x0, #0x3\n"
            "14000c010: f2b88000  movk x0, #0xc400, lsl #16\n"
            "14000c014: d4000002  hvc #0\n"
            "14000c028: d2800060  mov x0, #0x3\n"
            "14000c02c: f2b88000  movk x0, #0xc400, lsl #16\n"
            "14000c030: d4000003  smc #0\n"
        )
        bad_system_off = (
            "14000f8c4: 52800100  mov w0, #0x8\n"
            "14000f8c8: 72b08000  movk w0, #0x8400, lsl #16\n"
            "14000f8cc: d4000002  hvc #0\n"
        )
        bad_stray_hvc = "14000c100: d4000002  hvc #0\n"

        def make_run(disasm: str):
            def _fake(cmd: list[str], **_kw):
                if "--file-headers" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, fake_readobj_out, "")
                return subprocess.CompletedProcess(cmd, 0, disasm, "")
            return _fake

        with mock.patch.object(bm_cli.shutil, "which", return_value="/usr/bin/tool"):
            with mock.patch.object(bm_cli, "_run_checked", side_effect=make_run(valid_disasm)):
                res = bm_cli._inspect_pe32plus(Path("/tmp/BOOTAA64.EFI"), arch="aarch64", ci_mode=False)
                self.assertTrue(res["pe_ok"])

            with mock.patch.object(bm_cli, "_run_checked", side_effect=make_run(bad_system_off)):
                with self.assertRaises(SystemExit):
                    bm_cli._inspect_pe32plus(Path("/tmp/BOOTAA64.EFI"), arch="aarch64", ci_mode=False)

            with mock.patch.object(bm_cli, "_run_checked", side_effect=make_run(bad_stray_hvc)):
                with self.assertRaises(SystemExit):
                    bm_cli._inspect_pe32plus(Path("/tmp/BOOTAA64.EFI"), arch="aarch64", ci_mode=False)

    def test_steamdeck_target_rejects_aarch64(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "build",
                    "--target", "steamdeck", "--arch", "aarch64", "--out", td,
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("x86_64", bad.stderr + bad.stdout)

    def test_oversized_model_rejected_before_build(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            big_model = Path(td) / "oversize.gguf"
            with big_model.open("wb") as f:
                f.truncate(513 * 1024 * 1024)
            out_dir = Path(td) / "out"
            out_dir.mkdir()

            for sub_args in (
                ["baremetal", "build", "--target", "steamdeck", "--model", str(big_model), "--out", str(out_dir)],
                ["baremetal", "image", "--model", str(big_model), "--out", str(out_dir)],
            ):
                res = subprocess.run(
                    [sys.executable, str(_SANDRUNE_CLI), *sub_args],
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("512 MiB", res.stderr + res.stdout)

    def test_existing_cli_help_preserved(self) -> None:
        res = subprocess.run([sys.executable, str(_SANDRUNE_CLI), "--help"], text=True, capture_output=True)
        self.assertEqual(res.returncode, 0)
        for sub in ("doctor", "models", "advise", "bench", "prof", "serve", "preload", "baremetal"):
            self.assertIn(sub, res.stdout)

    def test_baremetal_help_and_validation(self) -> None:
        res = subprocess.run([sys.executable, str(_SANDRUNE_CLI), "baremetal", "--help"], text=True, capture_output=True)
        self.assertEqual(res.returncode, 0)
        for cmd in ("doctor", "build", "image", "test", "pack-fw"):
            self.assertIn(cmd, res.stdout)

        # Control character rejection
        bad = subprocess.run(
            [sys.executable, str(_SANDRUNE_CLI), "baremetal", "build", "--out", "/tmp/bad\npath"],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(bad.returncode, 0)

        # Missing input file rejection
        with tempfile.TemporaryDirectory() as td:
            miss = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "image",
                    "--model", str(Path(td) / "nonexistent.gguf"),
                    "--out", td,
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(miss.returncode, 0)

    def test_baremetal_pack_fw_roundtrip_and_negative(self) -> None:
        import hashlib
        import json
        import struct

        def fake_amd_ucode(total_len: int, ucode_ver: int) -> bytes:
            hdr_size = 64
            ucode_off = 64
            ucode_sz = total_len - ucode_off
            hdr = struct.pack(
                "<IIHHHHIIII",
                total_len, hdr_size, 2, 0, 10, 3, ucode_ver, ucode_sz, ucode_off, 0,
            )
            return hdr + b"\x00" * (hdr_size - len(hdr)) + (b"\x5a" * ucode_sz)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            toc = d / "vangogh_toc.bin"
            rlc = d / "vangogh_rlc.bin"
            mec = d / "vangogh_mec.bin"
            asd = d / "vangogh_asd.bin"
            toc.write_bytes(b"\x11" * 128)
            asd.write_bytes(b"\x22" * 128)
            rlc.write_bytes(fake_amd_ucode(192, 0x105))
            mec.write_bytes(fake_amd_ucode(192, 0x37))
            out_bin = d / "GPU.BIN"

            res = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "pack-fw",
                    "--toc", str(toc), "--rlc", str(rlc), "--mec", str(mec),
                    "--asd", str(asd), "--out", str(out_bin),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            receipt = json.loads(res.stdout)
            self.assertEqual(receipt["format"], "SRFW-v2")
            self.assertEqual(len(receipt["components"]), 4)
            raw = out_bin.read_bytes()
            self.assertEqual(len(raw), receipt["total_bytes"])
            magic, ver, ven, dev, psz = struct.unpack_from("<IIHHI", raw, 0)
            self.assertEqual((magic, ver, ven, dev), (0x57465253, 2, 0x1002, 0x163F))
            self.assertEqual(psz, len(raw) - 48)
            self.assertEqual(hashlib.sha256(raw[48:]).hexdigest(), raw[16:48].hex())

            # Negative: corrupt AMD ucode header rejected
            bad_rlc = d / "bad_rlc.bin"
            bad_rlc.write_bytes(b"\x00" * 64)
            bad = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "pack-fw",
                    "--toc", str(toc), "--rlc", str(bad_rlc), "--mec", str(mec),
                    "--out", str(d / "BAD.BIN"),
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((d / "BAD.BIN").exists())

    def test_baremetal_pack_fw_from_dir_and_zstd(self) -> None:
        import json
        import shutil
        import struct

        def fake_amd_ucode(total_len: int, ucode_ver: int) -> bytes:
            hdr_size = 64
            ucode_off = 64
            ucode_sz = total_len - ucode_off
            hdr = struct.pack(
                "<IIHHHHIIII",
                total_len, hdr_size, 1, 0, 10, 3, ucode_ver, ucode_sz, ucode_off, 0,
            )
            return hdr + b"\x00" * (hdr_size - len(hdr)) + (b"\x3c" * ucode_sz)

        zstd_bin = shutil.which("zstd")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fw_dir = d / "amdgpu"
            fw_dir.mkdir()
            blobs = {
                "vangogh_toc.bin": fake_amd_ucode(192, 0x1),
                "vangogh_asd.bin": fake_amd_ucode(256, 0x21000119),
                "vangogh_rlc.bin": fake_amd_ucode(256, 0x64),
                "vangogh_mec.bin": fake_amd_ucode(256, 0x86),
                "vangogh_sdma.bin": fake_amd_ucode(256, 0x46),
            }
            for name, content in blobs.items():
                p = fw_dir / name
                p.write_bytes(content)
                if zstd_bin:
                    subprocess.run([zstd_bin, "-q", "--rm", str(p)], check=True)
            # SteamOS ships vangogh_mec2.bin[.zst] as an in-directory relative symlink to vangogh_mec
            mec_name = "vangogh_mec.bin.zst" if zstd_bin else "vangogh_mec.bin"
            mec2_name = "vangogh_mec2.bin.zst" if zstd_bin else "vangogh_mec2.bin"
            (fw_dir / mec2_name).symlink_to(mec_name)

            out_bin = d / "GPU_FROM_DIR.BIN"
            res = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "pack-fw",
                    "--from-dir", str(fw_dir),
                    "--out", str(out_bin),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            receipt = json.loads(res.stdout)
            self.assertEqual(len(receipt["components"]), 6)
            toc_entry = next(c for c in receipt["components"] if c["label"] == "PSP_TOC")
            self.assertEqual(toc_entry["ucode_offset"], 64)
            self.assertEqual(toc_entry["ucode_version"], 1)

            # Negative: symlink escaping --from-dir must be rejected
            outside = d / "escape.bin"
            outside.write_bytes(fake_amd_ucode(256, 0x99))
            (fw_dir / mec2_name).unlink()
            (fw_dir / mec2_name).symlink_to(outside)
            esc = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "pack-fw",
                    "--from-dir", str(fw_dir),
                    "--out", str(d / "ESCAPE.BIN"),
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(esc.returncode, 0)
            self.assertFalse((d / "ESCAPE.BIN").exists())


if __name__ == "__main__":
    unittest.main()
