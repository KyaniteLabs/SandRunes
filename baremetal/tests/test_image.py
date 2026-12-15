#!/usr/bin/env python3
"""Unit tests for baremetal/host/image.py and baremetal/host/compare.py."""

from __future__ import annotations

import base64
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HOST_DIR = _REPO_ROOT / "baremetal" / "host"
if str(_HOST_DIR) not in sys.path:
    sys.path.insert(0, str(_HOST_DIR))

import compare  # noqa: E402
import image  # noqa: E402


class TestCompareAndImage(unittest.TestCase):
    def _make_fake_ref(self, tmp: Path, model_sha_hex: str, logits_vec: list[float], gen_id: int) -> Path:
        sha_b = bytes.fromhex(model_sha_hex)
        vocab = len(logits_vec)
        buf = bytearray()
        buf.extend(b"SRRF")
        buf.extend(struct.pack("<I", 1))
        buf.extend(sha_b)
        buf.extend(struct.pack("<IIIII", 64, 1, 1, vocab, 1))
        buf.extend(struct.pack("<I", 1))
        buf.extend(struct.pack("<I", gen_id))
        buf.append(0)
        buf.extend(struct.pack("<II", 0, 1))
        buf.extend(struct.pack(f"<{vocab}f", *logits_vec))
        p = tmp / "ref.bin"
        p.write_bytes(bytes(buf))
        return p

    def _make_serial(self, tmp: Path, sha_hex: str, logits_vec: list[float], gen_id: int, gop_crc: int) -> Path:
        raw = struct.pack(f"<{len(logits_vec)}f", *logits_vec)
        b64 = base64.b64encode(raw).decode("ascii")
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        lines = [
            "UEFI firmware preamble line",
            "BM1 POST_EBS retries=0",
            "BM1 CPU_PATH path=AVX2_FMA feat=0x7",
            "BM1 MAP_OK cr3=0x100000 pat=0x7040600070406 wb=0 uc=3 wc=3 large_2m=1 guard_ok=1 nx_ok=1 wp_ok=1",
            f"BM1 MODEL_SHA sha={sha_hex} bytes=128",
            f"BM1 LOGITS 0 {len(logits_vec)} {b64} {crc:08x}",
            f'BM1 TOKEN 0 {gen_id} "x" eog=0',
            f"BM1 GOP_DIGEST x=0 y=0 w=128 h=16 crc={gop_crc:08x} sentinel=OK",
            "BM1 DONE steps=1 tokens=1",
        ]
        p = tmp / "serial.log"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    def test_compare_valid_and_corrupt_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sha_hex = "ab" * 32
            vec = [0.1, 0.2, 2.5, -0.4]
            gop_crc = compare.expected_gop_tile_crc()
            ref_p = self._make_fake_ref(tmp, sha_hex, vec, 2)
            ser_p = self._make_serial(tmp, sha_hex, vec, 2, gop_crc)

            res = compare.compare_run(ref_p, ser_p, expect_cpu_path="AVX2_FMA")
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(res["max_nmse"], 0.0)

            # Corrupt CRC32
            bad_crc_txt = ser_p.read_text(encoding="utf-8").replace(
                f"BM1 GOP_DIGEST x=0 y=0 w=128 h=16 crc={gop_crc:08x}",
                "BM1 GOP_DIGEST x=0 y=0 w=128 h=16 crc=00000000",
            )
            bad_ser = tmp / "bad.serial.log"
            bad_ser.write_text(bad_crc_txt, encoding="utf-8")
            with self.assertRaises(compare.CompareError):
                compare.compare_run(ref_p, bad_ser)

            # Corrupt LOGITS crc
            lines = ser_p.read_text(encoding="utf-8").splitlines()
            parts = lines[5].split(" ")
            parts[5] = "deadbeef"
            lines[5] = " ".join(parts)
            bad_ser.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(compare.CompareError):
                compare.compare_run(ref_p, bad_ser)

            # Truncated (missing DONE)
            bad_ser.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaises(compare.CompareError):
                compare.compare_run(ref_p, bad_ser)

            # Repeated record
            bad_ser.write_text("\n".join(lines + [lines[-1]]) + "\n", encoding="utf-8")
            with self.assertRaises(compare.CompareError):
                compare.compare_run(ref_p, bad_ser)

    def test_compare_rejects_nonfinite_reference_logits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sha_hex = "ab" * 32
            gop_crc = compare.expected_gop_tile_crc()
            ser_p = self._make_serial(tmp, sha_hex, [0.1, 0.2, 2.5, -0.4], 2, gop_crc)

            for bad_val in (float("nan"), float("-inf"), float("inf")):
                # Put non-finite value at non-winning index 0 while winning index 2 stays 2.5
                ref_p = self._make_fake_ref(tmp, sha_hex, [bad_val, 0.2, 2.5, -0.4], 2)
                with self.assertRaises(compare.CompareError):
                    compare.compare_run(ref_p, ser_p)

    def test_compare_rejects_out_of_order_and_missing_map_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sha_hex = "ab" * 32
            vec = [0.1, 0.2, 2.5, -0.4]
            gop_crc = compare.expected_gop_tile_crc()
            ref_p = self._make_fake_ref(tmp, sha_hex, vec, 2)
            ser_p = self._make_serial(tmp, sha_hex, vec, 2, gop_crc)
            orig_lines = ser_p.read_text(encoding="utf-8").splitlines()

            # 1. TOKEN before LOGITS
            swapped = orig_lines[:]
            swapped[5], swapped[6] = swapped[6], swapped[5]
            bad_ser = tmp / "tok_before_logits.log"
            bad_ser.write_text("\n".join(swapped) + "\n", encoding="utf-8")
            with self.assertRaises(compare.CompareError):
                compare.compare_run(ref_p, bad_ser)

            # 2. Mismatched TOKEN pos=999
            bad_pos = orig_lines[:]
            bad_pos[6] = 'BM1 TOKEN 999 2 "x" eog=0'
            bad_ser.write_text("\n".join(bad_pos) + "\n", encoding="utf-8")
            with self.assertRaises(compare.CompareError):
                compare.compare_run(ref_p, bad_ser)

            # 3. Missing mandatory MAP_OK fields
            for map_line in (
                "BM1 MAP_OK cr3=0x100000 pat=0x7040600070406 wb=0 uc=3 wc=3",
                "BM1 MAP_OK cr3=0x100000 pat=0x7040600070406 wb=0 uc=3 wc=3 large_2m=1 guard_ok=1 nx_ok=1",
                "BM1 MAP_OK cr3=0x100000 pat=0x7040600070406 wb=0 uc=3 wc=3 large_2m=1 guard_ok=1 nx_ok=0 wp_ok=1",
                "BM1 MAP_OK pat=0x7040600070406 wb=0 uc=3 wc=3 large_2m=1 guard_ok=1 nx_ok=1 wp_ok=1",
            ):
                bad_map = orig_lines[:]
                bad_map[3] = map_line
                bad_ser.write_text("\n".join(bad_map) + "\n", encoding="utf-8")
                with self.assertRaises(compare.CompareError):
                    compare.compare_run(ref_p, bad_ser)

    def _make_synthetic_gpt_pair(self, path: Path, mismatch_backup: bool) -> tuple[int, int]:
        total_sectors = 4096
        esp_end = 2048 + 100
        buf = bytearray(total_sectors * image.SECTOR_SIZE)
        buf[450] = 0xEE
        buf[510:512] = b"\x55\xaa"

        entries = bytearray(128 * 128)
        struct.pack_into("<QQ", entries, 32, image.ESP_START_LBA, esp_end)
        entries[56:80] = "SANDRUNE_ESP".encode("utf-16-le")

        b_entries = bytearray(entries)
        if mismatch_backup:
            b_entries[56:80] = "TAMPERED_ESP".encode("utf-16-le")

        def make_hdr(cur_lba: int, alt_lba: int, part_lba: int, ent: bytes) -> bytes:
            hdr = bytearray(512)
            hdr[0:8] = b"EFI PART"
            struct.pack_into("<II", hdr, 8, 0x00010000, 92)
            struct.pack_into("<QQQQ", hdr, 24, cur_lba, alt_lba, 34, total_sectors - 34)
            hdr[56:72] = b"\x11" * 16
            struct.pack_into("<QIII", hdr, 72, part_lba, 128, 128, zlib.crc32(ent) & 0xFFFFFFFF)
            struct.pack_into("<I", hdr, 16, zlib.crc32(hdr[:92]) & 0xFFFFFFFF)
            return bytes(hdr)

        p_hdr = make_hdr(1, total_sectors - 1, 2, entries)
        b_hdr = make_hdr(total_sectors - 1, 1, total_sectors - 33, b_entries)
        buf[512:1024] = p_hdr
        buf[2 * 512 : 2 * 512 + len(entries)] = entries
        buf[(total_sectors - 33) * 512 : (total_sectors - 33) * 512 + len(b_entries)] = b_entries
        buf[(total_sectors - 1) * 512 : total_sectors * 512] = b_hdr
        path.write_bytes(bytes(buf))
        return total_sectors, esp_end

    def test_verify_gpt_rejects_mismatched_backup_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ok_img = tmp / "ok.img"
            total_s, esp_end = self._make_synthetic_gpt_pair(ok_img, mismatch_backup=False)
            image._verify_gpt_copies(ok_img, total_s, esp_end)

            bad_img = tmp / "bad.img"
            self._make_synthetic_gpt_pair(bad_img, mismatch_backup=True)
            with self.assertRaises(image.ImageError):
                image._verify_gpt_copies(bad_img, total_s, esp_end)

    def test_validate_output_refuses_existing_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_img = Path(td) / "existing.img"
            out_img.write_bytes(b"existing-content")
            with self.assertRaises(image.ImageError):
                image._validate_output_path(out_img)
            self.assertEqual(out_img.read_bytes(), b"existing-content")

    def test_image_builder_if_tools_present(self) -> None:
        if any(shutil.which(t) is None for t in ("sgdisk", "mkfs.fat", "mmd", "mcopy", "mdir")):
            self.skipTest("FAT/GPT tools not installed on this host")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            efi = tmp / "BOOTX64.EFI"
            mod = tmp / "MODEL.GGUF"
            run = tmp / "RUN.BIN"
            efi.write_bytes(b"MZ" + b"\x00" * 1022)
            mod.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" * 64)
            run.write_bytes(b"SRBM" + b"\x01\x00\x00\x00" * 32)
            out_img = tmp / "esp.img"
            info = image.build_esp_image(efi, mod, run, out_img)
            self.assertEqual(info["bytes"], image.TINY_IMAGE_BYTES)
            self.assertEqual(info["esp_start_lba"], 2048)
            self.assertEqual(info["esp_end_lba"], 260095)

            # P2-8: Refuses to overwrite existing regular output file
            before = out_img.read_bytes()[:64]
            with self.assertRaises(image.ImageError):
                image.build_esp_image(efi, mod, run, out_img)
            self.assertEqual(out_img.read_bytes()[:64], before)


if __name__ == "__main__":
    unittest.main()
