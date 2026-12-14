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
            "BM1 MAP_OK cr3=0x100000 pat=0x7040600070406 wb=0 uc=3 wc=3",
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


if __name__ == "__main__":
    unittest.main()
