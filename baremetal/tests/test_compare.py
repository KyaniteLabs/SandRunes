#!/usr/bin/env python3
"""Unit tests for strict BM1 serial parsing in baremetal/host/compare.py."""

from __future__ import annotations

import base64
import struct
import sys
import unittest
import zlib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HOST_DIR = _REPO_ROOT / "baremetal" / "host"
if str(_HOST_DIR) not in sys.path:
    sys.path.insert(0, str(_HOST_DIR))

import compare  # noqa: E402


def _build_serial_lines(
    *,
    cores: int = 1,
    rows: str | None = None,
    cycles: str = "12345",
    logits_pos: str = "0",
    logits_vocab: str | None = None,
    token_pos: str = "0",
    token_id: str = "2",
    done_steps: str = "1",
    done_tokens: str = "1",
    smp_ok_cores: str | None = None,
    stats_cores: str | None = None,
) -> list[str]:
    vec = [0.1, 0.2, 2.5, -0.4]
    raw = struct.pack(f"<{len(vec)}f", *vec)
    b64 = base64.b64encode(raw).decode("ascii")
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    gop_crc = compare.expected_gop_tile_crc()
    sha_hex = "ab" * 32
    rows_s = rows if rows is not None else ",".join(["64"] * cores)
    ok_cores_s = smp_ok_cores if smp_ok_cores is not None else str(cores)
    st_cores_s = stats_cores if stats_cores is not None else str(cores)
    vocab_s = logits_vocab if logits_vocab is not None else str(len(vec))
    return [
        "BM1 POST_EBS retries=0",
        "BM1 CPU_PATH path=AVX2_FMA feat=0x7",
        "BM1 MAP_OK cr3=0x100000 pat=0x7040100070406 wb=0 uc=3 wc=4 large_2m=1 guard_ok=1 nx_ok=1 wp_ok=1",
        f"BM1 SMP_OK cores={ok_cores_s} pat_ok=1",
        f"BM1 MODEL_SHA sha={sha_hex} bytes=128",
        f"BM1 LOGITS {logits_pos} {vocab_s} {b64} {crc:08x}",
        f'BM1 TOKEN {token_pos} {token_id} "x" eog=0',
        f"BM1 SMP_STATS cores={st_cores_s} cycles={cycles} rows={rows_s}",
        f"BM1 GOP_DIGEST x=0 y=0 w=128 h=16 crc={gop_crc:08x} sentinel=OK",
        f"BM1 DONE steps={done_steps} tokens={done_tokens}",
    ]


class TestCompareStrictParsing(unittest.TestCase):
    def test_valid_1core_and_4core_parse(self) -> None:
        g1 = compare.parse_bm1_serial("\n".join(_build_serial_lines(cores=1, rows="64")) + "\n")
        self.assertEqual(g1["smp_cores"], 1)
        self.assertEqual(g1["smp_rows"], [64])
        self.assertEqual(g1["done_steps"], 1)
        self.assertEqual(g1["done_tokens"], 1)

        g4 = compare.parse_bm1_serial("\n".join(_build_serial_lines(cores=4, rows="16,16,16,16")) + "\n")
        self.assertEqual(g4["smp_cores"], 4)
        self.assertEqual(g4["smp_rows"], [16, 16, 16, 16])

    def test_rejects_reordered_smp_stats_before_logits_or_token(self) -> None:
        base = _build_serial_lines(cores=2, rows="32,32")

        # SMP_STATS placed before LOGITS and TOKEN
        reordered_before_logits = [
            base[0], base[1], base[2], base[3], base[4],
            base[7],  # BM1 SMP_STATS
            base[5],  # BM1 LOGITS
            base[6],  # BM1 TOKEN
            base[8], base[9],
        ]
        with self.assertRaises(compare.CompareError):
            compare.parse_bm1_serial("\n".join(reordered_before_logits) + "\n")

        # SMP_STATS placed between LOGITS and TOKEN
        reordered_before_token = [
            base[0], base[1], base[2], base[3], base[4],
            base[5],  # BM1 LOGITS
            base[7],  # BM1 SMP_STATS
            base[6],  # BM1 TOKEN
            base[8], base[9],
        ]
        with self.assertRaises(compare.CompareError):
            compare.parse_bm1_serial("\n".join(reordered_before_token) + "\n")

    def test_rejects_empty_comma_segments_in_rows(self) -> None:
        for cores, bad_rows in (
            (2, "16,,16"),
            (2, ",16,16"),
            (2, "16,16,"),
            (1, ","),
            (1, ""),
            (3, "16,,16,16"),
        ):
            lines = _build_serial_lines(cores=cores, rows=bad_rows)
            with self.subTest(cores=cores, rows=bad_rows):
                with self.assertRaises(compare.CompareError):
                    compare.parse_bm1_serial("\n".join(lines) + "\n")

    def test_rejects_non_unsigned_decimal_integers_with_compare_error(self) -> None:
        bad_cases = [
            {"smp_ok_cores": "abc"},
            {"smp_ok_cores": "-1"},
            {"smp_ok_cores": "+1"},
            {"stats_cores": "1x"},
            {"cycles": "12.34"},
            {"cycles": "-5"},
            {"rows": "16,foo", "cores": 2},
            {"rows": "+64", "cores": 1},
            {"logits_pos": "0x0"},
            {"logits_vocab": "-4"},
            {"token_pos": "bad"},
            {"token_id": "+2"},
            {"done_steps": "nan"},
            {"done_tokens": "-1"},
        ]
        for kwargs in bad_cases:
            lines = _build_serial_lines(**kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(compare.CompareError):
                    compare.parse_bm1_serial("\n".join(lines) + "\n")

    def test_rejects_zero_rows_for_both_1core_and_ncore_when_logits_present(self) -> None:
        for cores, bad_rows in (
            (1, "0"),
            (2, "64,0"),
            (2, "0,64"),
            (4, "16,0,16,16"),
        ):
            lines = _build_serial_lines(cores=cores, rows=bad_rows)
            with self.subTest(cores=cores, rows=bad_rows):
                with self.assertRaises(compare.CompareError):
                    compare.parse_bm1_serial("\n".join(lines) + "\n")

    def test_pci_ok_record_parsing_and_rejection(self) -> None:
        base = _build_serial_lines(cores=4, rows="16,16,16,16")
        with_pci = (
            base[:4]
            + ["BM1 PCI_OK ecam=0xb0000000 devs=7 gpus=0 gpu=NONE backend=SMP_CPU reason=no_gpu"]
            + base[4:]
        )
        parsed = compare.parse_bm1_serial("\n".join(with_pci) + "\n")
        self.assertIsNotNone(parsed["pci_ok"])
        self.assertEqual(parsed["pci_devs"], 7)
        self.assertEqual(parsed["pci_gpus"], 0)

        bad_pci = (
            base[:4]
            + ["BM1 PCI_OK ecam=not_hex devs=7 gpus=0 gpu=NONE backend=SMP_CPU reason=no_gpu"]
            + base[4:]
        )
        with self.assertRaises(compare.CompareError):
            compare.parse_bm1_serial("\n".join(bad_pci) + "\n")


if __name__ == "__main__":
    unittest.main()
