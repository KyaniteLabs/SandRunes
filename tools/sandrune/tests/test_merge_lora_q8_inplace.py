#!/usr/bin/env python3
"""Unit tests for zero-bloat in-place Q8_0 LoRA merger (merge_lora_q8_inplace.py)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_HAS_YAML = importlib.util.find_spec("yaml") is not None

THIS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = THIS_DIR.parents[1]
GGUF_PY = str(REPO_ROOT / "gguf-py")
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if GGUF_PY not in sys.path:
    sys.path.insert(0, GGUF_PY)


@unittest.skipIf(np is None or not _HAS_YAML, "numpy and pyyaml are required for merge_lora_q8_inplace tests")
class TestMergeLoraQ8Inplace(unittest.TestCase):
    def test_self_test_round_trip(self) -> None:
        from tools.sandrune.lab import merge_lora_q8_inplace as ml

        res = ml.run_self_test()
        self.assertLess(res["max_err"], 1e-3)
        self.assertLess(res["rms_err"], 1e-3)

    def test_synthetic_gguf_atomic_merge_preserves_size_and_matches_delta(self) -> None:
        import gguf
        from tools.sandrune.lab import merge_lora_q8_inplace as ml

        rng = np.random.default_rng(7)
        ne1, ne0, rank = 64, 64, 4
        alpha = 8.0
        scale = alpha / float(rank)
        tensor_name = "blk.0.attn_q.weight"

        w0 = rng.standard_normal((ne1, ne0), dtype=np.float32) * 0.05
        q0 = gguf.quants.quantize(w0, gguf.GGMLQuantizationType.Q8_0)
        w0_deq = gguf.quants.dequantize(q0, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
        lora_a = rng.standard_normal((rank, ne0), dtype=np.float32) * 0.02
        lora_b = rng.standard_normal((ne1, rank), dtype=np.float32) * 0.02

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_path = root / "base.gguf"
            lora_path = root / "lora.gguf"
            out_path = root / "merged.gguf"

            bw = gguf.GGUFWriter(str(base_path), "minicpm5_moe")
            bw.add_tensor(tensor_name, q0, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            bw.write_header_to_file()
            bw.write_kv_data_to_file()
            bw.write_tensors_to_file()
            bw.close()

            lw = gguf.GGUFWriter(str(lora_path), "minicpm5_moe")
            lw.add_type(gguf.GGUFType.ADAPTER)
            lw.add_string("adapter.type", "lora")
            lw.add_float32("adapter.lora.alpha", alpha)
            lw.add_tensor(f"{tensor_name}.lora_a", lora_a)
            lw.add_tensor(f"{tensor_name}.lora_b", lora_b)
            lw.write_header_to_file()
            lw.write_kv_data_to_file()
            lw.write_tensors_to_file()
            lw.close()

            base_bytes = base_path.read_bytes()
            # Omission must never silently turn a normal merge into an
            # irreversible mutation of the original model.
            with self.assertRaisesRegex(ValueError, "explicit.*--out|--in-place"):
                ml.merge_inplace(base_path, lora_path, expected_pairs=1)
            self.assertEqual(base_path.read_bytes(), base_bytes)
            # The source and adapter cannot be used as an accidental output.
            for forbidden in (base_path, lora_path):
                with self.subTest(forbidden=forbidden.name):
                    with self.assertRaises((ValueError, FileExistsError)):
                        ml.merge_inplace(base_path, lora_path, expected_pairs=1, out_path=forbidden)
            self.assertEqual(base_path.read_bytes(), base_bytes)
            stats = ml.merge_inplace(
                base_path,
                lora_path,
                lora_scale=1.0,
                expected_pairs=1,
                out_path=out_path,
            )

            # Base file must stay untouched when --out is distinct.
            self.assertEqual(base_path.read_bytes(), base_bytes)
            merged_bytes = out_path.read_bytes()
            self.assertEqual(len(merged_bytes), len(base_bytes))
            self.assertEqual(stats["file_bytes"], len(base_bytes))
            self.assertEqual(stats["merged"], 1)
            self.assertNotEqual(
                hashlib.sha256(merged_bytes).hexdigest(),
                hashlib.sha256(base_bytes).hexdigest(),
            )

            mr = gguf.GGUFReader(str(out_path))
            mt = next(t for t in mr.tensors if t.name == tensor_name)
            q_out = np.array(mt.data, dtype=np.uint8, copy=True).reshape(ne1, (ne0 // 32) * 34)
            w_out = gguf.quants.dequantize(q_out, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
            w_expected = w0_deq + scale * (lora_b @ lora_a)
            self.assertLess(float(np.max(np.abs(w_out - w_expected))), 2e-3)

            # An existing destination and a racing newly created destination
            # are both preserved; atomic no-clobber publication wins or fails.
            with self.assertRaises(FileExistsError):
                ml.merge_inplace(base_path, lora_path, expected_pairs=1, out_path=out_path)
            self.assertEqual(out_path.read_bytes(), merged_bytes)

            race_path = root / "race.gguf"
            real_link = ml.os.link
            def race_link(src, dst):
                Path(dst).write_bytes(b"another writer")
                return real_link(src, dst)
            with mock.patch.object(ml.os, "link", side_effect=race_link):
                with self.assertRaises(FileExistsError):
                    ml.merge_inplace(base_path, lora_path, expected_pairs=1, out_path=race_path)
            self.assertEqual(race_path.read_bytes(), b"another writer")
            self.assertEqual(base_path.read_bytes(), base_bytes)
            self.assertEqual(list(root.glob(".*.tmp.*")), [])

            # CLI must reject omitted destination too, before loading or
            # writing any model; exercise the actual command entry point.
            cli = THIS_DIR / "lab" / "merge_lora_q8_inplace.py"
            missing = subprocess.run(
                [sys.executable, str(cli), "--base", str(base_path), "--lora", str(lora_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(missing.returncode, 2)
            self.assertIn("choose --out", missing.stderr)
            self.assertEqual(base_path.read_bytes(), base_bytes)

            # An explicit in-place operation must not alter the original
            # even when quantization fails after a temporary copy was made.
            with mock.patch.object(ml.gguf.quants, "quantize", side_effect=RuntimeError("injected quant failure")):
                with self.assertRaisesRegex(RuntimeError, "injected quant failure"):
                    ml.merge_inplace(base_path, lora_path, expected_pairs=1, in_place=True)
            self.assertEqual(base_path.read_bytes(), base_bytes)
            self.assertEqual(list(root.glob(".*.tmp.*")), [])
            if os.name != "nt":
                os.chmod(base_path, 0o640)

            # Even the explicit in-place path is transactional: a failed
            # publication leaves the original model bytes intact.
            with mock.patch.object(ml.os, "replace", side_effect=OSError("injected publish failure")):
                with self.assertRaisesRegex(OSError, "injected publish failure"):
                    ml.merge_inplace(base_path, lora_path, expected_pairs=1, in_place=True)
            self.assertEqual(base_path.read_bytes(), base_bytes)
            self.assertEqual(list(root.glob(".*.tmp.*")), [])
            ml.merge_inplace(base_path, lora_path, expected_pairs=1, in_place=True)
            self.assertEqual(base_path.read_bytes(), merged_bytes)
            if os.name != "nt":
                self.assertEqual(base_path.stat().st_mode & 0o777, 0o640)


if __name__ == "__main__":
    unittest.main()
