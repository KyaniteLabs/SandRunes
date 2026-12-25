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
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_HAS_YAML = importlib.util.find_spec("yaml") is not None
_GGUF_PY = str(_ts.REPO_ROOT / "gguf-py")
if str(_ts.SANDRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(_ts.SANDRUNE_DIR))
if _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)


@unittest.skipIf(np is None or not _HAS_YAML, "numpy and pyyaml are required for merge_lora_q8_inplace tests")
class TestMergeLoraQ8Inplace(unittest.TestCase):
    def test_self_test_and_atomic_merge(self) -> None:
        import gguf
        from tools.sandrune.lab import merge_lora_q8_inplace as ml

        res = ml.run_self_test()
        self.assertTrue(res["max_err"] < 1e-3 and res["rms_err"] < 1e-3)

        rng = np.random.default_rng(7)
        ne1, ne0, rank, alpha = 64, 64, 4, 8.0
        scale = alpha / float(rank)
        tname = "blk.0.attn_q.weight"
        q0 = gguf.quants.quantize(rng.standard_normal((ne1, ne0), dtype=np.float32) * 0.05, gguf.GGMLQuantizationType.Q8_0)
        w0_deq = gguf.quants.dequantize(q0, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
        lora_a = rng.standard_normal((rank, ne0), dtype=np.float32) * 0.02
        lora_b = rng.standard_normal((ne1, rank), dtype=np.float32) * 0.02

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_p, lora_p, out_p = root / "base.gguf", root / "lora.gguf", root / "merged.gguf"
            bw = gguf.GGUFWriter(str(base_p), "minicpm5_moe")
            bw.add_tensor(tname, q0, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            bw.write_header_to_file()
            bw.write_kv_data_to_file()
            bw.write_tensors_to_file()
            bw.close()

            lw = gguf.GGUFWriter(str(lora_p), "minicpm5_moe")
            lw.add_type(gguf.GGUFType.ADAPTER)
            lw.add_string("adapter.type", "lora")
            lw.add_float32("adapter.lora.alpha", alpha)
            lw.add_tensor(f"{tname}.lora_a", lora_a)
            lw.add_tensor(f"{tname}.lora_b", lora_b)
            lw.write_header_to_file()
            lw.write_kv_data_to_file()
            lw.write_tensors_to_file()
            lw.close()

            base_bytes = base_p.read_bytes()
            with self.assertRaisesRegex(ValueError, "explicit.*--out|--in-place"):
                ml.merge_inplace(base_p, lora_p, expected_pairs=1)
            for forbidden in (base_p, lora_p):
                with self.subTest(forbidden=forbidden.name), self.assertRaises((ValueError, FileExistsError)):
                    ml.merge_inplace(base_p, lora_p, expected_pairs=1, out_path=forbidden)
            self.assertEqual(base_p.read_bytes(), base_bytes)

            stats = ml.merge_inplace(base_p, lora_p, lora_scale=1.0, expected_pairs=1, out_path=out_p)
            merged_bytes = out_p.read_bytes()
            self.assertEqual((base_p.read_bytes(), len(merged_bytes), stats["file_bytes"], stats["merged"]), (base_bytes, len(base_bytes), len(base_bytes), 1))
            self.assertNotEqual(hashlib.sha256(merged_bytes).hexdigest(), hashlib.sha256(base_bytes).hexdigest())
            mr = gguf.GGUFReader(str(out_p))
            mt = next(t for t in mr.tensors if t.name == tname)
            q_out = np.array(mt.data, dtype=np.uint8, copy=True).reshape(ne1, (ne0 // 32) * 34)
            w_out = gguf.quants.dequantize(q_out, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
            self.assertLess(float(np.max(np.abs(w_out - (w0_deq + scale * (lora_b @ lora_a))))), 2e-3)

            with self.assertRaises(FileExistsError):
                ml.merge_inplace(base_p, lora_p, expected_pairs=1, out_path=out_p)
            self.assertEqual(out_p.read_bytes(), merged_bytes)

            race_p = root / "race.gguf"
            real_link = ml.os.link

            def race_link(src, dst):
                Path(dst).write_bytes(b"another writer")
                return real_link(src, dst)

            with mock.patch.object(ml.os, "link", side_effect=race_link), self.assertRaises(FileExistsError):
                ml.merge_inplace(base_p, lora_p, expected_pairs=1, out_path=race_p)
            self.assertEqual((race_p.read_bytes(), base_p.read_bytes(), list(root.glob(".*.tmp.*"))), (b"another writer", base_bytes, []))

            cli = _ts.SANDRUNE_DIR / "lab" / "merge_lora_q8_inplace.py"
            miss = subprocess.run([sys.executable, str(cli), "--base", str(base_p), "--lora", str(lora_p)], capture_output=True, text=True, check=False)
            self.assertTrue(miss.returncode == 2 and "choose --out" in miss.stderr and base_p.read_bytes() == base_bytes)

            with mock.patch.object(ml.gguf.quants, "quantize", side_effect=RuntimeError("injected quant failure")), self.assertRaisesRegex(RuntimeError, "injected quant failure"):
                ml.merge_inplace(base_p, lora_p, expected_pairs=1, in_place=True)
            self.assertEqual((base_p.read_bytes(), list(root.glob(".*.tmp.*"))), (base_bytes, []))
            if os.name != "nt":
                os.chmod(base_p, 0o640)
            with mock.patch.object(ml.os, "replace", side_effect=OSError("injected publish failure")), self.assertRaisesRegex(OSError, "injected publish failure"):
                ml.merge_inplace(base_p, lora_p, expected_pairs=1, in_place=True)
            self.assertEqual((base_p.read_bytes(), list(root.glob(".*.tmp.*"))), (base_bytes, []))
            ml.merge_inplace(base_p, lora_p, expected_pairs=1, in_place=True)
            self.assertEqual(base_p.read_bytes(), merged_bytes)
            if os.name != "nt":
                self.assertEqual(base_p.stat().st_mode & 0o777, 0o640)


if __name__ == "__main__":
    unittest.main()
