#!/usr/bin/env python3
"""Tests for Nemotron-H MoE ne[0] zero-padding (Path 2) conversion + runtime path."""

from __future__ import annotations

import random
import struct
import sys
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))

try:
    import torch as _torch
    from conversion.nemotron import NemotronHModel
    HAS_CONVERSION_DEPS = True
except Exception:  # noqa: silent-swallow  # pragma: no cover - optional heavy deps
    NemotronHModel = None  # type: ignore[assignment]
    HAS_CONVERSION_DEPS = False

QK_K = 256


def _pad_len(n: int) -> int:
    return (-n) % QK_K


def _to_fp16(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _matmul(a: list[list[float]], w: list[list[float]]) -> list[list[float]]:
    return [[sum(row[t] * w[j][t] for t in range(len(row))) for j in range(len(w))] for row in a]


class TestStdlibInvariant(unittest.TestCase):
    def test_pad_length_and_bit_exact_fp32_fp16(self) -> None:
        self.assertEqual((_pad_len(2688), _pad_len(1856), _pad_len(256), _pad_len(2048)), (128, 192, 0, 0))
        r1 = random.Random(1234)
        a = [[r1.uniform(-1.0, 1.0) for _ in range(5)] for _ in range(3)]
        w = [[r1.uniform(-1.0, 1.0) for _ in range(5)] for _ in range(4)]
        p1 = _pad_len(5)
        self.assertEqual(_matmul(a, w), _matmul([r + [0.0] * p1 for r in a], [r + [0.0] * p1 for r in w]))

        r2 = random.Random(5678)
        a2 = [[_to_fp16(r2.uniform(-1.0, 1.0)) for _ in range(6)] for _ in range(2)]
        w2 = [[_to_fp16(r2.uniform(-1.0, 1.0)) for _ in range(3)] for _ in range(6)]
        w_rows = [[w2[t][j] for t in range(6)] for j in range(3)]
        p2 = _pad_len(6)
        self.assertEqual(_matmul(a2, w_rows), _matmul([r + [0.0] * p2 for r in a2], [r + [0.0] * p2 for r in w_rows]))


@unittest.skipUnless(HAS_CONVERSION_DEPS, "needs torch + numpy + transformers")
class TestNemotronHPad(unittest.TestCase):
    def _bare(self, pad: bool) -> object:
        obj = NemotronHModel.__new__(NemotronHModel)
        obj.pad_moe_ne0_256 = pad
        return obj

    def test_flags_shapes_off_aligned_lazy_and_matmul(self) -> None:
        self.assertTrue(NemotronHModel.supports_moe_ne0_pad is True and NemotronHModel.pad_moe_ne0_256 is False)
        on, off = self._bare(True), self._bare(False)
        up = _torch.randn(2, 1856, 2688, dtype=_torch.float32)
        down = _torch.randn(2, 2688, 1856, dtype=_torch.float32)
        up_p, down_p = on._maybe_pad_experts_ne0_256(up), on._maybe_pad_experts_ne0_256(down)  # type: ignore[attr-defined]
        self.assertEqual((tuple(up_p.shape), tuple(down_p.shape), up_p.dtype), ((2, 1856, 2816), (2, 2688, 2048), up.dtype))
        self.assertTrue(_torch.equal(up_p[..., :2688], up) and _torch.equal(down_p[..., :1856], down))
        self.assertEqual((int(_torch.count_nonzero(up_p[..., 2688:])), int(_torch.count_nonzero(down_p[..., 1856:]))), (0, 0))
        self.assertIs(off._maybe_pad_experts_ne0_256(up), up)  # type: ignore[attr-defined]
        self.assertIs(off._maybe_pad_experts_ne0_256(down), down)  # type: ignore[attr-defined]
        aligned = _torch.randn(2, 512, 256, dtype=_torch.float32)
        self.assertIs(on._maybe_pad_experts_ne0_256(aligned), aligned)  # type: ignore[attr-defined]

        from conversion.base import LazyTorchTensor
        real = [_torch.randn(1856, 2688, dtype=_torch.float32) for _ in range(2)]
        stacked = _torch.stack([LazyTorchTensor(meta=LazyTorchTensor.meta_with_dtype_and_shape(_torch.float32, (1856, 2688)), args=(t,), func=lambda t: t) for t in real], dim=0)
        self.assertTrue(stacked.is_meta)
        eager = LazyTorchTensor.to_eager(on._maybe_pad_experts_ne0_256(stacked))  # type: ignore[attr-defined]
        self.assertEqual((tuple(eager.shape), eager.is_meta, eager.device.type, int(_torch.count_nonzero(eager[..., 2688:]))), ((2, 1856, 2816), False, "cpu", 0))
        self.assertTrue(_torch.equal(eager[..., :2688], _torch.stack(real, dim=0)))

        x32, w32 = _torch.randn(4, 2688, dtype=_torch.float32), _torch.randn(1856, 2688, dtype=_torch.float32)
        self.assertTrue(_torch.equal(x32 @ w32.T, _torch.nn.functional.pad(x32, (0, 128)) @ on._maybe_pad_experts_ne0_256(w32).T))  # type: ignore[attr-defined]
        x16, w16 = _torch.randn(4, 1856, dtype=_torch.float16), _torch.randn(2688, 1856, dtype=_torch.float16)
        self.assertTrue(_torch.equal(x16.float() @ w16.float().T, _torch.nn.functional.pad(x16, (0, 192)).float() @ on._maybe_pad_experts_ne0_256(w16).float().T))  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
