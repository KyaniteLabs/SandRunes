#!/usr/bin/env python3
"""Tests for the Nemotron-H MoE `ne[0]` zero-padding (Path 2) conversion + runtime path.

Path 2 zero-pads the MoE expert contraction axis (GGML ne[0]) of ffn_up_exps and
ffn_down_exps to the next multiple of 256 (QK_K) so imatrix IQ2_XXS/IQ2_XS quants are
usable, while remaining bit-exact and backward compatible with unpadded GGUFs.

Covers:
  1. `NemotronHModel._maybe_pad_experts_ne0_256` (the exact call the expert-merge loop
     makes) pads ffn_up_exps (E, 1856, 2688) -> (E, 1856, 2816) and ffn_down_exps
     (E, 2688, 1856) -> (E, 2688, 2048) with an exact zero tail, and leaves the tensor
     untouched when the opt-in flag is off.
  1b. The padding eagerly materializes a lazy/meta tensor wrapper (default lazy
     conversion mode): `torch.zeros(device=t.device)` on a lazy tensor would otherwise
     yield a data-less meta tensor and silently drop the expert weights.
  2. The mathematical bit-exactness invariant `x_pad @ W_pad.T == x @ W.T` on random
     FP32 and FP16 arrays (zero padding cannot change a dot product).
  3. Class-attribute defaults of the opt-in flag.

The bit-exact invariant also runs without torch/numpy (pure stdlib). Tests that need
the real conversion classes skip cleanly when their dependencies are absent.

Run:
  python3 -B -m unittest tools/sandrune/test_nemotron_ne0_pad.py -v
  uv run --no-project --with numpy --with torch --with transformers \\
      python3 -B -m unittest tools/sandrune/test_nemotron_ne0_pad.py -v
"""

from __future__ import annotations

import random
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:  # heavy conversion stack; absent in a bare interpreter
    import torch as _torch
    from conversion.nemotron import NemotronHModel
    HAS_CONVERSION_DEPS = True
except Exception:  # pragma: no cover - exercised only without the deps
    NemotronHModel = None  # type: ignore[assignment]
    HAS_CONVERSION_DEPS = False


QK_K = 256


def _pad_len(n: int) -> int:
    return (-n) % QK_K


def _to_fp16(x: float) -> float:
    """Round a Python float to IEEE-754 binary16 (round-to-nearest-even)."""
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _matmul(a: list[list[float]], w: list[list[float]]) -> list[list[float]]:
    """a @ w.T with a = [m, k], w = [n, k] -> [m, n], accumulated in float64."""
    out: list[list[float]] = []
    for row in a:
        out.append([sum(row[t] * w[j][t] for t in range(len(row))) for j in range(len(w))])
    return out


class TestStdlibInvariant(unittest.TestCase):
    """Dependency-free checks that always run."""

    def test_pad_length_is_next_multiple_of_256(self) -> None:
        # The two Nemotron-Labs-Cascade-3-30B-A3B contractions.
        self.assertEqual(_pad_len(2688), 2816 - 2688)  # 128
        self.assertEqual(_pad_len(1856), 2048 - 1856)  # 192
        # Already aligned -> no padding.
        self.assertEqual(_pad_len(256), 0)
        self.assertEqual(_pad_len(2048), 0)

    def test_bit_exact_fp32(self) -> None:
        rng = random.Random(1234)
        m, k, n = 3, 5, 4
        pad = _pad_len(k)
        a = [[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(m)]
        w = [[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(n)]
        a_pad = [row + [0.0] * pad for row in a]
        w_pad = [row + [0.0] * pad for row in w]
        self.assertEqual(_matmul(a, w), _matmul(a_pad, w_pad))

    def test_bit_exact_fp16(self) -> None:
        rng = random.Random(5678)
        m, k, n = 2, 6, 3
        pad = _pad_len(k)
        a = [[_to_fp16(rng.uniform(-1.0, 1.0)) for _ in range(k)] for _ in range(m)]
        w = [[_to_fp16(rng.uniform(-1.0, 1.0)) for _ in range(n)] for _ in range(k)]
        # transpose w to [n, k] rows as the GGML expert weight layout
        w_rows = [[w[t][j] for t in range(k)] for j in range(n)]
        a_pad = [row + [0.0] * pad for row in a]
        w_pad = [row + [0.0] * pad for row in w_rows]
        self.assertEqual(_matmul(a, w_rows), _matmul(a_pad, w_pad))


@unittest.skipUnless(HAS_CONVERSION_DEPS, "needs torch + numpy + transformers")
class TestNemotronHPad(unittest.TestCase):
    def _bare_instance(self, pad: bool) -> object:
        # The padding/merge logic only reads the class attribute, so __new__ is enough
        obj = NemotronHModel.__new__(NemotronHModel)
        obj.pad_moe_ne0_256 = pad
        return obj

    def test_class_flags_default_off(self) -> None:
        self.assertIs(NemotronHModel.supports_moe_ne0_pad, True)
        self.assertIs(NemotronHModel.pad_moe_ne0_256, False)

    def test_pad_on_shapes(self) -> None:
        assert _torch is not None
        obj = self._bare_instance(pad=True)
        e = 2
        up = _torch.randn(e, 1856, 2688, dtype=_torch.float32)  # (E, out, in)
        down = _torch.randn(e, 2688, 1856, dtype=_torch.float32)

        up_p = obj._maybe_pad_experts_ne0_256(up)    # type: ignore[attr-defined]
        down_p = obj._maybe_pad_experts_ne0_256(down)  # type: ignore[attr-defined]

        self.assertEqual(tuple(up_p.shape), (e, 1856, 2816))
        self.assertEqual(tuple(down_p.shape), (e, 2688, 2048))
        # original data preserved, tail is literal zero
        self.assertTrue(_torch.equal(up_p[..., :2688], up))
        self.assertTrue(_torch.equal(down_p[..., :1856], down))
        self.assertEqual(int(_torch.count_nonzero(up_p[..., 2688:])), 0)
        self.assertEqual(int(_torch.count_nonzero(down_p[..., 1856:])), 0)
        self.assertEqual(up_p.dtype, up.dtype)

    def test_pad_off_untouched(self) -> None:
        assert _torch is not None
        obj = self._bare_instance(pad=False)
        up = _torch.randn(2, 1856, 2688, dtype=_torch.float32)
        down = _torch.randn(2, 2688, 1856, dtype=_torch.float32)
        self.assertIs(obj._maybe_pad_experts_ne0_256(up), up)      # type: ignore[attr-defined]
        self.assertIs(obj._maybe_pad_experts_ne0_256(down), down)  # type: ignore[attr-defined]

    def test_pad_noop_when_already_aligned(self) -> None:
        assert _torch is not None
        obj = self._bare_instance(pad=True)
        t = _torch.randn(2, 512, 256, dtype=_torch.float32)
        self.assertIs(obj._maybe_pad_experts_ne0_256(t), t)  # type: ignore[attr-defined]

    def test_pad_materializes_lazy_tensor(self) -> None:
        # Default lazy conversion hands the merge loop a lazy/meta wrapper; padding must
        # force it eager so the zero buffer lands on real storage (not a data-less meta
        # tensor) and the expert weights survive.
        assert _torch is not None
        from conversion.base import LazyTorchTensor

        obj = self._bare_instance(pad=True)
        e, out_f, in_f = 2, 1856, 2688
        real = [_torch.randn(out_f, in_f, dtype=_torch.float32) for _ in range(e)]
        # truly lazy wrappers: _data is unset until to_eager() forces the func
        lazy = [
            LazyTorchTensor(
                meta=LazyTorchTensor.meta_with_dtype_and_shape(_torch.float32, (out_f, in_f)),
                args=(t,),
                func=lambda t: t,
            )
            for t in real
        ]
        stacked = _torch.stack(lazy, dim=0)
        self.assertTrue(stacked.is_meta)  # precondition: the lazy wrapper is a meta tensor

        out = obj._maybe_pad_experts_ne0_256(stacked)  # type: ignore[attr-defined]
        eager = LazyTorchTensor.to_eager(out)

        self.assertEqual(tuple(eager.shape), (e, out_f, in_f + _pad_len(in_f)))
        self.assertFalse(eager.is_meta)
        self.assertEqual(eager.device.type, "cpu")
        self.assertTrue(_torch.equal(eager[..., :in_f], _torch.stack(real, dim=0)))
        self.assertEqual(int(_torch.count_nonzero(eager[..., in_f:])), 0)

    def test_bit_exact_fp32_torch(self) -> None:
        assert _torch is not None
        obj = self._bare_instance(pad=True)
        x = _torch.randn(4, 2688, dtype=_torch.float32)
        w = _torch.randn(1856, 2688, dtype=_torch.float32)  # up_exps row-major (out, in)
        w_p = obj._maybe_pad_experts_ne0_256(w)             # type: ignore[attr-defined]
        x_p = _torch.nn.functional.pad(x, (0, 2816 - 2688))
        self.assertTrue(_torch.equal(x @ w.T, x_p @ w_p.T))

    def test_bit_exact_fp16_torch(self) -> None:
        assert _torch is not None
        obj = self._bare_instance(pad=True)
        x = _torch.randn(4, 1856, dtype=_torch.float16)
        w = _torch.randn(2688, 1856, dtype=_torch.float16)  # down_exps (out, in)
        w_p = obj._maybe_pad_experts_ne0_256(w)             # type: ignore[attr-defined]
        x_p = _torch.nn.functional.pad(x, (0, 2048 - 1856))
        # accumulate in fp32 to keep the equality well defined for fp16 inputs
        self.assertTrue(_torch.equal((x.float() @ w.float().T), (x_p.float() @ w_p.float().T)))


if __name__ == "__main__":
    unittest.main()
