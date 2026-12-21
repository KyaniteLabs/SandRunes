"""Tests for MO-12 activation sparsity planner (tools/sandrune/act_sparsity.py)."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import act_sparsity as act  # noqa: E402

MODULE_PATH = Path(act.__file__).resolve()
PYTHON = sys.executable


def _relu_layers(n_layers: int = 2, dim: int = 64) -> list[list[float]]:
    # Contiguous dead half-segments: genuinely segment-skippable ReLU sparsity.
    return [
        [0.0] * (dim // 2) + [float(i + 1) for i in range(dim // 2)]
        for _ in range(n_layers)
    ]


def _swiglu_layers(n_layers: int = 2, dim: int = 64) -> list[list[float]]:
    return [
        [0.05 * math.sin(i) + 0.5 for i in range(dim)] for _ in range(n_layers)
    ]


def _make_profile(layer_mags: list[list[float]]) -> dict:
    return act.profile_activation_sparsity(layer_mags, threshold=0.0, segment_size=16)


class TestProfileSparsity(unittest.TestCase):
    def test_relu_high_scalar_sparsity(self) -> None:
        profile = _make_profile(_relu_layers())
        self.assertGreater(profile["scalar_sparsity"], 0.4)

    def test_swiglu_low_scalar_sparsity(self) -> None:
        profile = _make_profile(_swiglu_layers())
        self.assertLess(profile["scalar_sparsity"], 0.01)

    def test_scalar_vs_segment_distinction(self) -> None:
        # 50% zeros scattered (never two adjacent) -> segment sparsity 0.
        dim = 64
        row = [0.0 if i % 2 == 0 else float(i + 1) for i in range(dim)]
        profile = act.profile_activation_sparsity(
            [row], threshold=0.0, segment_size=16
        )
        entry = profile["per_layer"][0]
        self.assertAlmostEqual(entry["scalar_sparsity"], 0.5)
        self.assertAlmostEqual(entry["segment_sparsity"], 0.0)
        self.assertFalse(entry["segment_skippable"])

    def test_contiguous_blocks_are_skippable(self) -> None:
        dim = 64
        row = [0.0] * (dim // 2) + [float(i + 1) for i in range(dim // 2)]
        profile = act.profile_activation_sparsity(
            [row], threshold=0.0, segment_size=16
        )
        entry = profile["per_layer"][0]
        self.assertAlmostEqual(entry["scalar_sparsity"], 0.5)
        self.assertAlmostEqual(entry["segment_sparsity"], 0.5)
        self.assertTrue(entry["segment_skippable"])

    def test_relu2_strictly_nonnegative_sparsity(self) -> None:
        profile = act.profile_activation_sparsity(
            _relu_layers(), threshold=0.0, segment_size=16
        )
        self.assertGreaterEqual(profile["scalar_sparsity"], 0.0)
        self.assertLessEqual(profile["scalar_sparsity"], 1.0)

    def test_threshold_counts_near_zero(self) -> None:
        row = [0.0, 1e-9, 1.0, 2.0] * 8
        profile = act.profile_activation_sparsity(
            [row], threshold=1e-6, segment_size=4
        )
        self.assertAlmostEqual(profile["scalar_sparsity"], 0.5)

    def test_bandwidth_saved_equals_segment_sparsity(self) -> None:
        profile = act.profile_activation_sparsity(
            _relu_layers(), threshold=0.0, segment_size=16
        )
        self.assertAlmostEqual(
            profile["bandwidth_saved_fraction"], profile["segment_sparsity"]
        )

    def test_partial_tail_segment(self) -> None:
        row = [0.0] * 33
        profile = act.profile_activation_sparsity(
            [row], threshold=0.0, segment_size=32
        )
        self.assertEqual(profile["per_layer"][0]["segments"], 2)
        self.assertAlmostEqual(profile["segment_sparsity"], 1.0)


class TestPlanDispatch(unittest.TestCase):
    def _plan(self, profile: dict, **kwargs: object) -> dict:
        base = dict(hidden_dim=512, ffn_dim=1024, quant_bpw=4.0)
        base.update(kwargs)
        return act.plan_sparse_ffn_dispatch(profile, **base)  # type: ignore[arg-type]

    def test_relu_layers_eligible_with_gate_pass(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)), kld_measured=0.01)
        self.assertEqual(plan["gate_status"], act.GATE_PASS)
        self.assertGreater(plan["enabled_layers"], 0)
        self.assertGreaterEqual(plan["predicted_decode_ffn_speedup"], 1.0)

    def test_swiglu_rejected(self) -> None:
        plan = self._plan(_make_profile(_swiglu_layers(dim=64)), kld_measured=0.01)
        self.assertEqual(plan["enabled_layers"], 0)
        self.assertEqual(plan["predicted_decode_ffn_speedup"], 1.0)
        self.assertEqual(plan["enable_bitmask"], [0, 0])

    def test_kld_missing_gate_unverified(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)))
        self.assertEqual(plan["gate_status"], act.GATE_UNVERIFIED_OPT_IN)
        self.assertEqual(plan["enabled_layers"], 0)

    def test_kld_failed_gate(self) -> None:
        plan = self._plan(
            _make_profile(_relu_layers(dim=64)), kld_measured=0.5, kld_max=0.02
        )
        self.assertEqual(plan["gate_status"], act.GATE_KLD_FAILED)
        self.assertEqual(plan["enabled_layers"], 0)

    def test_kld_at_boundary_passes(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)), kld_measured=0.02)
        self.assertEqual(plan["gate_status"], act.GATE_PASS)

    def test_min_segment_sparsity_threshold(self) -> None:
        profile = _make_profile(_relu_layers(dim=64))
        entry = profile["per_layer"][0]
        plan = self._plan(
            profile,
            min_segment_sparsity=entry["segment_sparsity"] + 0.01,
            kld_measured=0.01,
        )
        self.assertEqual(plan["enabled_layers"], 0)
        self.assertFalse(plan["per_layer"][0]["segment_eligible"])

    def test_bitmap_overhead_break_even(self) -> None:
        # 100% segment sparsity always beats tiny bitmap overhead.
        profile = act.profile_activation_sparsity(
            [[0.0] * 64], threshold=0.0, segment_size=16
        )
        plan = self._plan(profile, kld_measured=0.0)
        self.assertTrue(plan["per_layer"][0]["breakeven_ok"])
        self.assertGreater(plan["per_layer"][0]["sparse_bytes_per_token"], 0.0)
        self.assertGreater(plan["per_layer"][0]["bytes_saved_per_token"], 0.0)

    def test_dense_bytes_match_formula(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)), kld_measured=0.01)
        expected = 2.0 * 1024 * 512 * 4.0 / 8.0
        self.assertAlmostEqual(
            plan["per_layer"][0]["dense_bytes_per_token"], expected
        )

    def test_bitmask_matches_enabled_flags(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)), kld_measured=0.01)
        for mask, entry in zip(plan["enable_bitmask"], plan["per_layer"]):
            self.assertEqual(mask, 1 if entry["enabled"] else 0)

    def test_gated_off_layers_speedup_one(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)))
        for entry in plan["per_layer"]:
            self.assertEqual(entry["predicted_ffn_speedup"], 1.0)

    def test_schema_echoed(self) -> None:
        plan = self._plan(_make_profile(_relu_layers(dim=64)), kld_measured=0.01)
        self.assertEqual(plan["schema"], act.SCHEMA)


class TestHardenedInputs(unittest.TestCase):
    def test_bool_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity([[True, 1.0, 2.0]])

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity([[float("nan")]])

    def test_inf_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity([[float("inf")]])

    def test_overflow_int_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity([[10**400]])

    def test_unbounded_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity([[1e13]])

    def test_bad_segment_size(self) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity([[1.0]], segment_size=0)

    def test_bad_dims(self) -> None:
        profile = _make_profile(_relu_layers(dim=64))
        with self.assertRaises(ValueError):
            act.plan_sparse_ffn_dispatch(profile, hidden_dim=0, ffn_dim=4, quant_bpw=4.0)

    def test_invalid_bpw(self) -> None:
        profile = _make_profile(_relu_layers(dim=64))
        with self.assertRaises(ValueError):
            act.plan_sparse_ffn_dispatch(
                profile, hidden_dim=4, ffn_dim=4, quant_bpw=-1.0
            )

    def test_schema_mismatch_rejected(self) -> None:
        profile = _make_profile(_relu_layers(dim=64))
        profile["schema"] = "other.v1"
        with self.assertRaises(ValueError):
            act.plan_sparse_ffn_dispatch(profile, hidden_dim=4, ffn_dim=4, quant_bpw=4.0)

    def test_duplicate_json_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.loads_strict('{"a": 1, "a": 2}')

    def test_1e400_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.loads_strict('{"v": 1e400}')

    def test_nonstandard_constant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act.loads_strict('{"v": NaN}')

    def test_recursion_error_converted(self) -> None:
        deep = "[" * 20000 + "]" * 20000
        with self.assertRaises(ValueError):
            act.loads_strict(deep)

    def test_control_chars_in_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            act._validate_magnitude_rows([["\x00"]])

    def test_dumps_strict_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            act.dumps_strict({"v": float("nan")})


class TestCli(unittest.TestCase):
    def _run(self, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [PYTHON, str(MODULE_PATH), *args],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_profile_json_roundtrip(self) -> None:
        payload = json.dumps(_relu_layers())
        proc = self._run("profile", "--json", stdin=payload)
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["schema"], act.SCHEMA)

    def test_profile_plain_output(self) -> None:
        proc = self._run("profile", stdin=json.dumps(_relu_layers()))
        self.assertEqual(proc.returncode, 0)
        self.assertIn("scalar=", proc.stdout)

    def test_plan_json_roundtrip(self) -> None:
        profile = _make_profile(_relu_layers(dim=64))
        proc = self._run(
            "plan", "--json", "--hidden-dim", "512", "--ffn-dim", "1024",
            "--quant-bpw", "4.0", "--kld-measured", "0.01",
            stdin=json.dumps(profile),
        )
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["gate_status"], act.GATE_PASS)

    def test_plan_missing_kld_gate_unverified(self) -> None:
        profile = _make_profile(_relu_layers(dim=64))
        proc = self._run(
            "plan", "--json", "--hidden-dim", "512", "--ffn-dim", "1024",
            "--quant-bpw", "4.0", stdin=json.dumps(profile),
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn(act.GATE_UNVERIFIED_OPT_IN, proc.stdout)

    def test_cli_error_exit2_no_traceback(self) -> None:
        proc = self._run("profile", stdin='{"bad": 1}')
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))
        self.assertNotIn("Traceback", proc.stderr)

    def test_cli_invalid_json_exit2(self) -> None:
        proc = self._run("profile", stdin="not json")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))

    def test_cli_strict_json_payload_exit2(self) -> None:
        proc = self._run("profile", stdin=json.dumps(_relu_layers())[:-1] + ',"x":1}')
        self.assertEqual(proc.returncode, 2)

    def test_main_direct_no_traceback(self) -> None:
        with unittest.mock.patch.object(
            sys, "stdin", io.StringIO('{"a": 1}')
        ):
            self.assertEqual(act.main(["profile", "--json"]), 2)


if __name__ == "__main__":
    unittest.main()
