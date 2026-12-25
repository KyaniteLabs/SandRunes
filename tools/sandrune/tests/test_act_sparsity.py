"""Tests for MO-12 activation sparsity planner (tools/sandrune/act_sparsity.py)."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import unittest
import unittest.mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import act_sparsity as act  # noqa: E402

MODULE_PATH = act.__file__


def _relu_layers(n_layers: int = 2, dim: int = 64) -> list[list[float]]:
    return [[0.0] * (dim // 2) + [float(i + 1) for i in range(dim // 2)] for _ in range(n_layers)]


def _swiglu_layers(n_layers: int = 2, dim: int = 64) -> list[list[float]]:
    return [[0.05 * math.sin(i) + 0.5 for i in range(dim)] for _ in range(n_layers)]


def _make_profile(layer_mags: list[list[float]]) -> dict:
    return act.profile_activation_sparsity(layer_mags, threshold=0.0, segment_size=16)


class TestProfileSparsity(unittest.TestCase):
    def test_profile_regimes_and_segment_semantics(self) -> None:
        relu = _make_profile(_relu_layers())
        self.assertGreater(relu["scalar_sparsity"], 0.4)
        self.assertGreaterEqual(relu["scalar_sparsity"], 0.0)
        self.assertLessEqual(relu["scalar_sparsity"], 1.0)
        self.assertAlmostEqual(relu["bandwidth_saved_fraction"], relu["segment_sparsity"])
        self.assertLess(_make_profile(_swiglu_layers())["scalar_sparsity"], 0.01)

        scattered = act.profile_activation_sparsity([[0.0 if i % 2 == 0 else float(i + 1) for i in range(64)]], threshold=0.0, segment_size=16)["per_layer"][0]
        self.assertEqual((scattered["scalar_sparsity"], scattered["segment_sparsity"], scattered["segment_skippable"]), (0.5, 0.0, False))

        contig = act.profile_activation_sparsity([[0.0] * 32 + [float(i + 1) for i in range(32)]], threshold=0.0, segment_size=16)["per_layer"][0]
        self.assertEqual((contig["scalar_sparsity"], contig["segment_sparsity"], contig["segment_skippable"]), (0.5, 0.5, True))

        thr = act.profile_activation_sparsity([[0.0, 1e-9, 1.0, 2.0] * 8], threshold=1e-6, segment_size=4)
        self.assertAlmostEqual(thr["scalar_sparsity"], 0.5)

        tail_all = act.profile_activation_sparsity([[0.0] * 33], threshold=0.0, segment_size=32)
        self.assertEqual((tail_all["per_layer"][0]["segments"], tail_all["segment_sparsity"]), (2, 1.0))

        tail_w = act.profile_activation_sparsity([[1.0] * 32 + [0.0]], threshold=0.0, segment_size=32)
        ent = tail_w["per_layer"][0]
        exp_t = 1.0 / 33.0
        self.assertEqual((ent["segments"], ent["dead_segment_count"], ent["dead_element_count"]), (2, 1, 1))
        for val in (ent["segment_sparsity"], ent["bandwidth_saved_fraction"], tail_w["segment_sparsity"], tail_w["bandwidth_saved_fraction"]):
            self.assertAlmostEqual(val, exp_t)

        multi = act.profile_activation_sparsity([[0.0] * 32 + [1.0] * 32, [0.0]], threshold=0.0, segment_size=32)
        for val in (multi["segment_sparsity"], multi["bandwidth_saved_fraction"]):
            self.assertAlmostEqual(val, 33.0 / 65.0)

        nz = act.profile_activation_sparsity([[-0.0, 1.0]], threshold=-0.0, segment_size=2)
        self.assertEqual((math.copysign(1.0, nz["threshold"]), math.copysign(1.0, nz["segment_sparsity"])), (1.0, 1.0))
        self.assertNotIn("-0.0", act.dumps_strict(nz))


class TestPlanDispatch(unittest.TestCase):
    def _plan(self, profile: dict, **kwargs: object) -> dict:
        base = dict(hidden_dim=512, ffn_dim=1024, quant_bpw=4.0)
        base.update(kwargs)
        return act.plan_sparse_ffn_dispatch(profile, **base)  # type: ignore[arg-type]

    def test_gate_states_and_kld_bounds(self) -> None:
        relu_p = _make_profile(_relu_layers(dim=64))
        ok = self._plan(relu_p, kld_measured=0.01)
        self.assertEqual((ok["schema"], ok["gate_status"]), (act.SCHEMA, act.GATE_PASS))
        self.assertGreater(ok["enabled_layers"], 0)
        self.assertGreaterEqual(ok["predicted_decode_ffn_speedup"], 1.0)
        self.assertAlmostEqual(ok["per_layer"][0]["dense_bytes_per_token"], 2.0 * 1024 * 512 * 4.0 / 8.0)
        for mask, entry in zip(ok["enable_bitmask"], ok["per_layer"]):
            self.assertEqual(mask, 1 if entry["enabled"] else 0)

        sw = self._plan(_make_profile(_swiglu_layers(dim=64)), kld_measured=0.01)
        self.assertEqual((sw["enabled_layers"], sw["predicted_decode_ffn_speedup"], sw["enable_bitmask"]), (0, 1.0, [0, 0]))

        unv = self._plan(relu_p)
        self.assertEqual((unv["gate_status"], unv["enabled_layers"]), (act.GATE_UNVERIFIED_OPT_IN, 0))
        for entry in unv["per_layer"]:
            self.assertEqual(entry["predicted_ffn_speedup"], 1.0)

        cases = (
            (dict(kld_measured=0.5, kld_max=0.02), act.GATE_KLD_FAILED, False, 0),
            (dict(kld_measured=0.02), act.GATE_PASS, True, 2),
            (dict(kld_measured=1.5, kld_max=0.02), act.GATE_KLD_FAILED, False, 0),
            (dict(kld_measured=1.5, kld_max=2.0), act.GATE_PASS, True, 2),
        )
        for kw, status, gpass, enabled in cases:
            with self.subTest(kw=kw):
                plan = self._plan(relu_p, **kw)
                self.assertEqual((plan["gate_status"], plan["gate_pass"], plan["enabled_layers"]), (status, gpass, enabled))
                self.assertEqual(plan["kld_measured"], kw["kld_measured"])

        nz = self._plan(relu_p, kld_measured=-0.0, kld_max=-0.0, min_segment_sparsity=-0.0)
        for key in ("kld_measured", "kld_max", "min_segment_sparsity"):
            self.assertEqual(math.copysign(1.0, nz[key]), 1.0)
        self.assertNotIn("-0.0", act.dumps_strict(nz))

        mx = act.plan_sparse_ffn_dispatch(relu_p, hidden_dim=act.MAX_DIM, ffn_dim=act.MAX_DIM, quant_bpw=64.0, kld_measured=0.0)
        self.assertTrue(math.isfinite(mx["dense_bytes_per_token_total"]) and math.isfinite(mx["sparse_bytes_per_token_total"]))
        self.assertGreaterEqual(mx["predicted_decode_ffn_speedup"], 1.0)

        hi_min = self._plan(relu_p, min_segment_sparsity=relu_p["per_layer"][0]["segment_sparsity"] + 0.01, kld_measured=0.01)
        self.assertEqual((hi_min["enabled_layers"], hi_min["per_layer"][0]["segment_eligible"]), (0, False))

        be = self._plan(act.profile_activation_sparsity([[0.0] * 64], threshold=0.0, segment_size=16), kld_measured=0.0)["per_layer"][0]
        self.assertTrue(be["breakeven_ok"])
        self.assertGreater(be["sparse_bytes_per_token"], 0.0)
        self.assertGreater(be["bytes_saved_per_token"], 0.0)


class TestHardenedInputs(unittest.TestCase):
    def test_profile_and_plan_rejections(self) -> None:
        bad_profiles = (
            ([[True, 1.0, 2.0]], {}), ([[float("nan")]], {}), ([[float("inf")]], {}),
            ([[10**400]], {}), ([[1e13]], {}), ([], {}), ([[0.0]], {"threshold": -0.1}),
            ([[1.0]], {"segment_size": 0}), ([[1.0]], {"segment_size": -4}),
            ([[1.0]], {"segment_size": True}), ([[1.0]], {"segment_size": 1.5}),
            ([[1.0]], {"segment_size": 10**9 + 1}),
        )
        _ts.run_table_subtests(self, bad_profiles, lambda c: self._assert_profile_err(*c))

        for bad in (None, True, False, 0, -1, 1.5, "32", 10**9 + 1):
            with self.subTest(profile_segment_size=bad), self.assertRaises(ValueError):
                prof = _make_profile(_relu_layers(dim=64))
                if bad is None:
                    del prof["segment_size"]
                else:
                    prof["segment_size"] = bad
                act.plan_sparse_ffn_dispatch(prof, hidden_dim=512, ffn_dim=1024, quant_bpw=4.0)

        for bad in (None, True, False, -1, 1.5, "0", "0\x00", "0\n"):
            with self.subTest(layer=bad), self.assertRaises(ValueError):
                prof = _make_profile(_relu_layers(dim=64))
                if bad is None:
                    del prof["per_layer"][0]["layer"]
                else:
                    prof["per_layer"][0]["layer"] = bad
                act.plan_sparse_ffn_dispatch(prof, hidden_dim=512, ffn_dim=1024, quant_bpw=4.0)

        prof = _make_profile(_relu_layers(dim=64))
        bad_plans = (
            dict(hidden_dim=0, ffn_dim=4, quant_bpw=4.0), dict(hidden_dim=4, ffn_dim=0, quant_bpw=4.0),
            dict(hidden_dim=2**31, ffn_dim=4, quant_bpw=4.0), dict(hidden_dim=4, ffn_dim=2**31, quant_bpw=4.0),
            dict(hidden_dim=True, ffn_dim=4, quant_bpw=4.0),
            dict(hidden_dim=4, ffn_dim=4, quant_bpw=-1.0), dict(hidden_dim=4, ffn_dim=4, quant_bpw=0.0),
            dict(hidden_dim=4, ffn_dim=4, quant_bpw=64.1), dict(hidden_dim=4, ffn_dim=4, quant_bpw=float("nan")),
            dict(hidden_dim=4, ffn_dim=4, quant_bpw=float("inf")),
            dict(hidden_dim=4, ffn_dim=4, quant_bpw=4.0, kld_measured=-0.01),
            dict(hidden_dim=4, ffn_dim=4, quant_bpw=4.0, kld_max=-0.01),
        )
        for kw in bad_plans:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                act.plan_sparse_ffn_dispatch(prof, **kw)

        bad_schema = _make_profile(_relu_layers(dim=64))
        bad_schema["schema"] = "other.v1"
        with self.assertRaises(ValueError):
            act.plan_sparse_ffn_dispatch(bad_schema, hidden_dim=4, ffn_dim=4, quant_bpw=4.0)

    def _assert_profile_err(self, rows, kw) -> None:
        with self.assertRaises(ValueError):
            act.profile_activation_sparsity(rows, **kw)

    def test_strict_json_and_internal_guards(self) -> None:
        for raw in ('{"a": 1, "a": 2}', '{"v": 1e400}', '{"v": NaN}', "[" * 20000 + "]" * 20000):
            with self.subTest(raw=raw[:24]), self.assertRaises(ValueError):
                act.loads_strict(raw)
        with self.assertRaises(ValueError):
            act._validate_magnitude_rows([["\x00"]])
        with self.assertRaises(ValueError):
            act.dumps_strict({"v": float("nan")})

        stderr = io.StringIO()
        with (
            unittest.mock.patch.object(sys, "stdin", io.StringIO(json.dumps(_relu_layers()))),
            unittest.mock.patch.object(act, "dumps_strict", side_effect=OverflowError("boom\nline2")),
            unittest.mock.patch.object(sys, "stderr", stderr),
        ):
            rc = act.main(["profile", "--json"])
        err = stderr.getvalue()
        self.assertEqual((rc, err.startswith("ERROR: "), len(err.strip().splitlines()), "Traceback" in err), (2, True, 1, False))

        profile = act.profile_activation_sparsity([[0.0] * 48], threshold=0.0, segment_size=16)
        orig_norm = act._norm_zero
        seen_three = 0

        def fake_norm_zero_sparse(val: float) -> float:
            nonlocal seen_three
            if val == 3.0:
                seen_three += 1
                if seen_three == 2:
                    return 0.0
            return orig_norm(val)

        with unittest.mock.patch.object(act, "_norm_zero", side_effect=fake_norm_zero_sparse):
            with self.assertRaisesRegex(ValueError, "sparse_bytes must be finite and positive"):
                act.plan_sparse_ffn_dispatch(profile, hidden_dim=512, ffn_dim=48, quant_bpw=8.0, kld_measured=0.0)

        def fake_norm_bad_speedup(val: float) -> float:
            return 0.5 if val == 16384.0 else orig_norm(val)

        with unittest.mock.patch.object(act, "_norm_zero", side_effect=fake_norm_bad_speedup):
            with self.assertRaisesRegex(ValueError, "predicted_ffn_speedup must be finite and >= 1.0"):
                act.plan_sparse_ffn_dispatch(profile, hidden_dim=512, ffn_dim=48, quant_bpw=8.0, kld_measured=0.0)


class TestCli(unittest.TestCase):
    def _run(self, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(MODULE_PATH), *args], input=stdin, capture_output=True, text=True, timeout=30)

    def test_cli_roundtrips_and_error_exit2(self) -> None:
        proc = self._run("profile", "--json", stdin=json.dumps(_relu_layers()))
        self.assertEqual((proc.returncode, json.loads(proc.stdout)["schema"]), (0, act.SCHEMA))
        proc_plain = self._run("profile", stdin=json.dumps(_relu_layers()))
        self.assertEqual(proc_plain.returncode, 0)
        self.assertIn("scalar=", proc_plain.stdout)

        profile = _make_profile(_relu_layers(dim=64))
        proc_plan = self._run("plan", "--json", "--hidden-dim", "512", "--ffn-dim", "1024", "--quant-bpw", "4.0", "--kld-measured", "0.01", stdin=json.dumps(profile))
        self.assertEqual((proc_plan.returncode, json.loads(proc_plan.stdout)["gate_status"]), (0, act.GATE_PASS))

        proc_unv = self._run("plan", "--json", "--hidden-dim", "512", "--ffn-dim", "1024", "--quant-bpw", "4.0", stdin=json.dumps(profile))
        self.assertEqual(proc_unv.returncode, 0)
        self.assertIn(act.GATE_UNVERIFIED_OPT_IN, proc_unv.stdout)

        proc_kld = self._run("plan", "--json", "--hidden-dim", "512", "--ffn-dim", "1024", "--quant-bpw", "4.0", "--kld-measured", "1.5", "--kld-max", "0.02", stdin=json.dumps(profile))
        self.assertEqual((proc_kld.returncode, json.loads(proc_kld.stdout)["gate_status"], json.loads(proc_kld.stdout)["enabled_layers"]), (0, act.GATE_KLD_FAILED, 0))

        bad_payloads = {
            "bad_obj": '{"bad": 1}', "not_json": "not json", "empty": "[]",
            "duplicate_keys": '{"a": 1, "a": 2}', "nan": "[[NaN]]",
            "overflow_1e400": "[[1e400]]", "bom": "\ufeff[[0.0]]",
            "depth_20000": "[" * 20000 + "]" * 20000,
        }
        for name, payload in bad_payloads.items():
            with self.subTest(case=name):
                p = self._run("profile", "--json", stdin=payload)
                self.assertEqual((p.returncode, p.stderr.startswith("ERROR: "), len(p.stderr.strip().splitlines()), "Traceback" in p.stderr, p.stdout), (2, True, 1, False, ""))

        with unittest.mock.patch.object(sys, "stdin", io.StringIO('{"a": 1}')):
            self.assertEqual(act.main(["profile", "--json"]), 2)


if __name__ == "__main__":
    unittest.main()
