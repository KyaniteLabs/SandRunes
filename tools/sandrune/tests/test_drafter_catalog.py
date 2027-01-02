#!/usr/bin/env python3
"""Unit tests for tools/sandrune/drafter_catalog.py (SP-08)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import drafter_catalog as dc  # noqa: E402


def _gguf(path: Path, arch: str | None = None, name: str | None = None) -> None:
    meta = {k: v for k, v in (("general.architecture", arch), ("general.name", name)) if v is not None}
    _ts.write_synthetic_gguf(path, metadata=meta)


class TestCatalogSchemaAndMatching(unittest.TestCase):
    def test_schema_families_entries_and_targets(self) -> None:
        self.assertEqual(dc.SCHEMA, "sandrune.drafter_catalog_sp08.v1")
        self.assertEqual(dc.DRAFTER_FAMILIES, ("draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark", "draft-lilicorr", "draft-mtp", "draft-simple"))
        for family in dc.DRAFTER_FAMILIES:
            entries = dc.entries_for_family(family)
            self.assertTrue(len(entries) >= 1 and all(e.drafter_id == family for e in entries))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.entries_for_family("draft-bogus")
        self.assertGreaterEqual(len(dc.CATALOG_ENTRIES), len(dc.DRAFTER_FAMILIES))
        seen: set[tuple[str, str]] = set()
        for e in dc.CATALOG_ENTRIES:
            key = (e.drafter_id, e.target_model)
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual((e.spec_type, e.target_arch, set(e.expected_accept_rate), e.supports_vocab_cap),
                             (e.drafter_id, dc.TARGET_MODELS[e.target_model].arch, set(dc.TASK_CLASSES), e.drafter_id in dc.VOCAB_CAP_FAMILIES))
            self.assertTrue(e.target_model in dc.TARGET_MODELS and e.recommended_quant in dc.KNOWN_QUANTS and e.recommended_n_max >= 1 and e.est_size_gib > 0.0 and e.draft_cost_ratio >= 0.0 and e.vocab_size <= e.target_vocab_size)
            self.assertTrue(all(0.0 < a < 1.0 for a in e.expected_accept_rate.values()))
            fl = e.recommended_flags
            self.assertTrue(len(fl) % 2 == 0 and all(f.startswith("--") for f in fl[0::2]))
            self.assertEqual((fl[fl.index("--spec-type") + 1], fl[fl.index("--spec-draft-n-max") + 1]), (e.spec_type, str(e.recommended_n_max)))
        for name, arch in (("Qwen4-35B-A3B", "qwen4exp"), ("Qwen3-4B", "qwen3"), ("Qwen3-8B", "qwen3"), ("Qwen3-32B", "qwen3"), ("Llama-3.1-8B", "llama"), ("Cascade-3-30B-A3B", "afmoe"), ("MiniCPM5-15B-A2.5B", "minicpm5_moe")):
            t = dc.TARGET_MODELS[name]
            self.assertTrue(t.arch == arch and t.vocab_size > 0 and t.ref_size_gib > 0.0 and any(e.target_model == name for e in dc.CATALOG_ENTRIES))

    def test_matching_validation_and_determinism(self) -> None:
        self.assertEqual({e.target_model for e in dc.catalog_entries_for("Qwen3-8B")}, {"Qwen3-8B"})
        self.assertEqual({e.target_model for e in dc.catalog_entries_for("qwen3")}, {"Qwen3-4B", "Qwen3-8B", "Qwen3-32B"})
        self.assertEqual({e.drafter_id for e in dc.catalog_entries_for("cascade-3")}, {"draft-dflash", "draft-dflash2", "draft-dspark"})
        self.assertEqual(dc.catalog_entries_for("No Such Model"), [])
        for bad in ("", "   ", 123):
            with self.assertRaises(dc.DrafterCatalogError):
                dc.catalog_entries_for(bad)  # type: ignore[arg-type]
        best = dc.best_entry_for("Qwen3-8B", "code")
        self.assertTrue(best.drafter_id in dc.DRAFTER_FAMILIES and best == dc.best_entry_for("Qwen3-8B", "code"))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.best_entry_for("Qwen3-8B", "legal")


class TestSidecarDetection(unittest.TestCase):
    def test_naming_conventions_exclusions_and_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "Qwen3-8B-Q4_K_M.gguf"
            target.write_bytes(b"\x00")
            exp = {"Qwen3-8B-Q4_K_M.draft-eagle3.gguf": "draft-eagle3", "Qwen3-8B-Q4_K_M-eagle3-draft.gguf": "draft-eagle3",
                   "Qwen3-8B-Q4_K_M.mtp.q8_0.gguf": "draft-mtp", "qwen3-8b-q4_k_m.dflash2.q8_0.gguf": "draft-dflash2", "Qwen3-8B-Q4_K_M.draft.gguf": None}
            for fn in exp:
                (d / fn).write_bytes(b"\x00")
            matches = dc.detect_sidecar_drafters(target)
            self.assertEqual({m.path.name: m.drafter_id for m in matches}, exp)
            unres = [m for m in matches if m.path.name == "Qwen3-8B-Q4_K_M.draft.gguf"]
            self.assertTrue(len(unres) == 1 and not unres[0].resolved and unres[0].spec_type is None)
            self.assertEqual(len(dc.detect_sidecar_drafters(target, [d, d])), len(matches))
            self.assertEqual([m.path.name for m in matches], [m.path.name for m in dc.detect_sidecar_drafters(target)])
            q4 = d / "Qwen4-35B-A3B-REAP-E176-Healed-16GB.gguf"
            q4.write_bytes(b"\x00")
            for fn in ("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "dflash2-Qwen3.8-27B-Q8_0.gguf"):
                (d / fn).write_bytes(b"\x00")
            q4m = dc.detect_sidecar_drafters(q4)
            self.assertEqual([(m.path.name, m.spec_type) for m in q4m], [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2")])

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t = d / "model.gguf"
            for fn in ("model.gguf", "model.gguf.bak", "other-target.draft-eagle3.gguf", "unrelated.gguf", "model.notes.gguf"):
                (d / fn).write_bytes(b"\x00")
            self.assertEqual(dc.detect_sidecar_drafters(t), [])
            sh = d / "model-00001-of-00003.gguf"
            sh.write_bytes(b"\x00")
            (d / "model-00002-of-00003.gguf").write_bytes(b"\x00")
            self.assertEqual(dc.detect_sidecar_drafters(sh), [])
            mc = d / "MiniCPM5-15B-A2.5B-IQ4_XS-00001-of-00002.gguf"
            for fn in (mc.name, "MiniCPM5-15B-A2.5B-IQ4_XS-00002-of-00002.gguf", "MiniCPM5-15B-A2.5B-IQ4_XS.draft-mtp.gguf"):
                (d / fn).write_bytes(b"\x00")
            mm = dc.detect_sidecar_drafters(mc, [d / "nope", d / "also-missing", d])
            self.assertEqual([(m.drafter_id, m.path.name) for m in mm], [("draft-mtp", "MiniCPM5-15B-A2.5B-IQ4_XS.draft-mtp.gguf")])
            empty_stem = d / "-00001-of-00002.gguf"
            empty_stem.write_bytes(b"\x00")
            (d / "-eagle3-draft.gguf").write_bytes(b"\x00")
            self.assertEqual(dc.detect_sidecar_drafters(empty_stem), [])

    def test_invalid_inputs_control_chars_and_canonical_tokens(self) -> None:
        for args in (("x.gguf",), (Path("a\nb.gguf"),), (Path("."),), (Path("a.gguf"), ["somewhere"])):
            with self.assertRaises(dc.DrafterCatalogError):
                dc.detect_sidecar_drafters(*args)  # type: ignore[arg-type]
        for ch in ("\n", "\x7f", "\x80", "\x85", "\x9f", "\u202a", "\u202e", "\u2066", "\u2069"):
            with self.assertRaises(dc.DrafterCatalogError):
                dc.detect_sidecar_drafters(Path(f"/tmp/bad{ch}dir/model.gguf"))
            with self.assertRaises(dc.DrafterCatalogError):
                dc.detect_sidecar_drafters(Path("/tmp/ok/model.gguf"), [Path(f"/tmp/bad{ch}dir/sub")])
            with self.assertRaises(dc.DrafterCatalogError):
                dc.build_conversion_plan(f"org/bad{ch}model", "draft-eagle3")
        for e in dc.CATALOG_ENTRIES:
            suffix = f".{e.drafter_id.removeprefix('draft-')}.{e.recommended_quant}.gguf"
            slug = e.sidecar_filename[: len(e.sidecar_filename) - len(suffix)]
            self.assertEqual(dc._resolve_sidecar_token(e.sidecar_filename[len(slug) + 1 : -5]), e.drafter_id)
            self.assertRegex(slug, r"^[a-z0-9][a-z0-9-]*$")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t, entry = d / "qwen3-8b.gguf", dc.best_entry_for("Qwen3-8B", "code")
            t.write_bytes(b"\x00")
            (d / entry.sidecar_filename).write_bytes(b"\x00")
            m = dc.detect_sidecar_drafters(t)
            self.assertEqual([(x.drafter_id, x.resolved, x.source) for x in m], [(entry.drafter_id, True, "name")])
        for tok, exp in (("eagle3.q8_0", "draft-eagle3"), ("eagle3.iq4_xs", "draft-eagle3"), ("eagle3.q4_k_m", "draft-eagle3"),
                         ("dflash2.q6_k", "draft-dflash2"), ("mtp.f16", "draft-mtp"), ("simple.bf16", "draft-simple"),
                         ("eagle3.mxfp4", "draft-eagle3"), ("draft-eagle3.q8_0", "draft-eagle3"), ("eagle3.q8_0.draft", "draft-eagle3"),
                         ("eagle3.draft.q8_0", "draft-eagle3"), ("eagle3_draft", "draft-eagle3"), ("draft_eagle3", "draft-eagle3"),
                         ("draft", dc._UNRESOLVED), ("draft.q8_0", dc._UNRESOLVED), ("draft-f16", dc._UNRESOLVED)):
            self.assertEqual(dc._resolve_sidecar_token(tok), exp, tok)
        for bad in ("eagle3.q4_not_a_quant", "eagle3.q9.extra", "eagle3.iq4_fake", "eagle3.f16.foo", "draft-eagle3.q4_not_a_quant",
                    "draft-eagle3.f16.foo", "eagle3.q8_0.extra", "eagle3..q8_0", "eagle3.q4", "eagle3.iq4", "draft.", "draft.q8_0.extra", "draft.q4_not_a_quant"):
            self.assertIsNone(dc._resolve_sidecar_token(bad), bad)

    @unittest.skipIf(dc.rc is None, "roofline_ceiling not importable")
    def test_header_fallback_resolution(self) -> None:
        for fname, arch, exp_id in (("qwen3-32b.draft.gguf", "eagle3", "draft-eagle3"), ("qwen3-32b.draft.q8_0.gguf", "dflash2", "draft-dflash2")):
            with self.subTest(fname=fname), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                t = d / "qwen3-32b.gguf"
                t.write_bytes(b"\x00")
                _gguf(d / fname, arch=arch)
                m = dc.detect_sidecar_drafters(t)
                self.assertEqual([(x.drafter_id, x.resolved, x.source) for x in m], [(exp_id, True, "gguf-header")])
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t, cor, junk = d / "qwen3-32b.gguf", d / "qwen3-32b-dflash.gguf", d / "qwen3-32b.draft.gguf"
            t.write_bytes(b"\x00")
            cor.write_bytes(b"GGUF\x01\x00")
            junk.write_bytes(b"not-a-gguf-header")
            by_name = {m.path.name: m for m in dc.detect_sidecar_drafters(t)}
            self.assertTrue(by_name[cor.name].drafter_id == "draft-dflash" and by_name[junk.name].drafter_id is None and not by_name[junk.name].resolved)


class TestFitEstimator(unittest.TestCase):
    def setUp(self) -> None:
        self.eagle3_q8b = next(e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-eagle3" and e.target_model == "Qwen3-8B")
        self.mtp_qwen4 = next(e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-mtp" and e.target_model == "Qwen4-35B-A3B")

    def test_fit_math_and_task_ordering(self) -> None:
        fit = dc.estimate_drafter_fit(4.95, 8.0, 16.0, self.eagle3_q8b, "code")
        self.assertTrue(fit["fits"])
        self.assertAlmostEqual(fit["total_vram_gib"], 4.95 + self.eagle3_q8b.est_size_gib, places=9)
        self.assertAlmostEqual(fit["vram_headroom_gib"], 16.0 - fit["total_vram_gib"], places=9)
        self.assertFalse(dc.estimate_drafter_fit(4.95, 8.0, 4.95 + self.eagle3_q8b.est_size_gib - 0.01, self.eagle3_q8b)["fits"])
        exact = dc.estimate_drafter_fit(4.95, 8.0, 4.95 + self.eagle3_q8b.est_size_gib, self.eagle3_q8b)
        self.assertEqual((exact["fits"], exact["vram_headroom_gib"]), (True, 0.0))

        self.assertEqual(dc.VERIFY_OVERHEAD, 1.15)
        f2 = dc.estimate_drafter_fit(10.26, 8.0, 16.0, self.mtp_qwen4, "code")
        exp_tpp = 1.0 + sum(0.55 ** k for k in range(1, 5))
        exp_net = exp_tpp * 8.0 / (dc.VERIFY_OVERHEAD + 4 * self.mtp_qwen4.draft_cost_ratio)
        self.assertAlmostEqual(f2["tokens_per_pass"], exp_tpp, places=12)
        self.assertAlmostEqual(f2["tokens_per_pass"], 2.11038125, places=9)
        self.assertAlmostEqual(f2["net_tps"], exp_net, places=12)
        self.assertAlmostEqual(f2["speedup"], exp_net / 8.0, places=12)
        self.assertEqual((f2["n_max"], f2["accept_rate"]), (4, 0.55))

        sp = {t: dc.estimate_drafter_fit(4.95, 8.0, 16.0, self.eagle3_q8b, t)["speedup"] for t in dc.TASK_CLASSES}
        self.assertTrue(sp["code"] > sp["json"] > sp["chat"])
        lili = next(e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-lilicorr")
        self.assertGreater(dc.estimate_drafter_fit(4.95, 8.0, 16.0, lili, "json")["speedup"], dc.estimate_drafter_fit(4.95, 8.0, 16.0, lili, "code")["speedup"])

    def test_fail_closed_numeric_overflow_and_bad_entries(self) -> None:
        good = (10.26, 8.0, 16.0, self.mtp_qwen4, "code")
        for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, False, "8", None, [8]):
            for slot in range(3):
                args = list(good)
                args[slot] = bad
                with self.assertRaises(dc.DrafterCatalogError):
                    dc.estimate_drafter_fit(*args)
        for args in ((10.26, 8.0, 16.0, {"drafter_id": "x"}, "code"), (*good[:-1], "sql"), (*good[:-1], True),
                     (10**400, 8.0, 16.0, self.mtp_qwen4, "code"), (10.0, 1e308, 16.0, self.mtp_qwen4, "code"),
                     (1e308, 8.0, 1e308, dataclasses.replace(self.mtp_qwen4, est_size_gib=1e308), "code"),
                     (10.0, 8.0, 16.0, dataclasses.replace(self.mtp_qwen4, recommended_n_max=10**400), "code")):
            with self.assertRaises(dc.DrafterCatalogError):
                dc.estimate_drafter_fit(*args)  # type: ignore[arg-type]
        with self.assertRaises(dc.DrafterCatalogError):
            dc._positive_finite(10**400, "huge")
        bad_fields = (
            ("est_size_gib", (0.0, -1.0, float("nan"), True, 10**400)),
            ("draft_cost_ratio", (0.0, float("inf"), False)),
            ("expected_accept_rate", (None, {}, {"code": 0.0}, {"code": 1.0}, {"code": 1.2}, {"code": float("nan")}, {"code": float("inf")}, {"code": True}, {"code": "0.5"})),
            ("recommended_n_max", (0, -2, True, False, 2.5, "4", None)),
        )
        for field, vals in bad_fields:
            for v in vals:
                with self.subTest(field=field, val=v), self.assertRaises(dc.DrafterCatalogError):
                    dc.estimate_drafter_fit(4.95, 8.0, 16.0, dataclasses.replace(self.eagle3_q8b, **{field: v}), "code")  # type: ignore[arg-type]


class TestConversionPlanAndCLI(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        ob, eb = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(ob), contextlib.redirect_stderr(eb):
            rc = dc.main(argv)
        return rc, ob.getvalue(), eb.getvalue()

    def test_conversion_plans_and_rejections(self) -> None:
        p1 = dc.build_conversion_plan("org/qwen3-8b-eagle3", "draft-eagle3")
        self.assertEqual(p1, dc.build_conversion_plan("org/qwen3-8b-eagle3", "draft-eagle3"))
        self.assertEqual((p1["source_kind"], len(p1["steps"]), p1["steps"][0][:2], p1["steps"][1][0], p1["steps"][1][-1]),
                         ("hf_repo", 2, ["python3", dc.CONVERT_SCRIPT], dc.QUANTIZE_BIN, "q8_0"))
        self.assertTrue(p1["steps"][1][2].endswith(".eagle3.q8_0.gguf") and p1["staged_f16_path"] == p1["steps"][0][p1["steps"][0].index("--outfile") + 1])
        pg = dc.build_conversion_plan(Path("/models/qwen3-8b.draft.f16.gguf"), "draft-eagle3", "q6_K")
        self.assertEqual((pg["source_kind"], len(pg["steps"]), pg["staged_f16_path"], pg["out_path"]), ("gguf", 1, None, "/models/qwen3-8b.eagle3.q6_K.gguf"))
        self.assertEqual((dc._resolve_sidecar_token("eagle3.q6_k"), dc.build_conversion_plan("my-drafter.gguf", "draft-simple")["out_path"]), ("draft-eagle3", "my-drafter.simple.q8_0.gguf"))
        for ok in ("org/model", "/abs/models/draft.gguf", Path("/abs/x.gguf"), "models/drafts/f16.gguf"):
            self.assertIn(dc.build_conversion_plan(ok, "draft-dspark")["source_kind"], ("hf_repo", "hf_dir", "gguf"))
        bad_calls = (
            ("org/model", "draft-bogus"), ("org/model", "eagle3-unqualified"), ("org/model", "draft-mtp", "q9_bogus"),
            ("org/model", "draft-mtp", "q8\n0"), ("qwen3-8b.eagle3.q8_0.gguf", "draft-eagle3", "q8_0"),
            ("/models/qwen3-8b.eagle3.f16.gguf", "draft-eagle3", "f16"), ("org/model", "draft-eagle3", "f16"),
            *((s, "draft-mtp") for s in ("", "   ", "../escape.gguf", "org/../model", "./x.gguf", "a\nb.gguf", "a\tb.gguf", "a\\b.gguf", "a\x00b.gguf", "a\x7fb.gguf", "just-a-name", 123, None, "org//model", "org/./model", Path("up/../../down.gguf"), "-evil.gguf", "--outfile=/tmp/pwn", "org/-foo", "/models/-evil.gguf", "-org/model", "org/model/-sub")),
        )
        for args in bad_calls:
            with self.subTest(args=args), self.assertRaises(dc.DrafterCatalogError):
                dc.build_conversion_plan(*args)  # type: ignore[arg-type]

    def test_cli_roundtrips_errors_and_nan_guard(self) -> None:
        rc, out, _ = self._run(["--json", "list"])
        doc = json.loads(out)
        self.assertEqual((rc, doc["schema"], doc["families"], len(doc["entries"])), (0, dc.SCHEMA, list(dc.DRAFTER_FAMILIES), len(dc.CATALOG_ENTRIES)))
        for f in ("drafter_id", "spec_type", "target_arch", "vocab_size", "recommended_quant", "est_size_gib", "expected_accept_rate", "recommended_n_max", "supports_vocab_cap", "recommended_flags"):
            self.assertIn(f, doc["entries"][0])
        self.assertTrue(all(e["drafter_id"] == "draft-lilicorr" for e in json.loads(self._run(["--json", "list", "--family", "draft-lilicorr", "--target", "qwen3"])[1])["entries"]))
        self.assertIn("draft-mtp", self._run(["list", "--family", "draft-mtp"])[1])

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _gguf(d / "qwen3-8b-q4_k_m.gguf", arch="qwen3", name="Qwen3-8B")
            (d / "qwen3-8b-q4_k_m.draft-eagle3.gguf").write_bytes(b"\x00" * 2048)
            (d / "qwen3-8b-q4_k_m.draft.gguf").write_bytes(b"\x00")
            rc, out, _ = self._run(["--json", "match", str(d / "qwen3-8b-q4_k_m.gguf"), "--search-dir", str(d), "--vram", "16", "--target-tps", "10", "--task", "code"])
            md = json.loads(out)
            names = {Path(s["path"]).name: s for s in md["sidecars"]}
            self.assertTrue(rc == 0 and md["schema"] == dc.SCHEMA and md["entries"] and all(e["target_arch"] == "qwen3" for e in md["entries"]) and md["fits"])
            self.assertTrue(names["qwen3-8b-q4_k_m.draft-eagle3.gguf"]["drafter_id"] == "draft-eagle3" and names["qwen3-8b-q4_k_m.draft.gguf"]["drafter_id"] is None and not names["qwen3-8b-q4_k_m.draft.gguf"]["resolved"])
            self.assertTrue(all(f["schema"] == dc.SCHEMA and f["task_class"] == "code" for f in md["fits"].values()))

        self.assertTrue("FITS" in (m1 := self._run(["match", "Qwen3-8B", "--vram", "6.0"])[1]) and "OVER BUDGET" not in m1)
        self.assertTrue("OVER BUDGET" in (m2 := self._run(["match", "Qwen3-8B", "--vram", "5.4"])[1]) and "FITS" not in m2)
        self.assertEqual([e["drafter_id"] for e in json.loads(self._run(["--json", "match", "MiniCPM5-15B-A2.5B"])[1])["entries"]], ["draft-mtp"])
        pd = json.loads(self._run(["--json", "plan", "Qwen4-35B-A3B", "--task", "code", "--vram", "16"])[1])
        self.assertTrue(pd["schema"] == dc.SCHEMA and pd["fit"]["fits"] and pd["fit"]["drafter_id"] == pd["entry"]["drafter_id"] and pd["conversion"]["out_quant"] == "q8_0" and pd["conversion"]["steps"][-1][-1] == "q8_0")
        pd2 = json.loads(self._run(["--json", "plan", "Qwen4-35B-A3B", "--spec-type", "draft-mtp", "--source", "org/qwen4-mtp", "--out-quant", "q6_K"])[1])
        self.assertEqual((pd2["entry"]["drafter_id"], pd2["conversion"]["source"], len(pd2["conversion"]["steps"])), ("draft-mtp", "org/qwen4-mtp", 2))
        txt = self._run(["plan", "MiniCPM5-15B-A2.5B", "--vram", "9.0", "--target-tps", "12"])[1]
        self.assertTrue("FITS" in txt and "llama-quantize" in txt and "--spec-type draft-mtp" in txt.replace('"', ""))
        for argv in (["match", "Nonexistent-Model"], ["plan", "Nonexistent-Model"], ["plan", "Qwen3-8B", "--spec-type", "draft-mtp"]):
            self.assertEqual(self._run(argv)[0], 1)
        with self.assertRaises(SystemExit) as ctx:
            self._run(["list", "--family", "draft-bogus"])
        self.assertEqual(ctx.exception.code, 2)
        for argv in (
            ["--json", "match", "Qwen3-8B", "--target-size", "0"], ["--json", "plan", "Qwen3-8B", "--target-size", "0"],
            ["--json", "match", "Qwen3-8B", "--target-size", "-1"], ["--json", "plan", "Qwen3-8B", "--vram", "nan"],
            ["--json", "plan", "Qwen3-8B", "--target-tps", "inf"], ["--json", "plan", "Qwen3-8B", "--source", "../evil.gguf"],
            ["--json", "plan", "Qwen3-8B", "--source=-evil.gguf"], ["--json", "plan", "Qwen3-8B", "--source", "org/-foo"],
            ["--json", "plan", "Qwen3-8B", "--out-quant", "bogus"], ["--json", "plan", "Qwen3-8B", "--out-quant", "f16"],
        ):
            rc, out, err = self._run(argv)
            self.assertTrue(rc == 2 and out == "" and "ERROR:" in err and "Traceback" not in err, f"{argv}: {rc} {err!r}")
        src = Path(dc.__file__).read_text(encoding="utf-8")
        self.assertEqual((src.count("json.dumps("), src.count("allow_nan=False")), (3, 3))


class TestSpeculativeGatesTreeNodesAndSp09(unittest.TestCase):
    def test_minicpmo55_dspark_and_selfforge12b_mtp_entries(self) -> None:
        mc = dc.TARGET_MODELS["MiniCPM-o-5.5"]
        self.assertEqual((mc.arch, mc.vocab_size), ("qwen35moe", 248168))
        mc_entries = dc.catalog_entries_for("MiniCPM-o-5.5")
        self.assertEqual([e.drafter_id for e in mc_entries], ["draft-dspark"])
        self.assertIn("openbmb/MiniCPM-o-5_5-VL-only-DSpark", mc_entries[0].receipt)

        sf = dc.TARGET_MODELS["SelfForge-12B-Dense"]
        self.assertEqual((sf.arch, sf.vocab_size), ("gemma4", 262144))
        sf_entries = dc.catalog_entries_for("SelfForge-12B-Dense")
        self.assertEqual([e.drafter_id for e in sf_entries], ["draft-mtp"])
        self.assertAlmostEqual(sf_entries[0].est_size_gib, 0.43, places=2)

    def test_bandwidth_gate_lora_guard_tree_nodes_and_sp09(self) -> None:
        for bw in (32.0, 60.0, 84.1):
            p_moe = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=bw, is_uma=True)
            self.assertFalse(p_moe["enabled"])
            self.assertFalse(p_moe["auto_recommend"])
            self.assertEqual((p_moe["gate"], p_moe["flags"]), ("type1_bw_wall_below_100gbs", []))
            p_loop = dc.plan_speculative_draft("inkling2_loop", host_bw_gbs=bw, is_uma=True)
            self.assertFalse(p_loop["enabled"])
            self.assertEqual(p_loop["gate"], "type1_bw_wall_below_100gbs")

        p_exp = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=60.0, is_uma=True, explicit_request=True, spec_type="draft-dflash2", target_example="llama-speculative-simple")
        self.assertTrue(p_exp["enabled"])
        self.assertIn("--spec-draft-tree-nodes", p_exp["flags"])

        for bw in (120.0, 166.9, 247.12):
            pm = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=bw, is_uma=(bw < 200.0), spec_type="draft-dflash2", target_example="llama-speculative-simple")
            self.assertTrue(pm["enabled"] and pm["auto_recommend"])
            self.assertEqual((pm["n_max"], pm["p_min"], pm["tree_nodes"], pm["verify_tokens_bound"]), (3, 0.55, 4, 5))
            fl = pm["flags"]
            self.assertEqual(fl[fl.index("--spec-draft-n-max") + 1], "3")
            self.assertEqual(fl[fl.index("--spec-draft-p-min") + 1], "0.55")
            self.assertEqual(fl[fl.index("--spec-draft-tree-nodes") + 1], "4")

        pd = dc.plan_speculative_draft("Qwen3-8B", host_bw_gbs=166.9, is_uma=True, spec_type="draft-dflash2", target_example="llama-speculative-simple")
        self.assertTrue(pd["enabled"] and not pd["is_moe"])
        self.assertEqual((pd["tree_nodes"], pd["verify_tokens_bound"]), (8, 9))
        self.assertEqual(pd["flags"][pd["flags"].index("--spec-draft-tree-nodes") + 1], "8")
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, target_example="llama-speculative-simple"), 4)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen3", host_bw_gbs=166.9, target_example="llama-speculative-simple"), 8)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=60.0, target_example="llama-speculative-simple"), 0)

        pl = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, spec_type="draft-dflash2", lora_active=True)
        self.assertFalse(pl["enabled"])
        self.assertTrue(pl["suppressed_lora_mismatch"])
        self.assertEqual((pl["gate"], pl["flags"]), ("lora_drafter_mismatch", []))
        self.assertTrue(any("9.9%" in a and "13.90 -> 7.84 tok/s" in a for a in pl["advisories"]))

        pl_ok = dc.plan_speculative_draft(
            "Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, spec_type="draft-dflash2",
            lora_active=True, lora_adapted_drafter=True,
        )
        self.assertTrue(pl_ok["enabled"] and not pl_ok["suppressed_lora_mismatch"])

        for vocab in (248168, 262144):
            g = dc.build_sp09_vocab_guidance(vocab, spec_type="draft-mtp")
            self.assertTrue(g["large_vocab"] and g["applies_to_drafter"])
            self.assertEqual(
                (g["recommended_draft_vocab_limit"], g["env_hint"], g["cli_flags"]),
                (32768, "SANDRUNE_DRAFT_VOCAB_LIMIT=32768", ["--draft-vocab-limit", "32768"]),
            )
            self.assertGreater(g["head_traffic_savings_pct"], 86.0)


class TestTreeNodesExampleGuard(unittest.TestCase):
    """#505: --spec-draft-tree-nodes is consumed only by llama-speculative-simple."""

    TREE_CONSUMERS = (
        "llama-speculative-simple",
        "./build-sandrune/bin/llama-speculative-simple",
        "LLAMA-SPECULATIVE-SIMPLE",
        "llama-speculative-simple.exe",
        r"C:\build\bin\Release\llama-speculative-simple.exe",
        "LLAMA-SPECULATIVE-SIMPLE.EXE",
    )

    def test_server_and_non_tree_binaries_suppress_tree_nodes_and_advise(self) -> None:
        self.assertEqual(dc.DEFAULT_TARGET_EXAMPLE, "llama-server")
        self.assertEqual(dc.TREE_NODES_EXAMPLES, frozenset({"llama-speculative-simple"}))
        for target, bw, planned in (("Qwen4-35B-A3B", 166.9, 4), ("Qwen3-8B", 166.9, 8)):
            for ex in (None, "llama-server", r"C:\bin\llama-server.exe", "llama-cli", "llama-speculative", r"C:\bin\llama-speculative.exe"):
                with self.subTest(target=target, target_example=ex):
                    kw = {} if ex is None else {"target_example": ex}
                    p = dc.plan_speculative_draft(target, host_bw_gbs=bw, is_uma=True, spec_type="draft-dflash2", **kw)
                    self.assertTrue(p["enabled"])
                    self.assertEqual((p["tree_nodes"], p["tree_nodes_planned"]), (0, planned))
                    self.assertEqual(p["verify_tokens_bound"], 1 + p["n_max"])
                    self.assertNotIn("--spec-draft-tree-nodes", p["flags"])
                    adv = [a for a in p["advisories"] if "tree_nodes_server_unsupported" in a]
                    self.assertEqual(len(adv), 1)
                    self.assertIn("llama-speculative-simple", adv[0])
                    self.assertIn("#490", adv[0])
                    self.assertIn(str(planned), adv[0])
                    self.assertIn("linear draft verification", adv[0])

        p_exp = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=60.0, is_uma=True, explicit_request=True, spec_type="draft-dflash2")
        self.assertTrue(p_exp["enabled"])
        self.assertEqual((p_exp["tree_nodes"], p_exp["tree_nodes_planned"]), (0, 4))
        self.assertNotIn("--spec-draft-tree-nodes", p_exp["flags"])
        self.assertTrue(any("tree_nodes_server_unsupported" in a for a in p_exp["advisories"]))

    def test_speculative_simple_preserves_tree_nodes_across_platforms(self) -> None:
        for ex in self.TREE_CONSUMERS:
            with self.subTest(target_example=ex):
                p = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, spec_type="draft-dflash2", target_example=ex)
                self.assertTrue(p["enabled"])
                self.assertEqual((p["tree_nodes"], p["tree_nodes_planned"], p["verify_tokens_bound"]), (4, 4, 5))
                self.assertEqual(p["flags"][p["flags"].index("--spec-draft-tree-nodes") + 1], "4")
                self.assertFalse(any("tree_nodes_server_unsupported" in a for a in p["advisories"]))
        dense = dc.plan_speculative_draft("Qwen3-8B", host_bw_gbs=166.9, is_uma=True, spec_type="draft-dflash2", target_example="llama-speculative-simple")
        self.assertEqual((dense["tree_nodes"], dense["verify_tokens_bound"]), (8, 9))

    def test_plan_dflash2_tree_nodes_example_gate_and_validation(self) -> None:
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9), 0)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, target_example="llama-speculative-simple"), 4)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, target_example=r"C:\bin\llama-speculative-simple.exe"), 4)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen3", host_bw_gbs=166.9, target_example="llama-speculative-simple"), 8)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen3", host_bw_gbs=166.9, target_example="llama-speculative"), 0)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=60.0, target_example="llama-speculative-simple"), 0)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen3", host_bw_gbs=166.9, spec_type="draft-mtp", target_example="llama-speculative-simple"), 0)
        self.assertTrue(dc.tree_nodes_supported("./bin/llama-speculative-simple"))
        self.assertTrue(dc.tree_nodes_supported(r"C:\bin\llama-speculative-simple.exe"))
        self.assertFalse(dc.tree_nodes_supported("llama-speculative"))
        self.assertFalse(dc.tree_nodes_supported("llama-server"))
        self.assertFalse(dc.tree_nodes_supported("llama-cli"))
        for bad in ("", "   ", None, 123, "llama-server\n", "llama\x7fserver", "/", "./bin/", r"C:\bin\\", ".", "..", ".exe"):
            calls = (
                lambda: dc.tree_nodes_supported(bad),
                lambda: dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, target_example=bad),
                lambda: dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, spec_type="draft-dflash2", target_example=bad),
            )
            for i, call in enumerate(calls):
                with self.subTest(bad=bad, call=i), self.assertRaises(dc.DrafterCatalogError):
                    call()

    def test_catalog_entry_flags_stay_server_safe(self) -> None:
        for e in dc.CATALOG_ENTRIES:
            self.assertNotIn("--spec-draft-tree-nodes", e.recommended_flags)
            self.assertTrue(len(e.recommended_flags) % 2 == 0 and all(f.startswith("--") for f in e.recommended_flags[0::2]))
        dflash2 = [e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-dflash2"]
        self.assertTrue(dflash2)
        for e in dflash2:
            self.assertIn("--spec-draft-p-min", e.recommended_flags)
            fit = dc.estimate_drafter_fit(dc.TARGET_MODELS[e.target_model].ref_size_gib, 8.0, 64.0, e, task_class="code")
            self.assertNotIn("--spec-draft-tree-nodes", fit["recommended_flags"])


class TestMoeOffloadDraftCap(unittest.TestCase):
    """arxiv:2612.47734: offload-aware DFlash2 tree/draft caps for partially offloaded MoE experts."""

    _MOE_KW = {"spec_type": "draft-dflash2", "target_example": "llama-speculative-simple"}

    def test_backward_compat_omitting_new_kwargs(self) -> None:
        base = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, **self._MOE_KW)
        self.assertEqual(base, dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, experts_offloaded=False, n_cpu_moe=0, **self._MOE_KW))
        self.assertEqual((base["tree_nodes"], base["tree_nodes_planned"], base["n_max"], base["verify_tokens_bound"]), (4, 4, 3, 5))
        self.assertFalse(any("moe_offload_draft_cap" in a for a in base["advisories"]))
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, target_example="llama-speculative-simple"), dc.DFLASH2_TREE_NODES_MOE)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen3", host_bw_gbs=166.9, target_example="llama-speculative-simple"), dc.DFLASH2_TREE_NODES_DENSE)

    def test_gpu_resident_moe_keeps_full_tree_and_draft(self) -> None:
        p = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, **self._MOE_KW)
        self.assertEqual((p["tree_nodes"], p["n_max"], p["verify_tokens_bound"]), (dc.DFLASH2_TREE_NODES_MOE, 3, 1 + dc.DFLASH2_TREE_NODES_MOE))
        self.assertEqual(p["flags"][p["flags"].index("--spec-draft-tree-nodes") + 1], str(dc.DFLASH2_TREE_NODES_MOE))
        self.assertFalse(any("moe_offload_draft_cap" in a for a in p["advisories"]))

    def test_offloaded_moe_caps_tree_nodes_and_draft(self) -> None:
        for kw in ({"experts_offloaded": True}, {"n_cpu_moe": 12}):
            with self.subTest(**kw):
                p = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, is_uma=True, **self._MOE_KW, **kw)
                self.assertEqual((p["tree_nodes"], p["tree_nodes_planned"]), (dc.DFLASH2_TREE_NODES_MOE_OFFLOAD, dc.DFLASH2_TREE_NODES_MOE_OFFLOAD))
                self.assertEqual(p["verify_tokens_bound"], 1 + dc.DFLASH2_TREE_NODES_MOE_OFFLOAD)
                self.assertEqual(p["flags"][p["flags"].index("--spec-draft-tree-nodes") + 1], str(dc.DFLASH2_TREE_NODES_MOE_OFFLOAD))
                self.assertLessEqual(p["n_max"], dc.DFLASH2_DRAFT_MAX_MOE_OFFLOAD)
                adv = [a for a in p["advisories"] if "moe_offload_draft_cap" in a]
                self.assertEqual(len(adv), 1)
                self.assertIn("arxiv:2612.47734", adv[0])
        self.assertEqual(dc._plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, is_moe=True, spec_type="draft-dflash2", explicit_request=False), dc.DFLASH2_TREE_NODES_MOE)
        self.assertEqual(dc._plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, is_moe=True, spec_type="draft-dflash2", explicit_request=False, n_cpu_moe=1), dc.DFLASH2_TREE_NODES_MOE_OFFLOAD)
        self.assertEqual(dc._plan_dflash2_tree_nodes("llama", host_bw_gbs=166.9, is_moe=True, spec_type="draft-dflash2", explicit_request=False, experts_offloaded=True), dc.DFLASH2_TREE_NODES_MOE_OFFLOAD)
        self.assertEqual(dc._plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=60.0, is_moe=True, spec_type="draft-dflash2", explicit_request=False, experts_offloaded=True), 0)
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=60.0, explicit_request=True, target_example="llama-speculative-simple", experts_offloaded=True), dc.DFLASH2_TREE_NODES_MOE_OFFLOAD)

    def test_draft_cap_respects_draft_min_above_cap(self) -> None:
        self.assertEqual(dc.cap_draft_max_for_moe_offload(1, 8), dc.DFLASH2_DRAFT_MAX_MOE_OFFLOAD)
        self.assertEqual(dc.cap_draft_max_for_moe_offload(3, 3), 3)
        self.assertEqual(dc.cap_draft_max_for_moe_offload(4, 4), 4)
        self.assertEqual(dc.cap_draft_max_for_moe_offload(5, 8), 5)
        for bad in ((0, 4), (-2, 4), (4, 0), (4, -1), (True, 4), (4, True), (2.5, 4), (4, 6.0), ("2", 4), (4, "6"), (None, 4)):
            with self.subTest(bad=bad), self.assertRaises(dc.DrafterCatalogError):
                dc.cap_draft_max_for_moe_offload(*bad)  # type: ignore[arg-type]

    def test_dense_and_gated_plans_unaffected_by_offload_kwargs(self) -> None:
        self.assertEqual(dc.plan_dflash2_tree_nodes("qwen3", host_bw_gbs=166.9, target_example="llama-speculative-simple", experts_offloaded=True, n_cpu_moe=8), dc.DFLASH2_TREE_NODES_DENSE)
        base = dc.plan_speculative_draft("Qwen3-8B", host_bw_gbs=166.9, is_uma=True, **self._MOE_KW)
        self.assertEqual(dc.plan_speculative_draft("Qwen3-8B", host_bw_gbs=166.9, is_uma=True, experts_offloaded=True, n_cpu_moe=8, **self._MOE_KW), base)
        self.assertFalse(base["is_moe"] and any("moe_offload_draft_cap" in a for a in base["advisories"]))
        gated = dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=60.0, is_uma=True, experts_offloaded=True, **self._MOE_KW)
        self.assertEqual(gated, dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=60.0, is_uma=True, **self._MOE_KW))
        self.assertFalse(gated["enabled"])
        self.assertEqual((gated["tree_nodes"], gated["flags"]), (0, []))
        self.assertFalse(any("moe_offload_draft_cap" in a for a in gated["advisories"]))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, experts_offloaded="yes")  # type: ignore[arg-type]
        with self.assertRaises(dc.DrafterCatalogError):
            dc.plan_dflash2_tree_nodes("qwen4exp", host_bw_gbs=166.9, n_cpu_moe=-1)
        with self.assertRaises(dc.DrafterCatalogError):
            dc.plan_speculative_draft("Qwen4-35B-A3B", host_bw_gbs=166.9, n_cpu_moe=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
