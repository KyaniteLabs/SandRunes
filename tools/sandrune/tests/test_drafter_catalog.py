#!/usr/bin/env python3
"""Unit tests for tools/sandrune/drafter_catalog.py (SP-08).

Covers:
  1. Catalog schema, family/target coverage, and entry field contract.
  2. Target matching (exact, case-insensitive substring, per-family filters).
  3. Read-only sidecar detection on temp dirs: naming conventions, sharded
     targets, missing dirs, invalid-input fail-closed, header-based
     resolution of bare `.draft.gguf` sidecars.
  4. VRAM fit pass/fail and the first-order accept-rate speedup math across
     task classes.
  5. Conversion plan validation, determinism, control-char/traversal
     rejection, and plain-argv (shell=False) shape.
  6. CLI `list|match|plan` --json roundtrips and error exit codes.

Run under both normal and -O modes:
  python3 -m unittest tools.sandrune.test_drafter_catalog -v
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import drafter_catalog as dc  # noqa: E402


def _write_minimal_gguf(path: Path, arch: str | None = None, name: str | None = None) -> None:
    """Write a valid minimal GGUF v3 header (no tensors) with string KVs."""
    kvs: list[tuple[str, str]] = []
    if arch is not None:
        kvs.append(("general.architecture", arch))
    if name is not None:
        kvs.append(("general.name", name))
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, v in kvs:
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
    path.write_bytes(bytes(buf))


class TestCatalogSchemaCompleteness(unittest.TestCase):
    """Verify the catalog schema, family/target coverage, and entry contract."""

    def test_schema_and_family_coverage(self) -> None:
        self.assertEqual(dc.SCHEMA, "sandrune.drafter_catalog_sp08.v1")
        self.assertEqual(
            dc.DRAFTER_FAMILIES,
            ("draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark",
             "draft-lilicorr", "draft-mtp", "draft-simple"),
        )
        for family in dc.DRAFTER_FAMILIES:
            entries = dc.entries_for_family(family)
            self.assertGreaterEqual(len(entries), 1, family)
            self.assertTrue(all(e.drafter_id == family for e in entries))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.entries_for_family("draft-bogus")

    def test_entry_field_contract(self) -> None:
        self.assertGreaterEqual(len(dc.CATALOG_ENTRIES), len(dc.DRAFTER_FAMILIES))
        seen: set[tuple[str, str]] = set()
        for e in dc.CATALOG_ENTRIES:
            key = (e.drafter_id, e.target_model)
            self.assertNotIn(key, seen, key)
            seen.add(key)
            self.assertEqual(e.spec_type, e.drafter_id)
            self.assertIn(e.target_model, dc.TARGET_MODELS)
            self.assertEqual(e.target_arch, dc.TARGET_MODELS[e.target_model].arch)
            self.assertIn(e.recommended_quant, dc.KNOWN_QUANTS)
            self.assertEqual(set(e.expected_accept_rate), set(dc.TASK_CLASSES))
            for alpha in e.expected_accept_rate.values():
                self.assertTrue(0.0 < alpha < 1.0)
            self.assertGreaterEqual(e.recommended_n_max, 1)
            self.assertIsInstance(e.supports_vocab_cap, bool)
            self.assertEqual(e.supports_vocab_cap, e.drafter_id in dc.VOCAB_CAP_FAMILIES)
            self.assertGreater(e.est_size_gib, 0.0)
            self.assertGreaterEqual(e.draft_cost_ratio, 0.0)
            self.assertLessEqual(e.vocab_size, e.target_vocab_size)
            flags = e.recommended_flags
            self.assertEqual(len(flags) % 2, 0)
            self.assertTrue(all(f.startswith("--") for f in flags[0::2]))
            self.assertIn("--spec-type", flags)
            self.assertEqual(flags[flags.index("--spec-type") + 1], e.spec_type)
            self.assertIn("--spec-draft-n-max", flags)
            self.assertEqual(
                flags[flags.index("--spec-draft-n-max") + 1], str(e.recommended_n_max)
            )

    def test_required_targets_and_arch_vocabs(self) -> None:
        required = {
            "Qwen4-35B-A3B": "qwen4exp",
            "Qwen3-4B": "qwen3",
            "Qwen3-8B": "qwen3",
            "Qwen3-32B": "qwen3",
            "Llama-3.1-8B": "llama",
            "Cascade-3-30B-A3B": "afmoe",
            "MiniCPM5-15B-A2.5B": "minicpm5_moe",
        }
        for name, arch in required.items():
            self.assertIn(name, dc.TARGET_MODELS, name)
            self.assertEqual(dc.TARGET_MODELS[name].arch, arch)
            self.assertGreater(dc.TARGET_MODELS[name].vocab_size, 0)
            self.assertGreater(dc.TARGET_MODELS[name].ref_size_gib, 0.0)
            self.assertTrue(any(e.target_model == name for e in dc.CATALOG_ENTRIES), name)


class TestCatalogMatching(unittest.TestCase):
    """Verify exact, substring, and case-insensitive target matching."""

    def test_exact_and_substring_match(self) -> None:
        self.assertEqual({e.target_model for e in dc.catalog_entries_for("Qwen3-8B")}, {"Qwen3-8B"})
        qwen3 = dc.catalog_entries_for("qwen3")
        self.assertEqual({e.target_model for e in qwen3}, {"Qwen3-4B", "Qwen3-8B", "Qwen3-32B"})
        self.assertEqual(
            {e.drafter_id for e in dc.catalog_entries_for("cascade-3")},
            {"draft-dflash", "draft-dflash2", "draft-dspark"},
        )
        self.assertEqual(dc.catalog_entries_for("No Such Model"), [])

    def test_match_input_validation(self) -> None:
        with self.assertRaises(dc.DrafterCatalogError):
            dc.catalog_entries_for("")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.catalog_entries_for("   ")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.catalog_entries_for(123)  # type: ignore[arg-type]

    def test_best_entry_deterministic(self) -> None:
        best = dc.best_entry_for("Qwen3-8B", "code")
        self.assertIn(best.drafter_id, dc.DRAFTER_FAMILIES)
        again = dc.best_entry_for("Qwen3-8B", "code")
        self.assertEqual(best, again)
        with self.assertRaises(dc.DrafterCatalogError):
            dc.best_entry_for("Qwen3-8B", "legal")


class TestSidecarDetection(unittest.TestCase):
    """Verify the strictly read-only sidecar path scan on temp dirs."""

    def test_naming_conventions_and_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "Qwen3-8B-Q4_K_M.gguf"
            target.write_bytes(b"\x00")
            expected = {
                "Qwen3-8B-Q4_K_M.draft-eagle3.gguf": "draft-eagle3",
                "Qwen3-8B-Q4_K_M-eagle3-draft.gguf": "draft-eagle3",
                "Qwen3-8B-Q4_K_M.mtp.q8_0.gguf": "draft-mtp",
                "qwen3-8b-q4_k_m.dflash2.q8_0.gguf": "draft-dflash2",
                "Qwen3-8B-Q4_K_M.draft.gguf": None,
            }
            for fname in expected:
                (d / fname).write_bytes(b"\x00")
            matches = dc.detect_sidecar_drafters(target)
            found = {m.path.name: m.drafter_id for m in matches}
            self.assertEqual(found, expected)
            unresolved = [m for m in matches if m.path.name == "Qwen3-8B-Q4_K_M.draft.gguf"]
            self.assertEqual(len(unresolved), 1)
            self.assertFalse(unresolved[0].resolved)
            self.assertIsNone(unresolved[0].spec_type)
            # Duplicate search dirs must not duplicate matches (dedupe by realpath).
            self.assertEqual(len(dc.detect_sidecar_drafters(target, [d, d])), len(matches))
            # Deterministic ordering across calls.
            self.assertEqual(
                [m.path.name for m in matches],
                [m.path.name for m in dc.detect_sidecar_drafters(target)],
            )
            # Prefix-style sibling drafter naming: dflash2-<target-family>-<quant>.gguf
            q4_target = d / "Qwen4-35B-A3B-REAP-E176-Healed-16GB.gguf"
            q4_target.write_bytes(b"\x00")
            (d / "dflash2-Qwen4-35B-A3B-Q8_0.gguf").write_bytes(b"\x00")
            (d / "dflash2-Qwen4-8B-Q8_0.gguf").write_bytes(b"\x00")
            q4_matches = dc.detect_sidecar_drafters(q4_target)
            self.assertEqual([m.path.name for m in q4_matches], ["dflash2-Qwen4-35B-A3B-Q8_0.gguf"])
            self.assertEqual(q4_matches[0].spec_type, "draft-dflash2")

    def test_target_and_unrelated_files_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "model.gguf"
            target.write_bytes(b"\x00")
            (d / "model.gguf.bak").write_bytes(b"\x00")
            (d / "other-target.draft-eagle3.gguf").write_bytes(b"\x00")
            (d / "unrelated.gguf").write_bytes(b"\x00")
            (d / "model.notes.gguf").write_bytes(b"\x00")
            self.assertEqual(dc.detect_sidecar_drafters(target), [])
            # Shard-suffixed sibling of the target itself is not a sidecar either.
            shard = d / "model-00001-of-00003.gguf"
            shard.write_bytes(b"\x00")
            (d / "model-00002-of-00003.gguf").write_bytes(b"\x00")
            self.assertEqual(dc.detect_sidecar_drafters(shard), [])

    def test_sharded_target_sidecar_and_missing_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "MiniCPM5-15B-A2.5B-IQ4_XS-00001-of-00002.gguf"
            target.write_bytes(b"\x00")
            (d / "MiniCPM5-15B-A2.5B-IQ4_XS-00002-of-00002.gguf").write_bytes(b"\x00")
            sidecar = d / "MiniCPM5-15B-A2.5B-IQ4_XS.draft-mtp.gguf"
            sidecar.write_bytes(b"\x00" * 1024)
            matches = dc.detect_sidecar_drafters(target)
            self.assertEqual([m.drafter_id for m in matches], ["draft-mtp"])
            self.assertEqual(matches[0].path.name, sidecar.name)
            # Nonexistent and non-directory search dirs are skipped gracefully.
            graceful = dc.detect_sidecar_drafters(
                target, [d / "does-not-exist", d / "also-missing", d]
            )
            self.assertEqual(len(graceful), 1)
            self.assertEqual(graceful[0].drafter_id, "draft-mtp")

    def test_invalid_inputs_fail_closed(self) -> None:
        with self.assertRaises(dc.DrafterCatalogError):
            dc.detect_sidecar_drafters("x.gguf")  # type: ignore[arg-type]
        with self.assertRaises(dc.DrafterCatalogError):
            dc.detect_sidecar_drafters(Path("a\nb.gguf"))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.detect_sidecar_drafters(Path("."))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.detect_sidecar_drafters(Path("a.gguf"), ["somewhere"])  # type: ignore[list-item]

    def test_canonical_sidecar_filename_matches_conventions(self) -> None:
        # Every catalog sidecar_filename must itself satisfy the detection
        # naming conventions: the token after the slug resolves to the family.
        for e in dc.CATALOG_ENTRIES:
            suffix = f".{e.drafter_id.removeprefix('draft-')}.{e.recommended_quant}.gguf"
            slug = e.sidecar_filename[: len(e.sidecar_filename) - len(suffix)]
            token = e.sidecar_filename[len(slug) + 1: -len(".gguf")]
            self.assertEqual(dc._resolve_sidecar_token(token), e.drafter_id, e.sidecar_filename)
            self.assertRegex(slug, r"^[a-z0-9][a-z0-9-]*$")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "qwen3-8b.gguf"
            target.write_bytes(b"\x00")
            entry = dc.best_entry_for("Qwen3-8B", "code")
            (d / entry.sidecar_filename).write_bytes(b"\x00")
            matches = dc.detect_sidecar_drafters(target)
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].drafter_id, entry.drafter_id)
            self.assertTrue(matches[0].resolved)
            self.assertEqual(matches[0].source, "name")

    @unittest.skipIf(dc.rc is None, "roofline_ceiling not importable")
    def test_bare_draft_sidecar_resolved_by_header_arch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "qwen3-32b.gguf"
            target.write_bytes(b"\x00")
            bare = d / "qwen3-32b.draft.gguf"
            _write_minimal_gguf(bare, arch="eagle3")
            matches = dc.detect_sidecar_drafters(target)
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].drafter_id, "draft-eagle3")
            self.assertTrue(matches[0].resolved)
            self.assertEqual(matches[0].source, "gguf-header")

            corrupt = d / "qwen3-32b-dflash.gguf"
            corrupt.write_bytes(b"GGUF" + b"\x01\x00")
            junk_bare = d / "qwen3-32b.draft.gguf"
            junk_bare.write_bytes(b"not-a-gguf-header")
            matches2 = dc.detect_sidecar_drafters(target)
            by_name = {m.path.name: m for m in matches2}
            self.assertEqual(by_name[corrupt.name].drafter_id, "draft-dflash")
            self.assertIsNone(by_name[junk_bare.name].drafter_id)
            self.assertFalse(by_name[junk_bare.name].resolved)

    def test_empty_base_stem_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "-00001-of-00002.gguf"
            target.write_bytes(b"\x00")
            (d / "model.draft-eagle3.gguf").write_bytes(b"\x00")
            (d / "other.mtp.q8_0.gguf").write_bytes(b"\x00")
            (d / "-eagle3-draft.gguf").write_bytes(b"\x00")
            self.assertEqual(dc.detect_sidecar_drafters(target), [])

    def test_full_path_and_c1_bidi_control_chars_rejected(self) -> None:
        bad_chars = ["\n", "\x7f", "\x80", "\x85", "\x9f", "\u202a", "\u202e", "\u2066", "\u2069"]
        for ch in bad_chars:
            with self.assertRaises(dc.DrafterCatalogError, msg=f"target parent char {ch!r}"):
                dc.detect_sidecar_drafters(Path(f"/tmp/bad{ch}dir/model.gguf"))
            with self.assertRaises(dc.DrafterCatalogError, msg=f"search_dir char {ch!r}"):
                dc.detect_sidecar_drafters(Path("/tmp/ok/model.gguf"), [Path(f"/tmp/bad{ch}dir/sub")])
            with self.assertRaises(dc.DrafterCatalogError, msg=f"source char {ch!r}"):
                dc.build_conversion_plan(f"org/bad{ch}model", "draft-eagle3")

    def test_sidecar_token_quant_matching_strict(self) -> None:
        for tok, expected in [
            ("eagle3.q8_0", "draft-eagle3"),
            ("eagle3.iq4_xs", "draft-eagle3"),
            ("eagle3.q4_k_m", "draft-eagle3"),
            ("dflash2.q6_k", "draft-dflash2"),
            ("mtp.f16", "draft-mtp"),
            ("simple.bf16", "draft-simple"),
            ("eagle3.mxfp4", "draft-eagle3"),
            ("draft-eagle3.q8_0", "draft-eagle3"),
            ("eagle3.q8_0.draft", "draft-eagle3"),
            ("eagle3.draft.q8_0", "draft-eagle3"),
            ("eagle3_draft", "draft-eagle3"),
            ("draft_eagle3", "draft-eagle3"),
            ("draft", dc._UNRESOLVED),
            ("draft.q8_0", dc._UNRESOLVED),
            ("draft-f16", dc._UNRESOLVED),
        ]:
            self.assertEqual(dc._resolve_sidecar_token(tok), expected, tok)

        for bad in [
            "eagle3.q4_not_a_quant",
            "eagle3.q9.extra",
            "eagle3.iq4_fake",
            "eagle3.f16.foo",
            "draft-eagle3.q4_not_a_quant",
            "draft-eagle3.f16.foo",
            "eagle3.q8_0.extra",
            "eagle3..q8_0",
            "eagle3.q4",
            "eagle3.iq4",
            "draft.",
            "draft.q8_0.extra",
            "draft.q4_not_a_quant",
        ]:
            self.assertIsNone(dc._resolve_sidecar_token(bad), bad)

    @unittest.skipIf(dc.rc is None, "roofline_ceiling not importable")
    def test_draft_quant_sidecar_uses_header_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "qwen3-32b.gguf"
            target.write_bytes(b"\x00")
            sidecar = d / "qwen3-32b.draft.q8_0.gguf"
            _write_minimal_gguf(sidecar, arch="dflash2")
            matches = dc.detect_sidecar_drafters(target)
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].drafter_id, "draft-dflash2")
            self.assertTrue(matches[0].resolved)
            self.assertEqual(matches[0].source, "gguf-header")


class TestFitEstimator(unittest.TestCase):
    """Verify VRAM fit gating and the accept-rate speedup math."""

    def setUp(self) -> None:
        self.eagle3_q8b = next(
            e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-eagle3" and e.target_model == "Qwen3-8B"
        )
        self.mtp_qwen4 = next(
            e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-mtp" and e.target_model == "Qwen4-35B-A3B"
        )

    def test_fit_pass_fail_and_headroom(self) -> None:
        fit = dc.estimate_drafter_fit(4.95, 8.0, 16.0, self.eagle3_q8b, "code")
        self.assertTrue(fit["fits"])
        self.assertAlmostEqual(fit["total_vram_gib"], 4.95 + self.eagle3_q8b.est_size_gib, places=9)
        self.assertAlmostEqual(fit["vram_headroom_gib"], 16.0 - fit["total_vram_gib"], places=9)
        tight = dc.estimate_drafter_fit(4.95, 8.0, 4.95 + self.eagle3_q8b.est_size_gib - 0.01, self.eagle3_q8b)
        self.assertFalse(tight["fits"])
        self.assertLess(tight["vram_headroom_gib"], 0.0)
        exact = dc.estimate_drafter_fit(4.95, 8.0, 4.95 + self.eagle3_q8b.est_size_gib, self.eagle3_q8b)
        self.assertTrue(exact["fits"])  # gate is target + draft <= budget
        self.assertEqual(exact["vram_headroom_gib"], 0.0)

    def test_tokens_per_pass_and_speedup_math(self) -> None:
        self.assertEqual(dc.VERIFY_OVERHEAD, 1.15)
        tps, budget = 8.0, 16.0
        fit = dc.estimate_drafter_fit(10.26, tps, budget, self.mtp_qwen4, "code")
        alpha, n, c = 0.55, 4, self.mtp_qwen4.draft_cost_ratio
        expected_tpp = 1.0 + sum(alpha ** k for k in range(1, n + 1))
        self.assertAlmostEqual(fit["tokens_per_pass"], expected_tpp, places=12)
        self.assertAlmostEqual(fit["tokens_per_pass"], 2.11038125, places=9)
        expected_net = expected_tpp * tps / (dc.VERIFY_OVERHEAD + n * c)
        self.assertAlmostEqual(fit["net_tps"], expected_net, places=12)
        self.assertAlmostEqual(fit["speedup"], expected_net / tps, places=12)
        self.assertGreater(fit["speedup"], 1.0)
        self.assertEqual(fit["n_max"], n)
        self.assertEqual(fit["accept_rate"], alpha)

    def test_task_class_acceptance_ordering(self) -> None:
        base = {"target_size_gib": 4.95, "target_tps": 8.0, "vram_budget_gib": 16.0}
        speeds = {
            task: dc.estimate_drafter_fit(drafter_entry=self.eagle3_q8b, task_class=task, **base)["speedup"]
            for task in dc.TASK_CLASSES
        }
        self.assertGreater(speeds["code"], speeds["json"])
        self.assertGreater(speeds["json"], speeds["chat"])
        lili = next(e for e in dc.CATALOG_ENTRIES if e.drafter_id == "draft-lilicorr")
        js = dc.estimate_drafter_fit(drafter_entry=lili, task_class="json", **base)["speedup"]
        cd = dc.estimate_drafter_fit(drafter_entry=lili, task_class="code", **base)["speedup"]
        self.assertGreater(js, cd)  # LiliCorr is cataloged json-first by design

    def test_fail_closed_invalid_inputs(self) -> None:
        good = (10.26, 8.0, 16.0, self.mtp_qwen4, "code")
        bad_numerics = [
            float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, False, "8", None, [8],
        ]
        for bad in bad_numerics:
            for slot in range(3):
                args = list(good)
                args[slot] = bad
                with self.assertRaises(dc.DrafterCatalogError, msg=f"slot {slot} value {bad!r}"):
                    dc.estimate_drafter_fit(*args)
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(10.26, 8.0, 16.0, {"drafter_id": "not-an-entry"}, "code")  # type: ignore[arg-type]
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(*good[:-1], "sql")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(*good[:-1], True)

    def test_overflow_and_non_finite_computed_metrics_rejected(self) -> None:
        with self.assertRaises(dc.DrafterCatalogError):
            dc._positive_finite(10 ** 400, "huge")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(10 ** 400, 8.0, 16.0, self.mtp_qwen4, "code")
        # net_tps = tokens_per_pass * tps / (1.15 + n * c) overflows to inf
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(10.0, 1e308, 16.0, self.mtp_qwen4, "code")
        # total_vram = tgt + draft overflows to inf
        huge_draft = dataclasses.replace(self.mtp_qwen4, est_size_gib=1e308)
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(1e308, 8.0, 1e308, huge_draft, "code")
        # huge integer n_max triggers OverflowError during float multiply
        huge_n = dataclasses.replace(self.mtp_qwen4, recommended_n_max=10 ** 400)
        with self.assertRaises(dc.DrafterCatalogError):
            dc.estimate_drafter_fit(10.0, 8.0, 16.0, huge_n, "code")

    def test_drafter_entry_fields_validated_in_fit(self) -> None:
        bad_entries = [
            dataclasses.replace(self.eagle3_q8b, est_size_gib=0.0),
            dataclasses.replace(self.eagle3_q8b, est_size_gib=-1.0),
            dataclasses.replace(self.eagle3_q8b, est_size_gib=float("nan")),
            dataclasses.replace(self.eagle3_q8b, est_size_gib=True),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, est_size_gib=10 ** 400),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, draft_cost_ratio=0.0),
            dataclasses.replace(self.eagle3_q8b, draft_cost_ratio=float("inf")),
            dataclasses.replace(self.eagle3_q8b, draft_cost_ratio=False),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate=None),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={}),
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": 0.0}),
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": 1.0}),
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": 1.2}),
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": float("nan")}),
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": float("inf")}),
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": True}),  # type: ignore[dict-item]
            dataclasses.replace(self.eagle3_q8b, expected_accept_rate={"code": "0.5"}),  # type: ignore[dict-item]
            dataclasses.replace(self.eagle3_q8b, recommended_n_max=0),
            dataclasses.replace(self.eagle3_q8b, recommended_n_max=-2),
            dataclasses.replace(self.eagle3_q8b, recommended_n_max=True),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, recommended_n_max=False),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, recommended_n_max=2.5),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, recommended_n_max="4"),  # type: ignore[arg-type]
            dataclasses.replace(self.eagle3_q8b, recommended_n_max=None),  # type: ignore[arg-type]
        ]
        for entry in bad_entries:
            with self.assertRaises(dc.DrafterCatalogError, msg=f"bad entry {entry!r}"):
                dc.estimate_drafter_fit(4.95, 8.0, 16.0, entry, "code")


class TestConversionPlan(unittest.TestCase):
    """Verify deterministic safe argv plans and fail-closed validation."""

    def test_repo_plan_two_steps_and_determinism(self) -> None:
        p1 = dc.build_conversion_plan("org/qwen3-8b-eagle3", "draft-eagle3")
        p2 = dc.build_conversion_plan("org/qwen3-8b-eagle3", "draft-eagle3")
        self.assertEqual(p1, p2)
        self.assertEqual(p1["source_kind"], "hf_repo")
        self.assertEqual(len(p1["steps"]), 2)
        convert, quantize = p1["steps"]
        self.assertEqual(convert[:2], ["python3", dc.CONVERT_SCRIPT])
        self.assertIn("--outfile", convert)
        self.assertEqual(quantize[0], dc.QUANTIZE_BIN)
        self.assertEqual(quantize[-1], "q8_0")
        self.assertTrue(quantize[2].endswith(".eagle3.q8_0.gguf"))
        self.assertEqual(p1["staged_f16_path"], convert[convert.index("--outfile") + 1])
        for step in p1["steps"]:
            self.assertIsInstance(step, list)
            self.assertTrue(all(isinstance(tok, str) for tok in step))

    def test_gguf_plan_single_step_canonical_out(self) -> None:
        p = dc.build_conversion_plan(Path("/models/qwen3-8b.draft.f16.gguf"), "draft-eagle3", "q6_K")
        self.assertEqual(p["source_kind"], "gguf")
        self.assertEqual(len(p["steps"]), 1)
        self.assertEqual(p["staged_f16_path"], None)
        self.assertEqual(p["out_path"], "/models/qwen3-8b.eagle3.q6_K.gguf")
        # The plan output name must satisfy the sidecar detection conventions.
        self.assertEqual(dc._resolve_sidecar_token("eagle3.q6_k"), "draft-eagle3")
        plain = dc.build_conversion_plan("my-drafter.gguf", "draft-simple")
        self.assertEqual(plain["out_path"], "my-drafter.simple.q8_0.gguf")

    def test_rejects_unknown_family_quant_and_bad_sources(self) -> None:
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("org/model", "draft-bogus")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("org/model", "eagle3-unqualified")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("org/model", "draft-mtp", "q9_bogus")
        bad_sources = [
            "", "   ", "../escape.gguf", "org/../model", "./x.gguf", "a\nb.gguf",
            "a\tb.gguf", "a\\b.gguf", "a\x00b.gguf", "just-a-name", 123, None,
            "org//model", "org/./model", Path("up/../../down.gguf"),
        ]
        for src in bad_sources:
            with self.assertRaises(dc.DrafterCatalogError, msg=f"source {src!r}"):
                dc.build_conversion_plan(src, "draft-mtp")

    def test_accepts_legit_sources_and_control_char_paths(self) -> None:
        ok_sources = ["org/model", "/abs/models/draft.gguf", Path("/abs/x.gguf"), "models/drafts/f16.gguf"]
        for src in ok_sources:
            plan = dc.build_conversion_plan(src, "draft-dspark")
            self.assertIn(plan["source_kind"], ("hf_repo", "hf_dir", "gguf"))
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("a\x7fb.gguf", "draft-mtp")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("org/model", "draft-mtp", "q8\n0")

    def test_rejects_leading_dash_and_self_overwrite(self) -> None:
        for bad in [
            "-evil.gguf",
            "--outfile=/tmp/pwn",
            "org/-foo",
            "/models/-evil.gguf",
            "-org/model",
            "org/model/-sub",
        ]:
            with self.assertRaises(dc.DrafterCatalogError, msg=f"leading dash {bad!r}"):
                dc.build_conversion_plan(bad, "draft-eagle3")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("qwen3-8b.eagle3.q8_0.gguf", "draft-eagle3", "q8_0")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("/models/qwen3-8b.eagle3.f16.gguf", "draft-eagle3", "f16")
        with self.assertRaises(dc.DrafterCatalogError):
            dc.build_conversion_plan("org/model", "draft-eagle3", "f16")
        # Internal hyphens remain valid.
        plan = dc.build_conversion_plan("org/qwen3-8b-eagle3", "draft-eagle3", "q8_0")
        self.assertEqual(plan["source_kind"], "hf_repo")


class TestCLI(unittest.TestCase):
    """Verify list/match/plan --json roundtrips and error exit codes."""

    def _run(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = dc.main(argv)
        return code, buf.getvalue()

    def test_cli_list_json_roundtrip(self) -> None:
        code, out = self._run(["--json", "list"])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], dc.SCHEMA)
        self.assertEqual(doc["families"], list(dc.DRAFTER_FAMILIES))
        self.assertEqual(len(doc["entries"]), len(dc.CATALOG_ENTRIES))
        entry = doc["entries"][0]
        for field in ("drafter_id", "spec_type", "target_arch", "vocab_size", "recommended_quant",
                      "est_size_gib", "expected_accept_rate", "recommended_n_max",
                      "supports_vocab_cap", "recommended_flags"):
            self.assertIn(field, entry)
        code, out = self._run(["--json", "list", "--family", "draft-lilicorr", "--target", "qwen3"])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertTrue(all(e["drafter_id"] == "draft-lilicorr" for e in doc["entries"]))
        code, out = self._run(["list", "--family", "draft-mtp"])
        self.assertEqual(code, 0)
        self.assertIn("draft-mtp", out)

    def test_cli_match_json_with_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            target = d / "qwen3-8b-q4_k_m.gguf"
            _write_minimal_gguf(target, arch="qwen3", name="Qwen3-8B")
            (d / "qwen3-8b-q4_k_m.draft-eagle3.gguf").write_bytes(b"\x00" * 2048)
            (d / "qwen3-8b-q4_k_m.draft.gguf").write_bytes(b"\x00")
            code, out = self._run([
                "--json", "match", str(target), "--search-dir", str(d),
                "--vram", "16", "--target-tps", "10", "--task", "code",
            ])
            self.assertEqual(code, 0)
            doc = json.loads(out)
            self.assertEqual(doc["schema"], dc.SCHEMA)
            self.assertTrue(doc["entries"])
            self.assertTrue(all(e["target_arch"] == "qwen3" for e in doc["entries"]))
            names = {Path(s["path"]).name: s for s in doc["sidecars"]}
            self.assertEqual(names["qwen3-8b-q4_k_m.draft-eagle3.gguf"]["drafter_id"], "draft-eagle3")
            self.assertIsNone(names["qwen3-8b-q4_k_m.draft.gguf"]["drafter_id"])
            self.assertFalse(names["qwen3-8b-q4_k_m.draft.gguf"]["resolved"])
            self.assertTrue(doc["fits"])
            for fit in doc["fits"].values():
                self.assertEqual(fit["schema"], dc.SCHEMA)
                self.assertEqual(fit["task_class"], "code")

    def test_cli_match_by_name_and_text_output(self) -> None:
        code, out = self._run(["match", "Qwen3-8B", "--vram", "6.0"])
        self.assertEqual(code, 0)
        self.assertIn("FITS", out)
        self.assertNotIn("OVER BUDGET", out)
        code, out = self._run(["match", "Qwen3-8B", "--vram", "5.4"])
        self.assertEqual(code, 0)
        self.assertIn("OVER BUDGET", out)
        self.assertNotIn("FITS", out)
        code, out = self._run(["--json", "match", "MiniCPM5-15B-A2.5B"])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual([e["drafter_id"] for e in doc["entries"]], ["draft-mtp"])

    def test_cli_plan_json_roundtrip(self) -> None:
        code, out = self._run(["--json", "plan", "Qwen4-35B-A3B", "--task", "code", "--vram", "16"])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], dc.SCHEMA)
        self.assertEqual(doc["fit"]["fits"], True)
        self.assertEqual(doc["fit"]["drafter_id"], doc["entry"]["drafter_id"])
        self.assertTrue(doc["entry"]["recommended_flags"])
        conv = doc["conversion"]
        self.assertEqual(conv["out_quant"], "q8_0")
        self.assertEqual(conv["steps"][-1][-1], "q8_0")
        self.assertTrue(conv["out_path"].endswith(f".{doc['entry']['drafter_id'].removeprefix('draft-')}.q8_0.gguf"))
        code, out = self._run([
            "--json", "plan", "Qwen4-35B-A3B", "--spec-type", "draft-mtp",
            "--source", "org/qwen4-mtp", "--out-quant", "q6_K",
        ])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc["entry"]["drafter_id"], "draft-mtp")
        self.assertEqual(doc["conversion"]["source"], "org/qwen4-mtp")
        self.assertEqual(len(doc["conversion"]["steps"]), 2)

    def test_cli_plan_text_and_constrained_budget(self) -> None:
        code, out = self._run(["plan", "MiniCPM5-15B-A2.5B", "--vram", "9.0", "--target-tps", "12"])
        self.assertEqual(code, 0)
        self.assertIn("FITS", out)
        self.assertIn("llama-quantize", out)
        self.assertIn("--spec-type draft-mtp", out.replace('"', ""))

    def test_cli_error_exit_codes(self) -> None:
        code, _ = self._run(["match", "Nonexistent-Model"])
        self.assertEqual(code, 1)
        code, _ = self._run(["plan", "Nonexistent-Model"])
        self.assertEqual(code, 1)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                dc.main(["list", "--family", "draft-bogus"])
            self.assertEqual(ctx.exception.code, 2)
            code, _ = self._run(["plan", "Qwen3-8B", "--spec-type", "draft-mtp"])
        self.assertEqual(code, 1)  # draft-mtp is not verified for Qwen3-8B

    def test_cli_target_size_zero_and_clean_error_handling(self) -> None:
        cases = [
            ["--json", "match", "Qwen3-8B", "--target-size", "0"],
            ["--json", "plan", "Qwen3-8B", "--target-size", "0"],
            ["--json", "match", "Qwen3-8B", "--target-size", "-1"],
            ["--json", "plan", "Qwen3-8B", "--vram", "nan"],
            ["--json", "plan", "Qwen3-8B", "--target-tps", "inf"],
            ["--json", "plan", "Qwen3-8B", "--source", "../evil.gguf"],
            ["--json", "plan", "Qwen3-8B", "--source=-evil.gguf"],
            ["--json", "plan", "Qwen3-8B", "--source", "org/-foo"],
            ["--json", "plan", "Qwen3-8B", "--out-quant", "bogus"],
            ["--json", "plan", "Qwen3-8B", "--out-quant", "f16"],
        ]
        for argv in cases:
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                code = dc.main(argv)
            self.assertEqual(code, 2, f"argv={argv} err={err_buf.getvalue()!r}")
            self.assertEqual(out_buf.getvalue(), "", f"argv={argv} emitted stdout on error")
            self.assertIn("ERROR:", err_buf.getvalue(), f"argv={argv}")
            self.assertNotIn("Traceback", err_buf.getvalue(), f"argv={argv}")

    def test_all_json_dumps_disallow_nan(self) -> None:
        src = Path(dc.__file__).read_text(encoding="utf-8")
        self.assertEqual(src.count("json.dumps("), 3)
        self.assertEqual(src.count("allow_nan=False"), 3)


if __name__ == "__main__":
    unittest.main()
