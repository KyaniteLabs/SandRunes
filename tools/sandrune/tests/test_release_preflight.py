#!/usr/bin/env python3
"""Unit tests for prepare_release_notes.py and release_preflight.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGING_DIR = REPO_ROOT / "tools/sandrune/packaging"
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import prepare_release_notes  # noqa: E402
import release_preflight  # noqa: E402


def _add_fixture_evidence(cell, *, cell_index: int = 0):
    import hashlib
    cell["host_unconfounded"] = True
    n_pairs = cell["n_pairs"]
    for aidx, arm in enumerate(("upstream_stock", "prior_release", "candidate")):
        cell["arms"][arm]["verified_build_commit"] = cell["arms"][arm]["sha"]
        cell["arms"][arm]["binary_sha256"] = hashlib.sha256(
            f"{cell.get('cell_id', cell_index)}:{arm}".encode("utf-8")
        ).hexdigest()
    if cell.get("kind") == "task_arena":
        raw_tasks = []
        for arm in ("upstream_stock", "prior_release", "candidate"):
            arm_pairs = cell["pairs"][arm]
            passed_target = (
                cell["baseline_passed"] if arm == "prior_release"
                else cell["candidate_passed"] if arm == "candidate"
                else n_pairs
            )
            for p in range(n_pairs):
                sec = float(arm_pairs["sec_per_solved_task"][p]) if "sec_per_solved_task" in arm_pairs else 2.0
                if "tokens_per_solved_task" in arm_pairs:
                    tok = int(round(float(arm_pairs["tokens_per_solved_task"][p])))
                    arm_pairs["tokens_per_solved_task"][p] = float(tok)
                else:
                    tok = 10
                tps = float(arm_pairs["tg_tps"][p])
                ok = p < passed_target
                for _attempt in range(2):
                    raw_tasks.append({
                        "arm": arm,
                        "pair": p,
                        "ok": ok,
                        "wall_s": sec,
                        "compute_s": sec * 0.5,
                        "out_tokens": tok,
                        "gen_tps": tps,
                        "output_sha256": "a" * 64,
                    })
        cell["raw_task_observations"] = raw_tasks
        return
    counters = {t: 1 for t in cell["exercised_tags"]}
    cell["runtime_counter_proof"] = {t: [1] * n_pairs for t in counters}
    metric = next(iter(cell["pairs"]["candidate"]))
    raw_obs = []
    # Keep candidate entries at the front for targeted negative-control mutations.
    for arm in ("candidate", "upstream_stock", "prior_release"):
        arm_sha = cell["arms"][arm]["sha"]
        for pair in range(n_pairs):
            avg_ts = cell["pairs"][arm][metric][pair]
            for _run in range(2):
                entry = {
                    "arm": arm,
                    "pair": pair,
                    "wall_s": 1.0,
                    "build_commit": arm_sha,
                    "rows": [{"avg_ts": avg_ts, "n_gen": 64, "n_prompt": 0, "n_depth": 0}],
                }
                if arm == "candidate":
                    entry["runtime_counters"] = counters.copy()
                raw_obs.append(entry)
    cell["raw_pair_observations"] = raw_obs


def _make_plan_from_suite(suite: dict) -> dict:
    import copy
    plan = {
        "schema": suite["schema"],
        "suite_id": f"{suite.get('suite_id', 'suite')}-plan",
        "planned_holm_family_m": sum(len(c["comparisons"]) for c in suite["cells"]),
        "claimed_changes": copy.deepcopy(suite["claimed_changes"]),
        "waived_surfaces": copy.deepcopy(suite.get("waived_surfaces") or []),
        "cells": [],
    }
    for cell in suite["cells"]:
        pcell = {
            "cell_id": cell["cell_id"],
            "kind": cell["kind"],
            "task": cell["task"],
            "platform": cell["platform"],
            "backend": cell["backend"],
            "model_path": cell["model_path"],
            "model_sha256": cell["model_sha256"],
            "quant": cell["quant"],
            "kv_type": cell["kv_type"],
            "n_ctx": cell["ctx"],
            "cli_flags": list(cell["cli_flags"]),
            "iso_config": cell["iso_config"],
            "args_by_arm": copy.deepcopy(cell["args_by_arm"]),
            "arms": {a: {"sha": cell["arms"][a]["sha"], "binary": cell["arms"][a]["binary"]} for a in cell["arms"]},
            "planned_pairs": cell["n_pairs"],
            "cold_launch_r1": cell["cold_launch_r1"],
            "schedule": cell["schedule"],
            "exercised_tags": list(cell["exercised_tags"]),
        }
        if cell["kind"] == "task_arena":
            pcell["n_tasks"] = cell["n_tasks"]
            pcell["usable_ctx_tokens"] = cell["usable_ctx_tokens"]
            pcell["planned_metrics"] = ["sec_per_solved_task", "compute_s_per_solved_task", "solved_tasks_per_sec", "tokens_per_solved_task"]
        plan["cells"].append(pcell)
    return plan


class TestPrepareReleaseNotes(unittest.TestCase):
    def test_rewrites_relative_links_and_preserves_anchors_and_external_urls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "BENCHMARKS.md").write_text("# Bench\n", encoding="utf-8")
            (root / "docs/sandrune").mkdir(parents=True)
            (root / "docs/sandrune/OECP.md").write_text("# OECP\n", encoding="utf-8")
            md = (
                "See [Bench](../../BENCHMARKS.md#summary), [OECP](OECP.md), "
                "[Site](https://sandrunes.dev), and [Section](#top).\n"
            )
            rendered, count, missing = prepare_release_notes.rewrite_relative_links(
                md,
                repo="KyaniteLabs/SandRunes",
                tag="v1.0.1",
                source_rel_dir="docs/sandrune",
                repo_root=root,
            )
            self.assertEqual(missing, [])
            self.assertEqual(count, 2)
            self.assertIn("https://github.com/KyaniteLabs/SandRunes/blob/v1.0.1/BENCHMARKS.md#summary", rendered)
            self.assertIn("https://github.com/KyaniteLabs/SandRunes/blob/v1.0.1/docs/sandrune/OECP.md", rendered)
            self.assertIn("https://sandrunes.dev", rendered)
            self.assertIn("(#top)", rendered)

    def test_fails_closed_on_missing_target_or_root_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "docs/sandrune").mkdir(parents=True)
            _rendered, _count, missing = prepare_release_notes.rewrite_relative_links(
                "Broken [Nope](../../DOES-NOT-EXIST.md) and [Escape](../../../etc/passwd).\n",
                repo="KyaniteLabs/SandRunes",
                tag="v1.0.1",
                source_rel_dir="docs/sandrune",
                repo_root=root,
            )
            self.assertEqual(len(missing), 3)

    def test_live_repo_release_notes_rewrite_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PACKAGING_DIR / "prepare_release_notes.py"), "--tag", "v1.0.1", "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("unresolved=0", proc.stdout)


class TestReleasePreflight(unittest.TestCase):
    def test_release_preflight_passes_for_current_checkout(self) -> None:
        import tomllib
        ver = tomllib.loads((REPO_ROOT / "packaging/pypi/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        tag = f"v{ver}"
        proc = subprocess.run(
            [sys.executable, str(PACKAGING_DIR / "release_preflight.py"), "--tag", tag, "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["failed_count"], 0)
        names = {c["name"] for c in report["checks"]}
        for required in (
            "pkgbuild_version",
            "pyproject_version",
            "bootstrap_package_version",
            "ios_marketing_version",
            "runtime_bootstrap_manifest",
            "release_notes_links",
            "oci_rocm_ld_library_path",
            "oci_cuda_stub_smoke_guard",
            "release_workflow_notes_rewrite",
            "release_gpu_runner_and_ccache",
        ):
            self.assertIn(required, names)

    def test_release_preflight_catches_version_mismatch(self) -> None:
        report = release_preflight.run_release_preflight(REPO_ROOT, "v9.9.9")
        self.assertFalse(report["passed"])
        failed_names = {c["name"] for c in report["checks"] if c["status"] == "FAIL"}
        self.assertIn("pkgbuild_version", failed_names)
        self.assertIn("pyproject_version", failed_names)
        self.assertIn("bootstrap_package_version", failed_names)

    def test_publishing_binds_receipt_to_commits_counters_and_outcomes(self):
        from tools.sandrune.tests import test_bench_rigor_gate as fixtures

        def suite():
            data = fixtures._make_clean_suite()
            for idx, cell in enumerate(data["cells"]):
                _add_fixture_evidence(cell, cell_index=idx)
            data["planned_holm_family_m"] = sum(len(c["comparisons"]) for c in data["cells"])
            fixtures._finalize(data)
            return data

        def errors(data, *, plan=None):
            return release_preflight._publication_errors(data, fixtures.CAND_SHA, fixtures.PRIOR_SHA, plan=plan)

        base_suite = suite()
        base_plan = _make_plan_from_suite(base_suite)
        self.assertEqual(errors(base_suite, plan=base_plan), [])
        for arm in ("candidate", "prior_release"):
            data = suite()
            data["cells"][0]["arms"][arm]["sha"] = "f" * 40
            self.assertIn(arm, str(errors(data)))
        for invalid in ([], [1], [1] * 11 + [0], [True] * 12, "bypassed"):
            data = suite()
            data["cells"][1]["runtime_counter_proof"]["turing"] = invalid
            self.assertIn("PR-503", str(errors(data)))
        for change in ({"runtime_counters": {"turing": 0}}, {"runtime_counters": {"turing": True}},
                       {"arm": "prior_release"}, {"pair": 1}, {"runtime_counters": {}}):
            data = suite()
            cand_row = next(r for r in data["cells"][1]["raw_pair_observations"] if r["arm"] == "candidate")
            cand_row.update(change)
            self.assertIn("PR-503", str(errors(data)))
        data = suite()
        data["cells"][1]["runtime_counter_proof"]["turing"] = [384] * 12
        self.assertIn("PR-503", str(errors(data)))
        data = suite()
        del data["cells"][1]["raw_pair_observations"]
        self.assertIn("PR-503", str(errors(data)))
        data = suite()
        data["cells"][1]["host_unconfounded"] = False
        self.assertIn("host_unconfounded", str(errors(data)))
        self.assertIn("PR-503", str(errors(data)))
        data = suite()
        task = data["cells"][-1]
        task["candidate_passed"] = task["baseline_passed"] - 1
        self.assertIn("fewer tasks", str(errors(data)))
        task["candidate_passed"] = task["baseline_passed"]
        latency = next(c for c in task["comparisons"] if c["baseline_arm"] == "prior_release"
                       and c["metric"] == "sec_per_solved_task")
        latency.update(p_holm=0.01, ci_lo=1.05, verdict="INCONCLUSIVE")
        self.assertIn("regression", str(errors(data)))
        # Non-task regressions (for example decode throughput) also block release.
        data = suite()
        tg = next(c for c in data["cells"][0]["comparisons"] if c["baseline_arm"] == "prior_release")
        tg.update(p_holm=0.01, ci_lo=0.90, ci_hi=0.96)
        self.assertIn("prior-release regression", str(errors(data)))
        tg.update(p_holm=0.30)
        self.assertNotIn("prior-release regression", str(errors(data)))
        # Rescue cells without baseline passes need not report sec_per_solved_task.
        data = suite()
        task = data["cells"][-1]
        task.update(baseline_passed=0, candidate_passed=4, stratum="correctness_rescue")
        task["comparisons"] = [c for c in task["comparisons"] if c["metric"] == "tg_tps"]
        for arm in ("upstream_stock", "prior_release", "candidate"):
            for eff in ("sec_per_solved_task", "compute_s_per_solved_task", "solved_tasks_per_sec", "tokens_per_solved_task"):
                task["pairs"][arm].pop(eff, None)
        _add_fixture_evidence(task, cell_index=2)
        self.assertEqual(errors(data), [])

        # Contradictory task summary (candidate_passed=12 while all attempts ok=False) fails.
        data = suite()
        for rec in data["cells"][-1]["raw_task_observations"]:
            if rec["arm"] == "candidate":
                rec["ok"] = False
        self.assertIn("candidate_passed", str(errors(data, plan=base_plan)))

        # Missing raw_task_observations fails.
        data = suite()
        del data["cells"][-1]["raw_task_observations"]
        self.assertIn("raw_task_observations", str(errors(data, plan=base_plan)))

        # Tampered sec_per_solved_task vs raw_task_observations fails.
        data = suite()
        data["cells"][-1]["pairs"]["candidate"]["sec_per_solved_task"][0] += 5.0
        self.assertIn("sec_per_solved_task", str(errors(data, plan=base_plan)))

        # Confounded task_arena cell fails even when throughput cells carry counters.
        data = suite()
        data["cells"][-1]["host_unconfounded"] = False
        self.assertIn("host_unconfounded", str(errors(data, plan=base_plan)))

        # Confounded non-counter throughput cell fails.
        data = suite()
        data["cells"][0]["host_unconfounded"] = False
        self.assertIn("host_unconfounded", str(errors(data, plan=base_plan)))

        # Omitted prior_release comparison on throughput cell fails.
        data = suite()
        data["cells"][0]["comparisons"] = [
            c for c in data["cells"][0]["comparisons"] if c["baseline_arm"] != "prior_release"
        ]
        self.assertIn("missing prior_release comparisons", str(errors(data, plan=base_plan)))

        # Reduced claimed_changes vs pre-run plan fails.
        data = suite()
        data["claimed_changes"] = data["claimed_changes"][:1]
        self.assertIn("plan:claim:", str(errors(data, plan=base_plan)))

        # Dropped cell vs pre-run plan fails.
        data = suite()
        data["cells"] = data["cells"][1:]
        self.assertIn("planned cell missing", str(errors(data, plan=base_plan)))

        # Unauthorized post-hoc waived_surfaces fails both with plan=None and with plan.
        data = suite()
        data["waived_surfaces"] = [{"tag": "vulkan", "reason": "Skipped post-hoc without approval"}]
        self.assertIn("approved pre-run release plan", str(errors(data)))
        self.assertIn("unauthorized post-hoc waived_surfaces", str(errors(data, plan=base_plan)))

        # Pre-run waiver missing approved_by fails closed.
        bad_plan = json.loads(json.dumps(base_plan))
        bad_plan["waived_surfaces"] = [{"tag": "cuda", "reason": "No CUDA hardware available for test"}]
        self.assertIn("approved_by", str(errors(suite(), plan=bad_plan)))

        # Diff-derived runtime surface without verified counters or approved waiver fails closed.
        spoof = suite()
        spoof["touched_paths"] = ["ggml/src/ggml-cuda/ggml-cuda.cu"]
        self.assertIn("unverified diff surfaces", str(errors(spoof, plan=base_plan)))
        ok_plan = json.loads(json.dumps(base_plan))
        ok_plan["waived_surfaces"] = [{"tag": "cuda", "reason": "Verified separately on CUDA host", "approved_by": "operator"}]
        self.assertNotIn("unverified diff surfaces", str(errors(spoof, plan=ok_plan)))

        # Dict planned_holm_family_m drop/reduction vs pre-run plan fails closed.
        dict_plan = json.loads(json.dumps(base_plan))
        dict_plan["planned_holm_family_m"] = {"apple_m1:prior_release": 6, "rtx_2060:prior_release": 2}
        dict_suite = suite()
        dict_suite["planned_holm_family_m"] = {"apple_m1:prior_release": 6}
        self.assertIn("planned_holm_family_m['rtx_2060:prior_release']", str(errors(dict_suite, plan=dict_plan)))

        # Missing/mismatched verified_build_commit, missing binary_sha256, duplicate binary_sha256 fail.
        data = suite()
        data["cells"][0]["arms"]["candidate"]["verified_build_commit"] = "deadbeef"
        self.assertIn("verified_build_commit", str(errors(data, plan=base_plan)))
        data = suite()
        del data["cells"][0]["arms"]["candidate"]["binary_sha256"]
        self.assertIn("binary_sha256", str(errors(data, plan=base_plan)))
        data = suite()
        data["cells"][0]["arms"]["prior_release"]["binary_sha256"] = data["cells"][0]["arms"]["candidate"]["binary_sha256"]
        self.assertIn("distinct across all 3 arms", str(errors(data, plan=base_plan)))

    def test_non_circular_receipt_provenance_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True, capture_output=True)
            (repo / "src").mkdir()
            (repo / "src" / "a.cpp").write_text("int x = 1;\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "c_rel"], cwd=repo, check=True, capture_output=True)
            c_rel = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

            (repo / "docs" / "sandrune" / "receipts").mkdir(parents=True)
            (repo / "docs" / "sandrune" / "receipts" / "r.json").write_text("{}\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "c_rec"], cwd=repo, check=True, capture_output=True)
            c_rec = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

            ok, _ = release_preflight._verify_receipt_provenance(repo, c_rec, c_rel, {})
            self.assertTrue(ok)
            tree_sha = release_preflight._tree_sha_excluding_receipts(repo, c_rel)
            ok_tree, _ = release_preflight._verify_receipt_provenance(repo, c_rec, c_rel, {"candidate_source_tree_sha": tree_sha})
            self.assertTrue(ok_tree)

            (repo / "src" / "a.cpp").write_text("int x = 2;\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "dirty_src"], cwd=repo, check=True, capture_output=True)
            c_bad = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            bad_ok, bad_msg = release_preflight._verify_receipt_provenance(repo, c_bad, c_rel, {})
            self.assertFalse(bad_ok)
            self.assertIn("non-receipt paths", bad_msg)
            bad_tree_ok, _ = release_preflight._verify_receipt_provenance(repo, c_bad, c_rel, {"candidate_source_tree_sha": tree_sha})
            self.assertFalse(bad_tree_ok)
            # Spoofed candidate_source_tree_sha matching HEAD (not candidate_sha) must fail.
            bad_head_tree = release_preflight._tree_sha_excluding_receipts(repo, c_bad)
            spoof_ok, spoof_msg = release_preflight._verify_receipt_provenance(repo, c_bad, c_rel, {"candidate_source_tree_sha": bad_head_tree})
            self.assertFalse(spoof_ok)
            self.assertIn("candidate", spoof_msg)

    def test_previous_stable_release_skips_draft_prerelease_and_retry_tag(self):
        rows = [dict(tag_name=tag, draft=draft, prerelease=pre, published_at=date)
                for tag, draft, pre, date in [
                    ("v2.0.0", True, False, "5"), ("v1.3.0", False, True, "4"),
                    ("v1.2.0", False, False, "3"), ("v1.0.0", False, False, "1"),
                    ("v1.0.1", False, False, "2")]]
        with mock.patch.object(release_preflight.urllib.request, "urlopen") as fetch, \
                mock.patch.object(subprocess, "run") as run_git, \
                mock.patch.object(subprocess, "check_output", return_value="a" * 40) as git, \
                mock.patch.dict("os.environ", {"GH_TOKEN": "test-token"}):
            fetch.return_value.__enter__.return_value.read.return_value = json.dumps(rows)
            self.assertEqual(release_preflight._published_baseline(REPO_ROOT, "owner/repo", "v1.2.0"), "a" * 40)
            self.assertIn("refs/tags/v1.0.1", run_git.call_args.args[0])
            self.assertEqual(git.call_args.args[0][-1], "FETCH_HEAD^{commit}")
            self.assertEqual(fetch.call_args.args[0].get_header("Authorization"), "Bearer test-token")

    def test_release_preflight_bench_ledger_pass_and_fail(self) -> None:
        import tomllib
        ver = tomllib.loads((REPO_ROOT / "packaging/pypi/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        tag = f"v{ver}"

        # Reuse the test_bench_rigor_gate clean suite fixture
        tests_dir = REPO_ROOT / "tools/sandrune/tests"
        if str(tests_dir) not in sys.path:
            sys.path.insert(0, str(tests_dir))
        import test_bench_rigor_gate as tbrg

        with tempfile.TemporaryDirectory() as td:
            # Failing suite: missing upstream_stock arm
            bad_suite = tbrg._to_two_arm(tbrg._make_clean_suite())
            bad_path = Path(td) / "bad_rigor.json"
            bad_path.write_text(json.dumps(bad_suite), encoding="utf-8")
            rep_bad = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=bad_path)
            self.assertFalse(rep_bad["passed"])
            check_bad = next(c for c in rep_bad["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_bad["status"], "FAIL")
            self.assertIn("MISSING_UPSTREAM_STOCK_ARM", check_bad["detail"])

            # Invalid JSON ledger fails closed
            inv_path = Path(td) / "invalid.json"
            inv_path.write_text("{not json", encoding="utf-8")
            rep_inv = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=inv_path)
            check_inv = next(c for c in rep_inv["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_inv["status"], "FAIL")
            self.assertIn("INVALID_BENCH_LEDGER_JSON", check_inv["detail"])

            # Passing suite against real HEAD~1..HEAD git diff (covers all surface rules
            # so PRs/commits modifying any backend or runtime surface stay deterministic)
            head_sha = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            parent_proc = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "HEAD~1"],
                capture_output=True,
                text=True,
                check=False,
            )
            good_suite = tbrg._make_clean_suite()
            all_surface_tags = sorted({tag for _, tag, _ in tbrg.brg.GIT_DIFF_SURFACE_RULES})
            good_suite["cells"][0]["exercised_tags"] = sorted(
                set(good_suite["cells"][0].get("exercised_tags") or []) | set(all_surface_tags)
            )
            unex_suite = tbrg._make_clean_suite()
            unex_suite["touched_paths"] = ["ggml/src/ggml-metal/ggml-metal.m"]
            if parent_proc.returncode == 0:
                parent_sha = parent_proc.stdout.strip()
                for suite_obj in (good_suite, unex_suite):
                    for cell in suite_obj["cells"]:
                        cell["arms"]["prior_release"]["sha"] = parent_sha
                        cell["arms"]["candidate"]["sha"] = head_sha
                diff_ctx = mock.MagicMock()
                diff_ctx.__enter__.return_value = None
                diff_ctx.__exit__.return_value = False
            else:
                diff_ctx = mock.patch.object(tbrg.brg, "_git_diff_paths", return_value=[])
            good_path = Path(td) / "good_rigor.json"
            good_path.write_text(json.dumps(good_suite), encoding="utf-8")
            unex_path = Path(td) / "unexercised_rigor.json"
            unex_path.write_text(json.dumps(unex_suite), encoding="utf-8")
            with diff_ctx:
                rep_good = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=good_path)
                rep_unex = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=unex_path)
            check_good = next(c for c in rep_good["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_good["status"], "PASS", check_good["detail"])
            check_unex = next(c for c in rep_unex["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_unex["status"], "FAIL")
            self.assertIn("UNEXERCISED_GIT_DIFF_SURFACE", check_unex["detail"])

        # require_bench_rigor=True with missing default receipt path fails closed
        rep_req = release_preflight.run_release_preflight(REPO_ROOT, tag, require_bench_rigor=True)
        check_req = next(c for c in rep_req["checks"] if c["name"] == "bench_rigor_gate")
        self.assertEqual(check_req["status"], "FAIL")
        self.assertIn("MISSING_BENCH_LEDGER", check_req["detail"])

        # CLI smoke for --bench-ledger
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "bad_rigor.json"
            bad_path.write_text(json.dumps(tbrg._to_two_arm(tbrg._make_clean_suite())), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(PACKAGING_DIR / "release_preflight.py"), "--tag", tag, "--bench-ledger", str(bad_path), "--json"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            check_cli = next(c for c in report["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_cli["status"], "FAIL")
            self.assertIn("MISSING_UPSTREAM_STOCK_ARM", check_cli["detail"])

    def test_publish_cli_end_to_end_against_local_git_origin_and_http_api(self):
        import http.server
        import os
        import threading
        import tomllib
        from tools.sandrune.tests import test_bench_rigor_gate as fixtures

        ver = tomllib.loads((REPO_ROOT / "packaging/pypi/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        tag = f"v{ver}"
        ledger_rel = f"docs/sandrune/receipts/release_{tag}_rigor.json"

        releases = [
            {"tag_name": "v9.0.0", "draft": True, "prerelease": False, "published_at": "2026-12-30T00:00:00Z"},
            {"tag_name": "v0.0.0", "draft": False, "prerelease": False, "published_at": "2026-12-01T00:00:00Z"},
        ]

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(releases).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                bare, clone, editor = root / "bare.git", root / "clone", root / "editor"
                subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)
                subprocess.run(["git", "config", "receive.shallowUpdate", "true"], cwd=bare, check=True, capture_output=True)
                subprocess.run(["git", "clone", "--shared", "--quiet", str(REPO_ROOT), str(clone)], check=True, capture_output=True)

                def git(cwd, *args):
                    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

                def run_git(cwd, *args):
                    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=cwd, check=True, capture_output=True)

                run_git(clone, "checkout", "-B", "main")
                for repo in (clone,):
                    run_git(repo, "config", "user.name", "E2E")
                    run_git(repo, "config", "user.email", "e2e@example.invalid")
                run_git(clone, "remote", "set-url", "origin", str(bare))
                dirty = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=REPO_ROOT)
                if dirty.strip():
                    subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=clone, input=dirty, check=True)
                    run_git(clone, "add", "-A")
                    run_git(clone, "commit", "-m", "working tree snapshot")
                prior_sha = git(clone, "rev-parse", "HEAD")
                run_git(clone, "tag", "v0.0.0", prior_sha)
                run_git(clone, "commit", "--allow-empty", "-m", "candidate commit")
                cand_sha = git(clone, "rev-parse", "HEAD")

                ledger_rel = f"docs/sandrune/receipts/release_{tag}_rigor.json"
                plan_rel = f"docs/sandrune/receipts/release_{tag}_plan.json"

                def make_suite():
                    data = fixtures._make_clean_suite()
                    for idx, cell in enumerate(data["cells"]):
                        cell["arms"]["candidate"]["sha"] = cand_sha
                        cell["arms"]["prior_release"]["sha"] = prior_sha
                        _add_fixture_evidence(cell, cell_index=idx)
                    data["planned_holm_family_m"] = sum(len(c["comparisons"]) for c in data["cells"])
                    fixtures._finalize(data)
                    return data

                rel_path = clone / ledger_rel
                plan_path = clone / plan_rel
                rel_path.parent.mkdir(parents=True, exist_ok=True)
                initial_suite = make_suite()
                initial_plan = _make_plan_from_suite(initial_suite)
                rel_path.write_text(json.dumps(initial_suite), encoding="utf-8")
                plan_path.write_text(json.dumps(initial_plan), encoding="utf-8")
                run_git(clone, "add", ledger_rel, plan_rel)
                run_git(clone, "commit", "-m", "reviewed evidence and plan")
                run_git(clone, "push", "origin", "main", "refs/tags/v0.0.0")
                run_git(clone, "checkout", "--detach", cand_sha)
                run_git(clone, "update-ref", "refs/remotes/origin/main", prior_sha)

                script = PACKAGING_DIR / "release_preflight.py"
                env = {k: v for k, v in os.environ.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN")}
                env.update(GITHUB_API_URL=f"http://127.0.0.1:{httpd.server_address[1]}",
                           NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")

                def run_cli():
                    return subprocess.run(
                        [sys.executable, str(script), "--tag", tag, "--publish", "--repo-root", str(clone), "--json"],
                        cwd=str(clone), env=env, capture_output=True, text=True, timeout=120,
                    )

                proc = run_cli()
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
                self.assertEqual(checks["bench_rigor_gate"]["status"], "PASS")
                self.assertEqual(checks["bench_plan"]["status"], "PASS")
                self.assertEqual(checks["release_evidence"]["status"], "PASS")
                self.assertIn(cand_sha, checks["release_evidence"]["detail"])

                run_git(root, "clone", "--shared", "--quiet", str(bare), str(editor))
                run_git(editor, "config", "user.name", "E2E")
                run_git(editor, "config", "user.email", "e2e@example.invalid")
                ep = editor / ledger_rel
                epp = editor / plan_rel

                # Missing plan fails closed.
                run_git(editor, "rm", plan_rel)
                run_git(editor, "commit", "-m", "drop plan")
                run_git(editor, "push", "origin", "main")
                proc = run_cli()
                self.assertEqual(proc.returncode, 1, proc.stdout[-500:])
                checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
                self.assertEqual(checks["bench_plan"]["status"], "FAIL")
                self.assertIn("MISSING_BENCH_PLAN", checks["bench_plan"]["detail"])

                # Restore plan, then test reduced claimed_changes vs plan.
                epp.write_text(json.dumps(initial_plan), encoding="utf-8")
                run_git(editor, "add", plan_rel)
                reduced = make_suite()
                reduced["claimed_changes"] = reduced["claimed_changes"][:1]
                ep.write_text(json.dumps(reduced), encoding="utf-8")
                run_git(editor, "commit", "-am", "reduced claims")
                run_git(editor, "push", "origin", "main")
                proc = run_cli()
                self.assertEqual(proc.returncode, 1, proc.stdout[-500:])
                checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
                self.assertEqual(checks["release_evidence"]["status"], "FAIL")
                self.assertIn("plan:claim:", checks["release_evidence"]["detail"])

                # Unauthorized post-hoc waiver fails closed.
                waived = make_suite()
                waived["waived_surfaces"] = [{"tag": "vulkan", "reason": "Post-hoc waiver attempt"}]
                ep.write_text(json.dumps(waived), encoding="utf-8")
                run_git(editor, "commit", "-am", "unauthorized waiver")
                run_git(editor, "push", "origin", "main")
                proc = run_cli()
                self.assertEqual(proc.returncode, 1, proc.stdout[-500:])
                checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
                self.assertEqual(checks["release_evidence"]["status"], "FAIL")
                self.assertIn("unauthorized post-hoc waived_surfaces", checks["release_evidence"]["detail"])

                reg = make_suite()
                c0 = reg["cells"][0]
                c0["pairs"]["candidate"]["tg64_tps"] = [v * 0.74 for v in c0["pairs"]["candidate"]["tg64_tps"]]
                c0["roofline"]["candidate"] = fixtures._roofline(c0["pairs"]["candidate"]["tg64_tps"])
                for obs in c0["raw_pair_observations"]:
                    if obs["arm"] == "candidate":
                        obs["rows"][0]["avg_ts"] = c0["pairs"]["candidate"]["tg64_tps"][obs["pair"]]
                fixtures._finalize(reg)
                ep.write_text(json.dumps(reg), encoding="utf-8")
                run_git(editor, "commit", "-am", "regression evidence")
                run_git(editor, "push", "origin", "main")
                proc = run_cli()
                self.assertEqual(proc.returncode, 1, proc.stdout[-500:])
                checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
                self.assertEqual(checks["bench_rigor_gate"]["status"], "PASS")
                self.assertEqual(checks["release_evidence"]["status"], "FAIL")
                self.assertIn("prior-release regression", checks["release_evidence"]["detail"])

                bad = make_suite()
                for cell in bad["cells"]:
                    if "runtime_counter_proof" in cell:
                        cell["runtime_counter_proof"].pop("turing", None)
                ep.write_text(json.dumps(bad), encoding="utf-8")
                run_git(editor, "commit", "-am", "missing counters evidence")
                run_git(editor, "push", "origin", "main")
                proc = run_cli()
                self.assertEqual(proc.returncode, 1, proc.stdout[-500:])
                checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
                self.assertEqual(checks["release_evidence"]["status"], "FAIL")
                self.assertIn("PR-503", checks["release_evidence"]["detail"])

                # Bidirectional plan-to-suite binding rejects extra cells, claims, and Holm families.
                base_suite = make_suite()
                extra_cell_suite = json.loads(json.dumps(base_suite))
                cloned_cell = json.loads(json.dumps(extra_cell_suite["cells"][0]))
                cloned_cell["cell_id"] = "unexpected_post_hoc_cell"
                extra_cell_suite["cells"].append(cloned_cell)
                extra_cell_errs = release_preflight._publication_errors(extra_cell_suite, cand_sha, prior_sha, plan=initial_plan)
                self.assertTrue(any("unexpected post-hoc suite cell" in e for e in extra_cell_errs), extra_cell_errs)

                extra_claim_suite = json.loads(json.dumps(base_suite))
                extra_claim_suite["claimed_changes"].append({"id": "post-hoc-claim", "required_tags": ["decode"]})
                extra_claim_errs = release_preflight._publication_errors(extra_claim_suite, cand_sha, prior_sha, plan=initial_plan)
                self.assertTrue(any("unexpected post-hoc claimed_changes" in e for e in extra_claim_errs), extra_claim_errs)

                dict_plan = json.loads(json.dumps(initial_plan))
                dict_plan["planned_holm_family_m"] = {"apple_m1:prior_release": 1}
                extra_fam_suite = json.loads(json.dumps(base_suite))
                extra_fam_suite["planned_holm_family_m"] = {"apple_m1:prior_release": 1, "extra_host:prior_release": 2}
                extra_fam_errs = release_preflight._publication_errors(extra_fam_suite, cand_sha, prior_sha, plan=dict_plan)
                self.assertTrue(any("unexpected post-hoc Holm family" in e for e in extra_fam_errs), extra_fam_errs)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
