#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools/sandrune"))
sys.path.insert(0, str(REPO / "tools/sandrune/packaging"))

import bench_rigor_gate as brg  # noqa: E402
import run_release_rigor_bench as prod  # noqa: E402
import release_preflight  # noqa: E402

_CLEAN_HOST_STATE = {
    "load1": 0.1,
    "cpu_count": 4,
    "load_ratio": 0.025,
    "ac_online": True,
    "thermal_c": 45.0,
}


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class TestRunReleaseRigorBench(unittest.TestCase):
    def test_gguf_active_weight_bytes_skips_embedding_when_output_exists(self):
        header = b"GGUF" + struct.pack("<IQQ", 3, 3, 0)
        infos = b""
        rows = b""
        expected = 0
        for name, dims, gtype, nblocks in (
            ("token_embd.weight", [256, 4], 12, 1),
            ("blk.0.ffn.weight", [256, 4], 12, 4),
            ("output.weight", [256, 4], 12, 4),
        ):
            infos += _gguf_str(name) + struct.pack("<I2QIQ", len(dims), dims[0], dims[1], gtype, 0)
            rows += b"\x00" * (144 * nblocks)
            if name != "token_embd.weight":
                expected += 144 * nblocks
        header += infos
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.gguf"
            p.write_bytes(header + rows)
            self.assertEqual(prod.gguf_active_weight_bytes(p), expected)

    def test_grade_output_ignores_prompt_digits(self):
        prompt = "What is 17*3 mod 20? Answer:"
        self.assertTrue(prod.grade_output(prompt + " 51", prompt, 51))
        self.assertTrue(prod.grade_output(prompt + " 51 [end of text]\n", prompt, 51))
        self.assertTrue(prod.grade_output(prompt + " 51\nQ:", prompt, 51))
        self.assertFalse(prod.grade_output(prompt + " 17 then 51", prompt, 51))
        self.assertFalse(prod.grade_output(prompt + " 17", prompt, 51))

    def test_summarize_task_pair_refuses_zero_solved(self):
        runs = [{"ok": False, "wall_s": 1.0, "compute_s": 0.5, "out_tokens": 5, "gen_tps": 10.0}] * 2
        with self.assertRaises(ValueError):
            prod.summarize_task_pair(runs)

    def test_failures_and_startup_are_charged_to_solved_tasks(self):
        attempt = {"ok": True, "wall_s": 4.0, "compute_s": 0.5, "out_tokens": 5, "gen_tps": 10.0}
        both = prod.summarize_task_pair([attempt, attempt])
        one = prod.summarize_task_pair([attempt, dict(attempt, ok=False)])
        self.assertEqual(both["sec_per_solved_task"], 4.0)
        self.assertEqual(one["sec_per_solved_task"], 8.0)
        self.assertEqual(one["solved_tasks_per_sec"], 0.125)
        self.assertEqual(one["tokens_per_solved_task"], 10)

    def test_mixed_pair_is_not_a_successful_task(self):
        candidate_answers = iter(("42", "42", "17"))  # Pilot, first attempt, second attempt.

        def completion(argv, cwd, timeout_s):
            output = next(candidate_answers) if Path(argv[0]).parent.name == "candidate" else "42"
            return output, "", 2.0

        with mock.patch.object(prod, "TASK_SPECS", [("Compute 17 + 25.", 42)]), \
                mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE), \
                mock.patch.object(prod, "parse_perf", return_value=(1, 10.0, 0.5)), \
                mock.patch.object(prod, "run_proc", side_effect=completion):
            result = prod.run_task_cell(model=Path("q4.gguf"), bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO)
        self.assertEqual(result["baseline_passed"], 1)
        self.assertEqual(result["candidate_passed"], 0)
        self.assertEqual(result["pairs"]["candidate"]["sec_per_solved_task"], [4.0])

    def test_failed_process_check_cannot_certify_an_idle_host(self):
        with mock.patch.object(prod.subprocess, "run", return_value=mock.Mock(returncode=2, stdout="")):
            with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                prod.external_load_clean()

    def _repack_cell(self, *, bypass=False, n_pairs=12, runs_log=None, arm_shas=None, row_commit=None, n_depth=0):
        candidate_runs = 0

        def bench(argv, cwd, timeout_s):
            nonlocal candidate_runs
            self.assertIn("--verbose", argv)
            arm = Path(argv[0]).parent.name
            row = {"n_prompt": 0, "n_gen": 64, "n_depth": n_depth, "n_gpu_layers": 0, "avg_ts": 30}
            if row_commit is not None:
                row["build_commit"] = row_commit(arm) if callable(row_commit) else row_commit
            log = "repack: repack tensor blk.0.weight with q2_K_8x4\n"
            if arm == "candidate":
                candidate_runs += 1
                if candidate_runs % 2 == 0:
                    layout = "q4_K_8x4" if bypass else "q2_K_8x8"
                    log = f"repack: repack tensor blk.0.weight with {layout}\n"
            return json.dumps([row]), log, 2.5

        with mock.patch.object(prod.platform, "machine", return_value="arm64"), \
                mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE), \
                mock.patch.object(prod, "run_proc", side_effect=bench):
            return prod.run_bench_cell(
                cell_id="q2", task="tg64", metric="tg64_tps", model=Path("q2.gguf"),
                model_rel="models/q2.gguf", quant="Q2_K", ngl=0, n_prompt=0, n_gen=64,
                extra_tags=["decode", "q2_k"], binary_name="llama-bench",
                bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO,
                n_pairs=n_pairs, runs_log=runs_log, arm_shas=arm_shas,
            )

    def test_baseline_repacking_and_candidate_tokens_do_not_prove_repacking(self):
        with self.assertRaisesRegex(RuntimeError, "no ARM Q2_K"):
            self._repack_cell(bypass=True)

    def test_verify_binary_commit_checks_stdout_and_stderr(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sha = "a" * 40
            for idx, (stream, text, exp, should_ok) in enumerate((
                ("stderr", f"version: 1.0 (build 1, commit {sha[:12]})\n", sha, True),
                ("stdout", f"version: 1.0 (build 1, commit {sha})\n", sha, True),
                ("stderr", "version: 1.0 (build 1, commit deadbeef)\n", sha, False),
                ("stderr", "version: 1.0 (build 1, commit unknown)\n", sha, False),
                ("stderr", "no commit here\n", sha, False),
            )):
                b = root / f"bin_{idx}"
                b.write_text(f"#!/usr/bin/env python3\nimport sys\nsys.{stream}.write({text!r})\n", encoding="utf-8")
                b.chmod(b.stat().st_mode | stat.S_IXUSR)
                if should_ok:
                    meta = prod.verify_binary_commit(b, exp, root)
                    self.assertEqual(len(meta["binary_sha256"]), 64)
                    self.assertTrue(exp.startswith(meta["verified_build_commit"]))
                else:
                    with self.assertRaises(RuntimeError):
                        prod.verify_binary_commit(b, exp, root)

    def test_run_bench_cell_observes_ctx_rejects_bad_commit_and_logs_jsonl(self):
        shas = {"upstream_stock": "1" * 40, "prior_release": "2" * 40, "candidate": "3" * 40}
        with tempfile.TemporaryDirectory() as td:
            runs_log = Path(td) / "runs.jsonl"
            spec = self._repack_cell(
                n_pairs=1, runs_log=runs_log, arm_shas=shas,
                row_commit=lambda arm: shas[arm][:10], n_depth=128,
            )
            self.assertEqual(spec["ctx"], 192)
            lines = [json.loads(ln) for ln in runs_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 6)
            self.assertTrue(all(ln["host_clean"] is True and ln["cell_id"] == "q2" for ln in lines))
            with self.assertRaisesRegex(RuntimeError, "build_commit"):
                self._repack_cell(n_pairs=1, arm_shas=shas, row_commit="f" * 10)

    def test_build_suite_passes_rigor_and_publication_contract(self):
        shas = {
            "upstream_stock": "1" * 40, "prior_release": "2" * 40, "candidate": "3" * 40,
        }

        def arm_meta(label: str) -> dict[str, dict[str, str]]:
            return {
                arm: {
                    "verified_build_commit": shas[arm],
                    "binary_sha256": hashlib.sha256(f"{label}:{arm}".encode()).hexdigest(),
                }
                for arm in prod.ARMS
            }

        cell_specs = []
        for idx, (task, metric) in enumerate((("tg64", "tg64_tps"), ("pp512", "pp512_tps"))):
            base = 20.0 if task == "tg64" else 200.0
            pairs = {
                "upstream_stock": [base * (1.0 + 0.01 * i) for i in range(12)],
                "prior_release": [base * (1.0 + 0.01 * i) for i in range(12)],
                "candidate": [base * (1.03 + 0.01 * i) for i in range(12)],
            }
            raw_obs = [
                {
                    "pair": p, "arm": arm, "wall_s": 1.0, "build_commit": shas[arm],
                    "rows": [{"avg_ts": pairs[arm][p], "n_gen": 64 if task == "tg64" else 0, "n_prompt": 0 if task == "tg64" else 512, "n_depth": 0}],
                }
                for p in range(12) for arm in prod.ABCCBA
            ]
            cell_specs.append({
                "cell_id": f"c{idx}", "task": task, "metric": metric, "pairs": pairs,
                "exercised_tags": ["metal"], "platform": "apple_m1", "backend": "Metal",
                "model_path": "models/q4.gguf", "quant": "Q4_K_M", "ctx": 64 if task == "tg64" else 512,
                "tail_flags": ["-m", "models/q4.gguf", "-r", "1"], "binary_name": "llama-bench",
                "host_unconfounded": True, "runtime_counter_proof": {}, "raw_observations": raw_obs,
                "arm_meta": arm_meta(f"c{idx}"),
            })
        repack = self._repack_cell(arm_shas=shas, row_commit=lambda arm: shas[arm])
        repack["arm_meta"] = arm_meta("q2")
        cell_specs.append(repack)
        tpairs = {
            arm: {"tg_tps": [(20.0 + (0.5 if arm == "candidate" else 0.0)) + 0.05 * i for i in range(12)],
                  "sec_per_solved_task": [s for s in sec],
                  "compute_s_per_solved_task": [s * 0.5 for s in sec],
                  "solved_tasks_per_sec": [1.0 / s for s in sec],
                  "tokens_per_solved_task": [(30.0 - (0.5 if arm == "candidate" else 0.0)) + 0.02 * i for i in range(12)]}
            for arm in prod.ARMS
            for sec in [[(2.0 - (0.06 if arm == "candidate" else 0.0)) + 0.005 * i for i in range(12)]]
        }
        raw_tasks = [
            {
                "pair": p, "arm": arm, "ok": True,
                "wall_s": tpairs[arm]["sec_per_solved_task"][p],
                "compute_s": tpairs[arm]["sec_per_solved_task"][p] * 0.5,
                "out_tokens": int(round(tpairs[arm]["tokens_per_solved_task"][p])),
                "gen_tps": tpairs[arm]["tg_tps"][p],
                "output_sha256": "a" * 64,
            }
            for p in range(12) for arm in prod.ABCCBA
        ]
        # Align tokens_per_solved_task to integer out_tokens matching raw attempts.
        for arm in prod.ARMS:
            tpairs[arm]["tokens_per_solved_task"] = [float(int(round(v))) for v in tpairs[arm]["tokens_per_solved_task"]]
        tcell = {
            "cell_id": "task", "platform": "apple_m1", "backend": "Metal", "ctx": 4096,
            "usable_ctx_tokens": 4096, "n_tasks": 12, "baseline_passed": 12, "candidate_passed": 12,
            "exercised_tags": ["metal", "task_arena"], "host_unconfounded": True,
            "pairs": tpairs, "raw_tasks": raw_tasks, "arm_meta": arm_meta("task"),
            "metric_definition": "test", "tail_flags_no_prompt": ["-m", "models/q4.gguf"], "first_prompt": "p",
        }
        suite = prod.build_suite(
            cell_specs=cell_specs, task_cell_spec=tcell, active_bytes_q4=2.0e9, active_bytes_q2=1.0e9,
            pin_peak_gbs=68.25, stream_roof_gbs=52.0, model_sha_q4="a" * 64, model_sha_q2="b" * 64,
            model_path_q4="models/q4.gguf", model_path_q2="models/q2.gguf", shas=shas,
        )
        self.assertEqual(suite["waived_surfaces"], [])
        self.assertEqual(suite["cells"][0]["runtime_counter_proof"], {})
        self.assertNotIn("runtime_counter_proof", suite["cells"][-1])
        self.assertEqual(suite["cells"][2]["runtime_counter_proof"], {"q2_k_arm_repack": [1] * 12})
        res = brg.validate_suite(suite, mode="release")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(release_preflight._publication_errors(suite, shas["candidate"], shas["prior_release"]), [])

    def test_smoke_cli_end_to_end_with_shims_and_git_repo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, env=env, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Smoke"], cwd=repo, env=env, check=True)
            subprocess.run(["git", "config", "user.email", "smoke@example.invalid"], cwd=repo, env=env, check=True)
            subprocess.run(["git", "commit", "--allow-empty", "-m", "upstream"], cwd=repo, env=env, check=True, capture_output=True)
            up_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True).strip()
            subprocess.run(["git", "commit", "--allow-empty", "-m", "prior"], cwd=repo, env=env, check=True, capture_output=True)
            prior_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True).strip()
            (repo / "README.md").write_text("smoke\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=repo, env=env, check=True)
            subprocess.run(["git", "commit", "-m", "candidate"], cwd=repo, env=env, check=True, capture_output=True)
            cand_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True).strip()

            def make_gguf(path: Path) -> None:
                header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
                header += _gguf_str("blk.0.ffn.weight") + struct.pack("<I2QIQ", 2, 256, 4, 12, 0)
                header += _gguf_str("output.weight") + struct.pack("<I2QIQ", 2, 256, 4, 12, 0)
                path.write_bytes(header + b"\x00" * (144 * 8))

            q4 = root / "q4.gguf"
            q2 = root / "q2.gguf"
            make_gguf(q4)
            make_gguf(q2)

            tasks_file = root / "tasks.json"
            tasks_file.write_text(json.dumps({
                "task_suite_id": "smoke-custom-v1",
                "tasks": [{"prompt": "Q: 2 + 2?\nA:", "expected": "4"}],
            }), encoding="utf-8")

            def make_shim(dirpath: Path, name: str, sha: str, salt: str, kind: str) -> None:
                dirpath.mkdir(parents=True, exist_ok=True)
                if kind == "bench":
                    code = f"""#!/usr/bin/env python3
import json, sys
# salt={salt}
if "--version" in sys.argv:
    sys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")
    raise SystemExit(0)
def arg(flag, default=0):
    return int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
if "--verbose" in sys.argv:
    sys.stderr.write("repack: repack tensor blk.0.weight with q2_K_8x8\\n")
print(json.dumps([{{"n_prompt": arg("-p"), "n_gen": arg("-n"), "n_depth": 0, "n_gpu_layers": arg("-ngl"), "avg_ts": 25.0, "build_commit": "{sha}"}}]))
"""
                else:
                    code = f"""#!/usr/bin/env python3
import sys
# salt={salt}
if "--version" in sys.argv:
    sys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")
    raise SystemExit(0)
prompt = sys.argv[sys.argv.index("-p") + 1]
sys.stdout.write(prompt + " 4 [end of text]\\n")
sys.stderr.write("common_perf_print: eval time = 100.0 ms / 1 tokens (10.0 tokens per second)\\n")
sys.stderr.write("common_perf_print: total time = 120.0 ms / 1 tokens\\n")
"""
                exe = dirpath / name
                exe.write_text(code, encoding="utf-8")
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

            shas = {"upstream_stock": up_sha, "prior_release": prior_sha, "candidate": cand_sha}
            metal_dirs, cpu_dirs, cli_dirs = [], [], []
            for arm in prod.ARMS:
                md, cd, xd = root / "m" / arm, root / "c" / arm, root / "x" / arm
                make_shim(md, "llama-bench", shas[arm], f"m-{arm}", "bench")
                make_shim(cd, "llama-bench", shas[arm], f"c-{arm}", "bench")
                make_shim(xd, "llama-completion", shas[arm], f"x-{arm}", "cli")
                metal_dirs.append(md)
                cpu_dirs.append(cd)
                cli_dirs.append(xd)

            plan_path = root / "plan.json"
            model_sha = prod.sha256_file(q4)
            plan = {
                "schema": brg.SCHEMA,
                "suite_id": "smoke-plan",
                "claimed_changes": [{"id": "w8-q2k-arm-repack", "required_tags": ["q2_k_arm_repack"]}],
                "waived_surfaces": [],
                "cells": [{
                    "cell_id": "apple_m1_cpu_q2k_tg64",
                    "kind": "throughput",
                    "task": "tg64",
                    "platform": "apple_m1",
                    "backend": "CPU",
                    "model_path": "models/q2.gguf",
                    "model_sha256": prod.sha256_file(q2),
                    "quant": "Q2_K",
                    "kv_type": "f16",
                    "n_ctx": 64,
                    "cli_flags": ["-m", "models/q2.gguf"],
                    "iso_config": True,
                    "args_by_arm": {a: [f"bin/{a}/llama-bench", "-m", "models/q2.gguf"] for a in prod.ARMS},
                    "arms": {a: {"sha": shas[a], "binary": f"bin/{a}/llama-bench"} for a in prod.ARMS},
                    "planned_pairs": 12,
                    "cold_launch_r1": True,
                    "schedule": "ABCCBA",
                    "exercised_tags": ["decode", "q2_k", "cpu_arm", "q2_k_arm_repack"],
                }, {
                    "cell_id": "apple_m1_cpu_task_arena",
                    "kind": "task_arena",
                    "task": "task_arena",
                    "platform": "apple_m1",
                    "backend": "CPU",
                    "model_path": "models/q4.gguf",
                    "model_sha256": model_sha,
                    "quant": "Q4_K_M",
                    "kv_type": "f16",
                    "n_ctx": 4096,
                    "cli_flags": ["-m", "models/q4.gguf"],
                    "iso_config": True,
                    "args_by_arm": {a: [f"bin/{a}/llama-completion", "-m", "models/q4.gguf"] for a in prod.ARMS},
                    "arms": {a: {"sha": shas[a], "binary": f"bin/{a}/llama-completion"} for a in prod.ARMS},
                    "planned_pairs": 12,
                    "n_tasks": 12,
                    "usable_ctx_tokens": 4096,
                    "planned_metrics": list(brg.TASK_EFFICIENCY_METRICS),
                    "cold_launch_r1": True,
                    "schedule": "ABCCBA",
                    "exercised_tags": ["cpu_arm", "task_arena"],
                }],
            }
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            out_json = root / "out" / "suite.json"
            raw_dir = root / "raw"
            argv = [
                "--model-q4", str(q4), "--model-q2", str(q2),
                *[x for d in metal_dirs for x in ("--bench-bin-dir", str(d))],
                *[x for d in cpu_dirs for x in ("--cpu-bench-bin-dir", str(d))],
                *[x for d in cli_dirs for x in ("--cli-bin-dir", str(d))],
                "--upstream-sha", up_sha, "--prior-sha", prior_sha, "--candidate-sha", cand_sha,
                "--git-repo", str(repo), "--plan", str(plan_path),
                "--tasks-file", str(tasks_file), "--smoke",
                "--out", str(out_json), "--raw-dir", str(raw_dir),
            ]
            with mock.patch.object(prod.platform, "machine", return_value="arm64"), \
                    mock.patch.object(prod, "external_load_clean", return_value=True), \
                    mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE):
                rc = prod.main(argv)
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_json.with_suffix(".report.json").is_file())
            self.assertTrue((raw_dir / "runs.jsonl").is_file())
            for cid in (
                "apple_m1_metal_q4km_tg64", "apple_m1_metal_q4km_pp512",
                "apple_m1_cpu_q2k_tg64", "apple_m1_cpu_task_arena",
            ):
                self.assertTrue((raw_dir / f"{cid}.cell.json").is_file())
            suite = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(suite["smoke_run"])
            self.assertEqual(suite["touched_paths"], ["README.md"])
            self.assertEqual(suite["cells"][-1]["task_suite_id"], "smoke-custom-v1")
            self.assertEqual(len(suite["cells"][-1]["task_suite_sha256"]), 64)
            report = json.loads(out_json.with_suffix(".report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["smoke_ok"])
            self.assertFalse(report["rigor_ok"])
            self.assertIn("UNDERPOWERED_PAIRS", report["codes"])
            runs = [json.loads(ln) for ln in (raw_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(runs), 24)

    def test_grade_arena_task_all_graders_and_quality_delta_pilot(self):
        self.assertTrue(prod.grade_arena_task("P\n42\n", "P", {"grader": "exact_int", "expected": 42}))
        self.assertFalse(prod.grade_arena_task("P\n41\n", "P", {"grader": "exact_int", "expected": 42}))
        self.assertTrue(prod.grade_arena_task("P\nBETA\n", "P", {"grader": "exact_token", "expected": "BETA"}))
        self.assertTrue(prod.grade_arena_task(
            'P\n{"a": 1, "b": true}\n', "P",
            {"grader": "json_schema_match", "expected": {"required_keys": ["a", "b"], "exact_values": {"a": 1, "b": True}}},
        ))
        self.assertFalse(prod.grade_arena_task(
            'P\n{"a": 1, "b": 1}\n', "P",
            {"grader": "json_schema_match", "expected": {"required_keys": ["a", "b"], "exact_values": {"a": 1, "b": True}}},
        ))
        self.assertTrue(prod.grade_arena_task(
            "P\nvalue=XYZ-9\n", "P",
            {"grader": "regex_group", "expected": {"pattern": r"value=([A-Z0-9-]+)", "group": 1, "value": "XYZ-9"}},
        ))

        # quality_delta=True must not abort when baseline fails pilot.
        arena_tasks = [{"id": "t1", "category": "code_trace", "ctx_tier": "standard_4k", "max_tokens": 64, "stop_sequences": [], "prompt": "Q?", "grader": "exact_int", "expected": 7}]

        def comp_fn(argv, cwd, timeout_s):
            return ("Q? 7" if Path(argv[0]).parent.name == "candidate" else "Q? 0"), "", 2.0

        with mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE), \
                mock.patch.object(prod, "parse_perf", return_value=(1, 10.0, 0.5)), \
                mock.patch.object(prod, "run_proc", side_effect=comp_fn):
            cell = prod.run_task_cell(
                model=Path("q4.gguf"), bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO,
                arena_tasks=arena_tasks, quality_delta=True,
            )
        self.assertEqual(cell["baseline_passed"], 0)
        self.assertEqual(cell["candidate_passed"], 1)
        self.assertEqual(cell["stratum"], "correctness_rescue")
        self.assertTrue(cell["quality_delta"])
        self.assertIn("host_samples", cell["raw_tasks"][0])
        self.assertGreaterEqual(cell["raw_tasks"][0]["load_s"], 0.0)

        # build_suite must handle ragged correctness_rescue arrays without crashing.
        suite = prod.build_suite(
            cell_specs=[],
            task_cell_spec=cell,
            active_bytes_q4=1e9,
            active_bytes_q2=0.5e9,
            pin_peak_gbs=100.0,
            stream_roof_gbs=80.0,
            model_sha_q4="a" * 64,
            model_sha_q2="b" * 64,
            model_path_q4="models/q4.gguf",
            model_path_q2="models/q2.gguf",
            shas={"upstream_stock": "1" * 40, "prior_release": "2" * 40, "candidate": "3" * 40},
            claimed_changes=[{"id": "rescue", "required_tags": [prod._host_cpu_tag()]}],
        )
        self.assertEqual(suite["cells"][0]["comparisons"], [])

    def test_long_16k_ctx_auto_bump_and_multi_task_per_pair(self) -> None:
        arena_tasks = [
            {"id": "t_std", "category": "code_trace", "ctx_tier": "standard_4k", "max_tokens": 64, "stop_sequences": [], "prompt": "Q1?", "grader": "exact_int", "expected": 7},
            {"id": "t_16k", "category": "long_context", "ctx_tier": "long_16k", "max_tokens": 64, "stop_sequences": [], "prompt": "Q2?", "grader": "exact_int", "expected": 9},
        ]
        seen_ctx: dict[str, str] = {}

        def comp_fn(argv, cwd, timeout_s):
            prompt = argv[argv.index("-p") + 1]
            seen_ctx[prompt] = argv[argv.index("-c") + 1]
            # Partial solve: t_std passes on all arms, t_16k fails identically on all arms.
            ans = "7" if prompt == "Q1?" else "wrong"
            return f"{prompt}\n{ans}\n", "", 2.0

        with mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE), \
                mock.patch.object(prod, "parse_perf", return_value=(4, 20.0, 0.5)), \
                mock.patch.object(prod, "run_proc", side_effect=comp_fn):
            cell = prod.run_task_cell(
                model=Path("q4.gguf"), bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO,
                arena_tasks=arena_tasks, ctx=4096, n_pairs=2,
            )
        self.assertEqual(seen_ctx["Q1?"], "4096")
        self.assertEqual(seen_ctx["Q2?"], "16384")
        self.assertEqual(cell["ctx"], 16384)
        self.assertEqual(cell["usable_ctx_tokens"], 16384)
        self.assertEqual(cell["baseline_passed"], 1)
        self.assertEqual(cell["candidate_passed"], 1)
        self.assertEqual(cell["pilot_parity_exact"], 2)
        self.assertEqual(len(cell["pairs"]["candidate"]["compute_s_per_solved_task"]), 2)
        self.assertAlmostEqual(cell["pairs"]["candidate"]["compute_s_per_solved_task"][0], 1.0, places=6)

    def test_parse_perf_immediate_eos_inf_rate(self) -> None:
        stderr = (
            "0.08.653.194 I common_perf_print:        eval time =       0.00 ms /     1 runs   "
            "(    0.00 ms per token,      inf tokens per second)\n"
            "0.08.653.195 I common_perf_print:       total time =    5058.82 ms /    69 tokens\n"
        )
        with self.assertRaises(ValueError):
            prod.parse_perf(stderr)
        n, rate, compute_s = prod.parse_perf(stderr, allow_zero_eval=True)
        self.assertEqual(n, 1)
        self.assertEqual(rate, 0.0)
        self.assertAlmostEqual(compute_s, 5.05882, places=5)

    def test_binary_bundle_sha256_static_fallback_and_symlink_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = root / "llama-bench"
            exe.write_bytes(b"thin-exe")
            self.assertEqual(prod.binary_bundle_sha256(exe), prod.sha256_file(exe))

            lib_real = root / "libggml.1.2.0.dylib"
            lib_real.write_bytes(b"ggml-v1")
            (root / "libggml.dylib").symlink_to(lib_real.name)
            (root / "libggml.0.dylib").symlink_to(lib_real.name)
            lib_other = root / "libllama.0.so.1"
            lib_other.write_bytes(b"llama-v1")
            (root / "libllama.so").symlink_to(lib_other.name)
            (root / "libunrelated.dylib").write_bytes(b"ignored")
            (root / "ggml-notes.dll.bak").write_bytes(b"ignored")

            expected = prod.sha256_text(
                f"exe:llama-bench:{prod.sha256_file(exe)}\n"
                f"lib:libggml.1.2.0.dylib:{prod.sha256_file(lib_real)}\n"
                f"lib:libllama.0.so.1:{prod.sha256_file(lib_other)}\n"
            )
            self.assertEqual(prod.binary_bundle_sha256(exe), expected)

    def test_binary_bundle_digest_distinguishes_shared_libs_and_detects_identical_bundles(self):
        sha = "b" * 40
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            metas = {}
            for idx, lib_bytes in enumerate((b"old-lib", b"new-lib", b"new-lib")):
                d = root / f"arm{idx}"
                d.mkdir()
                exe = d / "llama-bench"
                exe.write_text(
                    "#!/usr/bin/env python3\nimport sys\n"
                    f"sys.stderr.write('version: 1.0 (build 1, commit {sha})\\n')\n",
                    encoding="utf-8",
                )
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
                (d / "libggml.0.dylib").write_bytes(lib_bytes)
                metas[idx] = prod.verify_binary_commit(exe, sha, d)
            self.assertNotEqual(metas[0]["binary_sha256"], metas[1]["binary_sha256"])
            self.assertEqual(metas[1]["binary_sha256"], metas[2]["binary_sha256"])
            self.assertEqual(metas[0]["executable_sha256"], metas[1]["executable_sha256"])
            self.assertEqual(metas[0]["executable_sha256"], prod.sha256_file(root / "arm0" / "llama-bench"))
            self.assertEqual(len({metas[1]["binary_sha256"], metas[2]["binary_sha256"]}), 1)

    def test_external_load_clean_excludes_selected_pids_but_detects_llama_server(self):
        my_pid = os.getpid()
        child_pid = 424242
        pg_out = (
            f"{my_pid} python3 run_release_rigor_bench.py\n"
            f"{child_pid} /opt/sr/bin/llama-bench -m models/q4.gguf\n"
            "515151 /opt/sr/bin/llama-server -m models/q4.gguf\n"
            "616161 pgrep -fl llama-\n"
        )
        with mock.patch.object(prod.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=pg_out)):
            self.assertFalse(prod.external_load_clean())
            self.assertFalse(prod.external_load_clean(exclude_pids={my_pid}))
            self.assertFalse(prod.external_load_clean(exclude_pids={my_pid, child_pid}))
        pg_clean = f"{my_pid} python3 run_release_rigor_bench.py\n{child_pid} /opt/sr/bin/llama-bench\n"
        with mock.patch.object(prod.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=pg_clean)):
            self.assertFalse(prod.external_load_clean())
            self.assertTrue(prod.external_load_clean(exclude_pids={my_pid, child_pid}))

    def test_run_proc_with_mid_sampling_excludes_confirmed_child_pid(self):
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "child.pid"
            code = (
                "import os, pathlib, time; "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                "time.sleep(0.35)"
            )
            seen_excludes: list[set[int] | None] = []

            def fake_load(exclude_pids=None):
                seen_excludes.append(None if exclude_pids is None else set(exclude_pids))
                return True

            with mock.patch.object(prod, "external_load_clean", side_effect=fake_load), \
                    mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE):
                out, err, wall, clean, samples = prod._run_proc_with_mid_sampling(
                    [sys.executable, "-c", code], Path(td), timeout_s=10.0, sample_interval_s=0.05
                )
            child_pid = int(pid_file.read_text(encoding="utf-8"))
            self.assertTrue(clean)
            self.assertEqual(out, "")
            self.assertEqual(err, "")
            self.assertGreaterEqual(wall, 0.2)
            self.assertEqual(samples[0]["phase"], "pre")
            self.assertEqual(samples[-1]["phase"], "post")
            self.assertTrue(any(s["phase"] == "mid" for s in samples))
            self.assertTrue(
                any(pid_set is not None and child_pid in pid_set and os.getpid() in pid_set for pid_set in seen_excludes)
            )

    def test_run_proc_with_mid_sampling_popen_error_paths(self):
        with mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE):
            with self.assertRaisesRegex(RuntimeError, "Command failed rc=3"):
                prod._run_proc_with_mid_sampling(
                    [sys.executable, "-c", "raise SystemExit(3)"], REPO,
                    timeout_s=10.0, sample_interval_s=5.0,
                )
            with self.assertRaises(subprocess.TimeoutExpired):
                prod._run_proc_with_mid_sampling(
                    [sys.executable, "-c", "import time; time.sleep(5)"], REPO,
                    timeout_s=0.1, sample_interval_s=5.0,
                )

    def test_run_bench_cell_propagates_platform_and_gpu_backend(self):
        def bench(argv, cwd, timeout_s):
            return json.dumps([{
                "n_prompt": 0, "n_gen": 64, "n_depth": 0, "n_gpu_layers": 99, "avg_ts": 30.0,
            }]), "", 1.0

        with mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE), \
                mock.patch.object(prod, "run_proc", side_effect=bench):
            metal = prod.run_bench_cell(
                cell_id="apple_m4_metal_q4km_tg64", task="tg64", metric="tg64_tps",
                model=Path("q4.gguf"), model_rel="models/q4.gguf", quant="Q4_K_M",
                ngl=99, n_prompt=0, n_gen=64, extra_tags=["decode"], binary_name="llama-bench",
                bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO, n_pairs=1,
                platform_name="apple_m4", gpu_backend="Metal",
            )
            vulkan = prod.run_bench_cell(
                cell_id="turing_rtx2060_vulkan_q4km_tg64", task="tg64", metric="tg64_tps",
                model=Path("q4.gguf"), model_rel="models/q4.gguf", quant="Q4_K_M",
                ngl=99, n_prompt=0, n_gen=64, extra_tags=["decode"], binary_name="llama-bench",
                bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO, n_pairs=1,
                platform_name="turing_rtx2060", gpu_backend="Vulkan",
            )
        self.assertEqual(metal["platform"], "apple_m4")
        self.assertEqual(metal["backend"], "Metal")
        self.assertIn("metal", metal["exercised_tags"])
        self.assertEqual(vulkan["platform"], "turing_rtx2060")
        self.assertEqual(vulkan["backend"], "Vulkan")
        self.assertIn("vulkan", vulkan["exercised_tags"])

    def test_build_suite_preserves_pilot_parity_exact_and_task_suite_digest(self):
        def comp_fn(argv, cwd, timeout_s):
            return "Q? 7", "", 2.0

        arena_tasks = [{
            "id": "t1", "category": "code_trace", "ctx_tier": "standard_4k", "max_tokens": 64,
            "stop_sequences": [], "prompt": "Q?", "grader": "exact_int", "expected": 7,
        }]
        with mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE), \
                mock.patch.object(prod, "parse_perf", return_value=(1, 10.0, 0.5)), \
                mock.patch.object(prod, "run_proc", side_effect=comp_fn):
            cell = prod.run_task_cell(
                model=Path("q4.gguf"), bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO,
                arena_tasks=arena_tasks, n_pairs=1,
                task_suite_id="builtin-arithmetic-smoke-v1", task_suite_sha256="c" * 64,
            )
        self.assertEqual(cell["pilot_parity_exact"], 1)
        suite = prod.build_suite(
            cell_specs=[], task_cell_spec=cell, active_bytes_q4=1e9, active_bytes_q2=0.5e9,
            pin_peak_gbs=120.0, stream_roof_gbs=95.0,
            model_sha_q4="a" * 64, model_sha_q2="b" * 64,
            model_path_q4="models/q4.gguf", model_path_q2="models/q2.gguf",
            shas={"upstream_stock": "1" * 40, "prior_release": "2" * 40, "candidate": "3" * 40},
        )
        tcell = suite["cells"][0]
        self.assertEqual(tcell["pilot_parity_exact"], 1)
        self.assertEqual(tcell["task_suite_sha256"], "c" * 64)

    def test_macos_pmset_ac_battery_and_thermal_probes(self):
        def fake_run(argv, **kwargs):
            self.assertEqual(kwargs.get("timeout"), 2)
            if argv[:3] == ["pmset", "-g", "batt"]:
                return mock.Mock(
                    returncode=0,
                    stdout="Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining present: true\n",
                    stderr="",
                )
            if argv[:3] == ["pmset", "-g", "therm"]:
                return mock.Mock(
                    returncode=0,
                    stdout="Note: No thermal warning level has been recorded\n"
                           "Note: No performance warning level has been recorded\n"
                           "Note: No CPU power status has been recorded\n"
                           "CPU_Speed_Limit            = 100\n",
                    stderr="",
                )
            raise AssertionError(f"unexpected argv: {argv}")

        with mock.patch.object(prod.sys, "platform", "darwin"), \
                mock.patch.object(prod.subprocess, "run", side_effect=fake_run):
            state = prod.sample_host_state()
        self.assertTrue(state["ac_online"])
        self.assertEqual(state["cpu_speed_limit_pct"], 100)

        def fake_battery(argv, **kwargs):
            if argv[:3] == ["pmset", "-g", "batt"]:
                return mock.Mock(returncode=0, stdout="Now drawing from 'Battery Power'\n", stderr="")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(prod.sys, "platform", "darwin"), \
                mock.patch.object(prod.subprocess, "run", side_effect=fake_battery):
            batt_state = prod.sample_host_state()
        self.assertFalse(batt_state["ac_online"])
        self.assertIsNone(batt_state["cpu_speed_limit_pct"])

        with mock.patch.object(prod.sys, "platform", "darwin"), \
                mock.patch.object(prod.subprocess, "run", side_effect=OSError("pmset unavailable")):
            fail_state = prod.sample_host_state()
        self.assertIsNone(fail_state["ac_online"])
        self.assertIsNone(fail_state["cpu_speed_limit_pct"])

    def test_thermal_speed_limit_marks_host_unclean_and_gate_accepts_key(self):
        base = dict(_CLEAN_HOST_STATE)
        with mock.patch.object(prod, "external_load_clean", return_value=True):
            with mock.patch.object(prod, "sample_host_state", return_value={**base, "cpu_speed_limit_pct": 100}):
                clean, state = prod._external_load_ok_with_samples()
            self.assertTrue(clean)
            self.assertEqual(state["cpu_speed_limit_pct"], 100)
            with mock.patch.object(prod, "sample_host_state", return_value={**base, "cpu_speed_limit_pct": 94}):
                throttled, _ = prod._external_load_ok_with_samples()
            self.assertFalse(throttled)
        rep = brg._Report()
        brg._check_host_samples(
            [{"host_samples": [{
                "phase": "mid", "clean": True, "ac_online": True,
                "load_ratio": 0.1, "cpu_speed_limit_pct": 100,
            }]}],
            "raw_pair_observations", "cid", rep,
        )
        self.assertEqual(rep.errors(), [])

    def test_platform_m4_main_cell_ids_roofline_builtin_digest_and_parity(self):
        self.assertEqual(prod.PLATFORM_ROOFLINE_DEFAULTS["apple_m4"], (120.0, 95.0))
        self.assertEqual(prod.PLATFORM_ROOFLINE_DEFAULTS["turing_rtx2060"], (336.0, 260.0))
        self.assertEqual(prod.PLATFORM_ROOFLINE_DEFAULTS["rdna2_vangogh"], (88.0, 68.0))
        self.assertEqual(prod.PLATFORM_ROOFLINE_DEFAULTS["jetson_orin_nano"], (68.0, 52.0))
        self.assertEqual(prod.PLATFORM_ROOFLINE_DEFAULTS["apple_m1_pro"], (200.0, 150.0))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, env=env, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "M4"], cwd=repo, env=env, check=True)
            subprocess.run(["git", "config", "user.email", "m4@example.invalid"], cwd=repo, env=env, check=True)

            def commit(msg, touch=None):
                if touch is not None:
                    (repo / touch).write_text("m4\n", encoding="utf-8")
                    subprocess.run(["git", "add", touch], cwd=repo, env=env, check=True)
                subprocess.run(
                    ["git", "commit", "--allow-empty", "-m", msg], cwd=repo, env=env, check=True, capture_output=True
                )
                return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True).strip()

            up_sha = commit("upstream")
            prior_sha = commit("prior")
            cand_sha = commit("candidate", touch="README.md")

            def make_gguf(path: Path) -> None:
                header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
                header += _gguf_str("blk.0.ffn.weight") + struct.pack("<I2QIQ", 2, 256, 4, 12, 0)
                header += _gguf_str("output.weight") + struct.pack("<I2QIQ", 2, 256, 4, 12, 0)
                path.write_bytes(header + b"\x00" * (144 * 8))

            q4 = root / "q4.gguf"
            q2 = root / "q2.gguf"
            make_gguf(q4)
            make_gguf(q2)

            def make_shim(dirpath: Path, name: str, sha: str, salt: str, kind: str) -> None:
                dirpath.mkdir(parents=True, exist_ok=True)
                if kind == "bench":
                    code = f"""#!/usr/bin/env python3
import json, sys
# salt={salt}
if "--version" in sys.argv:
    sys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")
    raise SystemExit(0)
def arg(flag, default=0):
    return int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
if "--verbose" in sys.argv:
    sys.stderr.write("repack: repack tensor blk.0.weight with q2_K_8x8\\n")
print(json.dumps([{{"n_prompt": arg("-p"), "n_gen": arg("-n"), "n_depth": 0, "n_gpu_layers": arg("-ngl"), "avg_ts": 90.0, "build_commit": "{sha}"}}]))
"""
                else:
                    code = f"""#!/usr/bin/env python3
import sys
# salt={salt}
if "--version" in sys.argv:
    sys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")
    raise SystemExit(0)
prompt = sys.argv[sys.argv.index("-p") + 1]
sys.stdout.write(prompt + " 42 [end of text]\\n")
sys.stderr.write("common_perf_print: eval time = 100.0 ms / 1 tokens (10.0 tokens per second)\\n")
sys.stderr.write("common_perf_print: total time = 120.0 ms / 1 tokens\\n")
"""
                exe = dirpath / name
                exe.write_text(code, encoding="utf-8")
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

            shas = {"upstream_stock": up_sha, "prior_release": prior_sha, "candidate": cand_sha}
            metal_dirs, cpu_dirs, cli_dirs = [], [], []
            for arm in prod.ARMS:
                md, cd, xd = root / "m" / arm, root / "c" / arm, root / "x" / arm
                make_shim(md, "llama-bench", shas[arm], f"m-{arm}", "bench")
                make_shim(cd, "llama-bench", shas[arm], f"c-{arm}", "bench")
                make_shim(xd, "llama-completion", shas[arm], f"x-{arm}", "cli")
                metal_dirs.append(md)
                cpu_dirs.append(cd)
                cli_dirs.append(xd)

            out_json = root / "out" / "suite.json"
            raw_dir = root / "raw"
            argv = [
                "--model-q4", str(q4), "--model-q2", str(q2),
                *[x for d in metal_dirs for x in ("--bench-bin-dir", str(d))],
                *[x for d in cpu_dirs for x in ("--cpu-bench-bin-dir", str(d))],
                *[x for d in cli_dirs for x in ("--cli-bin-dir", str(d))],
                "--upstream-sha", up_sha, "--prior-sha", prior_sha, "--candidate-sha", cand_sha,
                "--platform", "apple_m4", "--gpu-backend", "Metal",
                "--smoke",
                "--out", str(out_json), "--raw-dir", str(raw_dir),
            ]
            with mock.patch.object(prod.platform, "machine", return_value="arm64"), \
                    mock.patch.object(prod, "external_load_clean", return_value=True), \
                    mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE):
                rc = prod.main(argv)
            self.assertEqual(rc, 0)
            for cid in (
                "apple_m4_metal_q4km_tg64", "apple_m4_metal_q4km_pp512",
                "apple_m4_cpu_q2k_tg64", "apple_m4_cpu_task_arena",
            ):
                self.assertTrue((raw_dir / f"{cid}.cell.json").is_file())
            suite_text = out_json.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", suite_text)
            self.assertNotIn(str(root), suite_text)
            suite = json.loads(suite_text)
            expected_task_sha = prod.sha256_text(
                json.dumps(
                    {
                        "task_suite_id": prod.TASK_SUITE_ID_DEFAULT,
                        "tasks": [[e, str(a)] for e, a in prod.TASK_SPECS],
                    },
                    sort_keys=True,
                )
            )
            task_cell = suite["cells"][-1]
            self.assertEqual(suite["claimed_changes"], [{"id": "w8-q2k-arm-repack", "required_tags": ["q2_k_arm_repack"]}])
            self.assertEqual(task_cell["cell_id"], "apple_m4_cpu_task_arena")
            self.assertEqual(task_cell["task_suite_id"], prod.TASK_SUITE_ID_DEFAULT)
            self.assertEqual(task_cell["task_suite_sha256"], expected_task_sha)
            self.assertEqual(task_cell["pilot_parity_exact"], 1)
            by_id = {cell["cell_id"]: cell for cell in suite["cells"]}
            self.assertEqual(by_id["apple_m4_metal_q4km_tg64"]["backend"], "Metal")
            self.assertEqual(by_id["apple_m4_cpu_q2k_tg64"]["backend"], "CPU")
            for cell in suite["cells"]:
                self.assertEqual(cell["platform"], "apple_m4")
                if "roofline" in cell:
                    for roof in cell["roofline"].values():
                        self.assertEqual(roof["pin_peak_gbs"], 120.0)
                        self.assertEqual(roof["stream_copy_roof_gbs"], 95.0)
            for meta in by_id["apple_m4_metal_q4km_tg64"]["arms"].values():
                self.assertIn("executable_sha256", meta)
                self.assertIn("shared_libs_count", meta)
                self.assertEqual(len(meta["binary_sha256"]), 64)
                self.assertEqual(len(meta["executable_sha256"]), 64)

    def test_x86_64_multi_platform_e2e_uses_cpu_x86_and_maxq_roofline(self):
        self.assertEqual(prod.PLATFORM_ROOFLINE_DEFAULTS["turing_rtx2060_maxq"], (264.0, 205.0))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def make_gguf(path: Path) -> None:
                header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
                header += _gguf_str("blk.0.ffn.weight") + struct.pack("<I2QIQ", 2, 256, 4, 12, 0)
                header += _gguf_str("output.weight") + struct.pack("<I2QIQ", 2, 256, 4, 12, 0)
                path.write_bytes(header + b"\x00" * (144 * 8))

            q4 = root / "q4.gguf"
            q2 = root / "q2.gguf"
            make_gguf(q4)
            make_gguf(q2)

            def make_shim(dirpath: Path, name: str, sha: str, salt: str, kind: str) -> None:
                dirpath.mkdir(parents=True, exist_ok=True)
                if kind == "bench":
                    code = f"""#!/usr/bin/env python3
import json, sys
# salt={salt}
if "--version" in sys.argv:
    sys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")
    raise SystemExit(0)
def arg(flag, default=0):
    return int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
if "--verbose" in sys.argv:
    raise AssertionError("--verbose ARM repack must not run on x86_64")
print(json.dumps([{{"n_prompt": arg("-p"), "n_gen": arg("-n"), "n_depth": 0, "n_gpu_layers": arg("-ngl"), "avg_ts": 90.0, "build_commit": "{sha}"}}]))
"""
                else:
                    code = f"""#!/usr/bin/env python3
import sys
# salt={salt}
if "--version" in sys.argv:
    sys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")
    raise SystemExit(0)
prompt = sys.argv[sys.argv.index("-p") + 1]
sys.stdout.write(prompt + " 42 [end of text]\\n")
sys.stderr.write("common_perf_print: eval time = 100.0 ms / 1 tokens (10.0 tokens per second)\\n")
sys.stderr.write("common_perf_print: total time = 120.0 ms / 1 tokens\\n")
"""
                exe = dirpath / name
                exe.write_text(code, encoding="utf-8")
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

            shas = {"upstream_stock": "a" * 40, "prior_release": "b" * 40, "candidate": "c" * 40}
            gpu_dirs, cpu_dirs, cli_dirs = [], [], []
            for arm in prod.ARMS:
                gd, cd, xd = root / "g" / arm, root / "c" / arm, root / "x" / arm
                make_shim(gd, "llama-bench", shas[arm], f"g-{arm}", "bench")
                make_shim(cd, "llama-bench", shas[arm], f"c-{arm}", "bench")
                make_shim(xd, "llama-completion", shas[arm], f"x-{arm}", "cli")
                gpu_dirs.append(gd)
                cpu_dirs.append(cd)
                cli_dirs.append(xd)

            out_json = root / "out" / "suite.json"
            raw_dir = root / "raw"
            argv = [
                "--model-q4", str(q4), "--model-q2", str(q2),
                *[x for d in gpu_dirs for x in ("--bench-bin-dir", str(d))],
                *[x for d in cpu_dirs for x in ("--cpu-bench-bin-dir", str(d))],
                *[x for d in cli_dirs for x in ("--cli-bin-dir", str(d))],
                "--upstream-sha", shas["upstream_stock"],
                "--prior-sha", shas["prior_release"],
                "--candidate-sha", shas["candidate"],
                "--platform", "turing_rtx2060_maxq", "--gpu-backend", "CUDA",
                "--smoke",
                "--out", str(out_json), "--raw-dir", str(raw_dir),
            ]
            with mock.patch.object(prod.platform, "machine", return_value="x86_64"), \
                    mock.patch.object(prod, "external_load_clean", return_value=True), \
                    mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE):
                rc = prod.main(argv)
            self.assertEqual(rc, 0)
            report = json.loads(out_json.with_suffix(".report.json").read_text(encoding="utf-8"))
            self.assertNotIn("UNEXERCISED_CLAIMED_CHANGE", report["codes"])
            suite = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(suite["claimed_changes"], [{"id": "release-task-arena", "required_tags": ["task_arena"]}])
            by_id = {cell["cell_id"]: cell for cell in suite["cells"]}
            self.assertIn("cuda", by_id["turing_rtx2060_maxq_cuda_q4km_tg64"]["exercised_tags"])
            self.assertEqual(by_id["turing_rtx2060_maxq_cuda_q4km_tg64"]["backend"], "CUDA")
            cpu_tags = by_id["turing_rtx2060_maxq_cpu_q2k_tg64"]["exercised_tags"]
            self.assertIn("cpu_x86", cpu_tags)
            self.assertNotIn("cpu_arm", cpu_tags)
            self.assertNotIn("q2_k_arm_repack", cpu_tags)
            task_tags = by_id["turing_rtx2060_maxq_cpu_task_arena"]["exercised_tags"]
            self.assertIn("cpu_x86", task_tags)
            self.assertNotIn("cpu_arm", task_tags)
            for roof in by_id["turing_rtx2060_maxq_cuda_q4km_tg64"]["roofline"].values():
                self.assertEqual(roof["pin_peak_gbs"], 264.0)
                self.assertEqual(roof["stream_copy_roof_gbs"], 205.0)

    def test_binary_bundle_sha256_covers_parent_lib_and_ggml_subdir(self):
        self.assertIn("mtmd*.dll", prod.SHARED_LIB_PATTERNS)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            lib_dir = root / "lib"
            ggml_dir = lib_dir / "ggml"
            ggml_dir.mkdir(parents=True)
            bin_dir.mkdir()
            exe = bin_dir / "llama-bench"
            sha = "d" * 40
            exe.write_text(
                f'#!/usr/bin/env python3\nimport sys\nsys.stderr.write("version: 1.0 (build 1, commit {sha})\\n")\n',
                encoding="utf-8",
            )
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
            lib_ggml = lib_dir / "libggml.so.1"
            lib_vk = ggml_dir / "libggml-vulkan.so"
            lib_ggml.write_bytes(b"ggml-v1")
            lib_vk.write_bytes(b"vk-v1")
            h1 = prod.binary_bundle_sha256(exe)
            meta1 = prod.verify_binary_commit(exe, sha, root)
            self.assertEqual(meta1["binary_sha256"], h1)
            self.assertEqual(meta1["shared_libs_count"], "2")
            self.assertNotEqual(h1, meta1["executable_sha256"])

            lib_ggml.write_bytes(b"ggml-v2")
            h2 = prod.binary_bundle_sha256(exe)
            self.assertNotEqual(h1, h2)

            lib_vk.write_bytes(b"vk-v2")
            h3 = prod.binary_bundle_sha256(exe)
            self.assertNotEqual(h2, h3)

            orig_cwd = os.getcwd()
            try:
                os.chdir(bin_dir)
                h_rel = prod.binary_bundle_sha256(Path("llama-bench"))
                self.assertEqual(h_rel, h3)
            finally:
                os.chdir(orig_cwd)

            non_bin_dir = root / "arm0"
            non_bin_dir.mkdir()
            isolated_exe = non_bin_dir / "llama-bench"
            isolated_exe.write_text(exe.read_text(encoding="utf-8"), encoding="utf-8")
            isolated_exe.chmod(isolated_exe.stat().st_mode | stat.S_IXUSR)
            iso_meta = prod.verify_binary_commit(isolated_exe, sha, root)
            self.assertEqual(iso_meta["shared_libs_count"], "0")
            self.assertEqual(prod.binary_bundle_sha256(isolated_exe), prod.sha256_file(isolated_exe))

    def test_run_task_cell_propagates_gpu_backend_when_ngl_positive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bins = {}
            for arm in prod.ARMS:
                d = root / arm
                d.mkdir()
                exe = d / "llama-completion"
                exe.write_text(
                    "#!/usr/bin/env python3\n"
                    "import sys\n"
                    "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
                    "sys.stdout.write(prompt + ' 42 [end of text]\\n')\n"
                    "sys.stderr.write('common_perf_print: eval time = 100.0 ms / 1 tokens (10.0 tokens per second)\\n')\n"
                    "sys.stderr.write('common_perf_print: total time = 120.0 ms / 1 tokens\\n')\n",
                    encoding="utf-8",
                )
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
                bins[arm] = d
            with mock.patch.object(prod, "external_load_clean", return_value=True), \
                    mock.patch.object(prod, "sample_host_state", return_value=_CLEAN_HOST_STATE):
                cell = prod.run_task_cell(
                    model=root / "q4.gguf", bins=bins, cwd=root, ngl=99,
                    tasks=[("Q: Compute 17 + 25. Give only the integer.\nA:", "42")],
                    platform_name="rdna2_vangogh", gpu_backend="Vulkan",
                )
            self.assertEqual(cell["backend"], "Vulkan")
            self.assertEqual(cell["cell_id"], "rdna2_vangogh_vulkan_task_arena")
            self.assertIn("vulkan", cell["exercised_tags"])
            self.assertNotIn("metal", cell["exercised_tags"])

    def test_main_validates_roofline_and_gpu_backend_before_running(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q4 = root / "q4.gguf"
            q2 = root / "q2.gguf"
            q4.write_bytes(b"x")
            q2.write_bytes(b"x")
            base_argv = [
                "--model-q4", str(q4), "--model-q2", str(q2),
                "--bench-bin-dir", str(root), "--bench-bin-dir", str(root), "--bench-bin-dir", str(root),
                "--cpu-bench-bin-dir", str(root), "--cpu-bench-bin-dir", str(root), "--cpu-bench-bin-dir", str(root),
                "--cli-bin-dir", str(root), "--cli-bin-dir", str(root), "--cli-bin-dir", str(root),
                "--upstream-sha", "a" * 40, "--prior-sha", "b" * 40, "--candidate-sha", "c" * 40,
                "--out", str(root / "suite.json"), "--raw-dir", str(root / "raw"),
            ]
            with self.assertRaisesRegex(ValueError, "pin-peak-gbs"):
                prod.main([*base_argv, "--pin-peak-gbs", "0"])
            with self.assertRaisesRegex(ValueError, "pin-peak-gbs"):
                prod.main([*base_argv, "--pin-peak-gbs", "nan"])
            with self.assertRaisesRegex(ValueError, "pin-peak-gbs"):
                prod.main([*base_argv, "--pin-peak-gbs", "inf"])
            with self.assertRaisesRegex(ValueError, "stream-roof-gbs"):
                prod.main([*base_argv, "--stream-roof-gbs", "nan"])
            with self.assertRaisesRegex(ValueError, "stream-roof-gbs"):
                prod.main([*base_argv, "--stream-roof-gbs", "999"])
            with self.assertRaisesRegex(ValueError, "gpu-backend"):
                prod.main([*base_argv, "--gpu-backend", "   "])

    def test_sampler_starts_after_popen_registers_child_pid(self):
        seen_excludes: list[set[int]] = []
        popen_started = threading.Event()
        real_popen = prod.subprocess.Popen

        def slow_popen(*args, **kwargs):
            time.sleep(0.08)
            proc = real_popen(*args, **kwargs)
            popen_started.set()
            return proc

        def fake_check(*, exclude_pids=None):
            if seen_excludes:
                self.assertTrue(popen_started.is_set(), "sampler ran before Popen registered child PID")
            seen_excludes.append(set(exclude_pids or ()))
            return True, dict(_CLEAN_HOST_STATE)

        with mock.patch.object(prod.subprocess, "Popen", side_effect=slow_popen), \
                mock.patch.object(prod, "_external_load_ok_with_samples", side_effect=fake_check):
            out, _err, _wall, clean, samples = prod._run_proc_with_mid_sampling(
                [sys.executable, "-c", "import time; time.sleep(0.06); print('ok')"],
                Path("."), timeout_s=10, sample_interval_s=0.01,
            )
        self.assertTrue(clean)
        self.assertEqual(out.strip(), "ok")
        self.assertTrue(any(s["phase"] == "mid" for s in samples))
        self.assertGreaterEqual(len(seen_excludes), 3)
        for ex in seen_excludes[1:-1]:
            self.assertIn(os.getpid(), ex)
            self.assertGreaterEqual(len(ex), 2)


if __name__ == "__main__":
    unittest.main()
