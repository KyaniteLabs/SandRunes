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
            claimed_changes=[{"id": "rescue", "required_tags": ["cpu_arm"]}],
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


if __name__ == "__main__":
    unittest.main()
