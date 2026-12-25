#!/usr/bin/env python3
"""Unit and integration tests for tools/sandrune/offline_exec.py and live TP-06 probe."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from tools.sandrune import hk_coopmat_readiness
from tools.sandrune import offline_exec
from tools.sandrune import rotation_quant


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_exec_script(path: Path, body: str) -> str:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IRUSR)
    return str(path)


def _write_json(path: Path, obj: object) -> str:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return str(path)


def _run_cli(argv: list[str]) -> tuple[int, dict[str, object] | None, str]:
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        rc = offline_exec.main(argv)
    out = buf_out.getvalue().strip()
    parsed = json.loads(out) if out.startswith("{") else None
    return rc, parsed, buf_err.getvalue()


class TestOfflineExecValidation(unittest.TestCase):
    def test_reject_shell_metachars_and_control_chars(self) -> None:
        for bad in (
            "/tmp/a;rm",
            "/tmp/a|b",
            "/tmp/a&b",
            "/tmp/$(id)",
            "/tmp/`id`",
            "/tmp/a\nb",
            "/tmp/a\x00b",
            "/tmp/a>out",
        ):
            with self.assertRaises(ValueError):
                offline_exec.validate_safe_arg(bad, "arg")

    def test_reject_path_traversal_and_leading_dash(self) -> None:
        with self.assertRaises(ValueError):
            offline_exec.validate_safe_path("/tmp/a/../b", "p")
        with self.assertRaises(ValueError):
            offline_exec.validate_safe_path("-rf", "p")

    def test_cli_rejects_bad_arg_with_exit_2(self) -> None:
        rc, _, err = _run_cli([
            "qt03-awq-fwht",
            "--input-gguf", "/tmp/in;id.gguf",
            "--output-gguf", "/tmp/out.gguf",
            "--dry-run",
            "--json",
        ])
        self.assertEqual(rc, 2)
        self.assertIn("ERROR:", err)

    def test_output_missing_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            noop = _write_exec_script(root / "noop.py", "import sys\nsys.exit(0)\n")
            step = offline_exec.execute_step(
                "noop",
                [noop],
                execute=True,
                expected_outputs=(str(root / "never_created.gguf"),),
            )
            self.assertFalse(step["ok"])
            self.assertEqual(step["status"], "OUTPUT_MISSING")
            self.assertEqual(step["artifacts"], [])


class TestAllEightSubcommands(unittest.TestCase):
    def test_qt03_awq_fwht_dry_run_execute_and_kld_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            in_gguf = root / "in.gguf"
            in_gguf.write_bytes(b"base-weights")
            out_gguf = root / "out.gguf"
            imatrix = root / "imatrix.dat"
            imatrix.write_bytes(b"salience")
            weights, acts = rotation_quant.make_demo_fixture(out_features=4, in_features=64, n_samples=8)
            fixture_json = _write_json(root / "fixture.json", {"weights": weights, "activations": acts, "bits": 4, "group_size": 32})
            receipt_file = root / "receipt.json"

            payload = b"quantized-awq-fwht"
            fake_q = _write_exec_script(
                root / "fake_quantize.py",
                (
                    "import pathlib, sys\n"
                    "args = sys.argv[1:]\n"
                    "assert '--hadamard' in args\n"
                    "assert '--hadamard-block-size' in args\n"
                    "assert '--hadamard-seed' in args\n"
                    "assert '--imatrix' in args\n"
                    "out_path = pathlib.Path(args[-2])\n"
                    f"out_path.write_bytes({payload!r})\n"
                ),
            )

            # Dry run
            rc, rec, err = _run_cli([
                "qt03-awq-fwht",
                "--input-gguf", str(in_gguf),
                "--output-gguf", str(out_gguf),
                "--imatrix", str(imatrix),
                "--hadamard-block-size", "64",
                "--hadamard-seed", "7",
                "--quantize-bin", fake_q,
                "--eval-fixture-json", fixture_json,
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["schema"], offline_exec.SCHEMA)
            self.assertEqual(rec["verdict"], "DRY_RUN")
            self.assertFalse(rec["shell"])
            self.assertFalse(out_gguf.exists())

            # Execute PASS
            rc, rec, err = _run_cli([
                "qt03-awq-fwht",
                "--input-gguf", str(in_gguf),
                "--output-gguf", str(out_gguf),
                "--imatrix", str(imatrix),
                "--hadamard-block-size", "64",
                "--hadamard-seed", "7",
                "--quantize-bin", fake_q,
                "--eval-fixture-json", fixture_json,
                "--kld-measured", "0.02",
                "--kld-max", "0.05",
                "--receipt-out", str(receipt_file),
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["verdict"], "PASS")
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(payload))
            self.assertTrue(receipt_file.is_file())
            self.assertEqual(json.loads(receipt_file.read_text())["verdict"], "PASS")

            # Execute FAIL KLD
            rc, rec, _ = _run_cli([
                "qt03-awq-fwht",
                "--input-gguf", str(in_gguf),
                "--output-gguf", str(out_gguf),
                "--imatrix", str(imatrix),
                "--hadamard-seed", "7",
                "--quantize-bin", fake_q,
                "--kld-measured", "0.12",
                "--kld-max", "0.05",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertFalse(rec["ok"])
            self.assertEqual(rec["verdict"], "FAIL_KLD_EXCEEDED")

            # Execute TOOL_ABSENT
            rc, rec, _ = _run_cli([
                "qt03-awq-fwht",
                "--input-gguf", str(in_gguf),
                "--output-gguf", str(out_gguf),
                "--quantize-bin", str(root / "missing-quantize"),
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "TOOL_ABSENT")

    def test_qt10_prune_dry_run_execute_and_kld_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            plan_in = _write_json(
                root / "prune_in.json",
                {
                    "layer_importances": [1.0, 1.0, 0.2, 0.1, 0.8, 1.0, 1.0, 1.0],
                    "target_keep_ratio": 0.75,
                    "protect_first": 2,
                    "protect_last": 2,
                    "kld_measured": 0.02,
                    "kld_max": 0.05,
                },
            )
            base_gguf = root / "base.gguf"
            base_gguf.write_bytes(b"base")
            out_gguf = root / "pruned.gguf"
            out_bytes = b"pruned-gguf-bytes"
            fake_exec = _write_exec_script(
                root / "fake_prune.py",
                (
                    "import json, pathlib, sys\n"
                    "args = sys.argv[1:]\n"
                    "plan = json.loads(pathlib.Path(args[args.index('--plan') + 1]).read_text())\n"
                    "out = pathlib.Path(args[args.index('--out') + 1])\n"
                    "assert 'kept_layers' in plan\n"
                    f"out.write_bytes({out_bytes!r})\n"
                ),
            )

            rc, rec, err = _run_cli([
                "qt10-prune",
                "--plan-input", plan_in,
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--executor-bin", fake_exec,
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")

            rc, rec, err = _run_cli([
                "qt10-prune",
                "--plan-input", plan_in,
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--executor-bin", fake_exec,
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(out_bytes))
            self.assertEqual(len(rec["artifacts"]), 2)

            bad_plan = _write_json(
                root / "prune_bad.json",
                {
                    "layer_importances": [1.0, 1.0, 0.2, 0.1, 0.8, 1.0, 1.0, 1.0],
                    "target_keep_ratio": 0.75,
                    "protect_first": 2,
                    "protect_last": 2,
                    "kld_measured": 0.20,
                    "kld_max": 0.05,
                },
            )
            rc, rec, _ = _run_cli([
                "qt10-prune",
                "--plan-input", bad_plan,
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--executor-bin", fake_exec,
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "FAIL_KLD_EXCEEDED")

    def test_qt11_distill_dry_run_execute_and_vram_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out_dir = root / "distill_out"
            out_dir.mkdir()
            artifact = out_dir / "student.gguf"
            art_bytes = b"distilled-student"
            fake_train = _write_exec_script(
                root / "fake_train.py",
                (
                    "import pathlib, sys\n"
                    "args = sys.argv[1:]\n"
                    "out = pathlib.Path(args[args.index('--out') + 1])\n"
                    f"out.write_bytes({art_bytes!r})\n"
                ),
            )

            rc, rec, err = _run_cli([
                "qt11-distill",
                "--family", "logit_kd",
                "--teacher-id", "teacher-7b",
                "--student-id", "student-1b",
                "--teacher-params-b", "7.0",
                "--student-params-b", "1.0",
                "--vram-gib", "24.0",
                "--output-dir", str(out_dir),
                "--trainer-bin", fake_train,
                "--artifact-path", str(artifact),
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")

            rc, rec, err = _run_cli([
                "qt11-distill",
                "--family", "logit_kd",
                "--teacher-id", "teacher-7b",
                "--student-id", "student-1b",
                "--teacher-params-b", "7.0",
                "--student-params-b", "1.0",
                "--vram-gib", "24.0",
                "--output-dir", str(out_dir),
                "--trainer-bin", fake_train,
                "--artifact-path", str(artifact),
                "--kld-measured", "0.05",
                "--kld-max", "0.15",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(art_bytes))

            # Infeasible VRAM fails closed
            rc, rec, _ = _run_cli([
                "qt11-distill",
                "--family", "logit_kd",
                "--teacher-id", "huge-70b",
                "--student-id", "big-32b",
                "--teacher-params-b", "70.0",
                "--student-params-b", "32.0",
                "--vram-gib", "1.0",
                "--output-dir", str(out_dir),
                "--trainer-bin", fake_train,
                "--artifact-path", str(artifact),
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "INFEASIBLE_TRAINING_VRAM")

    def test_qt12_qat_dry_run_execute_and_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            base_gguf = root / "base.gguf"
            base_gguf.write_bytes(b"base")
            out_gguf = root / "qat_q1_0.gguf"
            out_bytes = b"qat-q1-0-bytes"
            fake_q = _write_exec_script(
                root / "fake_q.py",
                (
                    "import pathlib, sys\n"
                    "args = sys.argv[1:]\n"
                    "out = pathlib.Path(args[-2])\n"
                    f"out.write_bytes({out_bytes!r})\n"
                ),
            )

            rc, rec, err = _run_cli([
                "qt12-qat",
                "--format", "q1_0",
                "--model-params-b", "1.5",
                "--vram-gib", "32.0",
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--quantize-bin", fake_q,
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")

            rc, rec, err = _run_cli([
                "qt12-qat",
                "--format", "q1_0",
                "--model-params-b", "1.5",
                "--vram-gib", "32.0",
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--quantize-bin", fake_q,
                "--ptq-kld", "0.10",
                "--qat-kld", "0.04",
                "--ptq-ppl-delta-pct", "7.0",
                "--qat-ppl-delta-pct", "2.5",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(out_bytes))

            # Fails closed when QAT does not beat PTQ
            rc, rec, _ = _run_cli([
                "qt12-qat",
                "--format", "q1_0",
                "--model-params-b", "1.5",
                "--vram-gib", "32.0",
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--quantize-bin", fake_q,
                "--ptq-kld", "0.05",
                "--qat-kld", "0.08",
                "--ptq-ppl-delta-pct", "3.0",
                "--qat-ppl-delta-pct", "4.0",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "FAIL_NO_IMPROVEMENT")

            # Fails closed on infeasible VRAM
            rc, rec, _ = _run_cli([
                "qt12-qat",
                "--format", "q1_0",
                "--model-params-b", "70.0",
                "--vram-gib", "4.0",
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--quantize-bin", fake_q,
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "INFEASIBLE_QAT_VRAM")

    def test_mo02_moe_prune_dry_run_execute_and_kld_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            trace_path = _write_json(
                root / "trace.json",
                {
                    "layers": [
                        {
                            "layer": 0,
                            "n_experts": 4,
                            "top_k": 2,
                            "expert_hits": {"0": 100, "1": 90, "2": 5, "3": 2},
                            "expert_sigs": {
                                "0": [1.0, 0.0],
                                "1": [0.0, 1.0],
                                "2": [0.99, 0.01],
                                "3": [-1.0, 0.0],
                            },
                            "expert_bytes": 1000,
                            "shared_bytes": 200,
                        }
                    ]
                },
            )
            base_gguf = root / "moe_base.gguf"
            base_gguf.write_bytes(b"moe-base")
            out_gguf = root / "moe_pruned.gguf"
            out_bytes = b"moe-pruned-bytes"
            fake_exec = _write_exec_script(
                root / "fake_moe_prune.py",
                (
                    "import pathlib, sys\n"
                    "args = sys.argv[1:]\n"
                    "out = pathlib.Path(args[args.index('--out') + 1])\n"
                    f"out.write_bytes({out_bytes!r})\n"
                ),
            )

            rc, rec, err = _run_cli([
                "mo02-moe-prune",
                "--trace", trace_path,
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--executor-bin", fake_exec,
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")

            rc, rec, err = _run_cli([
                "mo02-moe-prune",
                "--trace", trace_path,
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--executor-bin", fake_exec,
                "--kld-measured", "0.01",
                "--kld-max", "0.05",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(out_bytes))

            rc, rec, _ = _run_cli([
                "mo02-moe-prune",
                "--trace", trace_path,
                "--base-gguf", str(base_gguf),
                "--out-gguf", str(out_gguf),
                "--executor-bin", fake_exec,
                "--require-kld",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "HOLD_UNVERIFIED")

    def test_sp13_drafter_train_chain_and_stop_on_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out_dir = root / "drafter_out"
            out_dir.mkdir()
            export_file = out_dir / "drafter.gguf"
            log_file = root / "chain.log"
            export_bytes = b"drafter-gguf-export"

            harvest = _write_exec_script(
                root / "harvest.py",
                f"import pathlib\nwith open({str(log_file)!r}, 'a') as f: f.write('harvest\\n')\n",
            )
            train_ok = _write_exec_script(
                root / "train_ok.py",
                f"import pathlib\nwith open({str(log_file)!r}, 'a') as f: f.write('train\\n')\n",
            )
            train_fail = _write_exec_script(
                root / "train_fail.py",
                f"import sys\nwith open({str(log_file)!r}, 'a') as f: f.write('train_fail\\n')\nsys.exit(3)\n",
            )
            export_ok = _write_exec_script(
                root / "export.py",
                (
                    "import pathlib, sys\n"
                    f"with open({str(log_file)!r}, 'a') as f: f.write('export\\n')\n"
                    "args = sys.argv[1:]\n"
                    "out = pathlib.Path(args[args.index('--outfile') + 1])\n"
                    f"out.write_bytes({export_bytes!r})\n"
                ),
            )

            common = [
                "sp13-drafter-train",
                "--target-model", str(root / "target.gguf"),
                "--drafter-family", "draft-eagle3",
                "--dataset-path", str(root / "data.jsonl"),
                "--out-dir", str(out_dir),
                "--hidden-size", "1024",
                "--vocab-size", "32000",
                "--harvest-bin", harvest,
                "--export-bin", export_ok,
                "--artifact-path", str(export_file),
            ]

            rc, rec, err = _run_cli([*common, "--train-bin", train_ok, "--dry-run", "--json"])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")
            self.assertEqual(len(rec["steps"]), 3)
            self.assertFalse(log_file.exists())

            rc, rec, err = _run_cli([*common, "--train-bin", train_ok, "--execute", "--json"])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(log_file.read_text().splitlines(), ["harvest", "train", "export"])
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(export_bytes))

            log_file.unlink()
            rc, rec, _ = _run_cli([*common, "--train-bin", train_fail, "--execute", "--json"])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertFalse(rec["ok"])
            self.assertEqual(log_file.read_text().splitlines(), ["harvest", "train_fail"])
            self.assertEqual(len(rec["steps"]), 2)

    def test_kv14_lowrank_merge_real_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            lr_in = _write_json(
                root / "lowrank_in.json",
                {
                    "n_layers": 8,
                    "n_kv_heads": 4,
                    "head_dim": 64,
                    "seq_len": 4096,
                    "rank_k": 16,
                    "rank_v": 16,
                    "dtype_bytes": 2,
                },
            )
            lr_out = root / "lowrank_out.json"

            rc, rec, err = _run_cli([
                "kv14-lowrank-merge",
                "--mode", "lowrank",
                "--input", lr_in,
                "--out-json", str(lr_out),
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")

            rc, rec, err = _run_cli([
                "kv14-lowrank-merge",
                "--mode", "lowrank",
                "--input", lr_in,
                "--out-json", str(lr_out),
                "--kld-measured", "0.01",
                "--niah-measured", "0.99",
                "--require-quality",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["verdict"], "PASS")
            self.assertTrue(lr_out.is_file())
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(lr_out.read_bytes()))

            # Quality gate fail
            rc, rec, _ = _run_cli([
                "kv14-lowrank-merge",
                "--mode", "lowrank",
                "--input", lr_in,
                "--out-json", str(lr_out),
                "--kld-measured", "0.25",
                "--kld-max", "0.05",
                "--niah-measured", "0.99",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertEqual(rec["verdict"], "FAIL_QUALITY_GATE")

            # Merge mode
            mg_in = _write_json(
                root / "merge_in.json",
                {
                    "keys": [[1.0, 0.0], [0.99, 0.01], [0.98, 0.02], [0.0, 1.0], [0.01, 0.99]],
                    "values": [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]],
                    "scores": [1.0, 0.2, 0.2, 0.2, 1.0],
                    "n_sink": 1,
                    "n_recent": 1,
                    "target_tokens": 4,
                },
            )
            mg_out = root / "merge_out.json"
            rc, rec, err = _run_cli([
                "kv14-lowrank-merge",
                "--mode", "merge",
                "--input", mg_in,
                "--out-json", str(mg_out),
                "--kld-measured", "0.01",
                "--niah-measured", "0.98",
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["artifacts"][0]["sha256"], _sha256_bytes(mg_out.read_bytes()))

    def test_tp06_hk_cts_absent_and_live_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            prefix = root / "mesa-hk"
            icd_dir = prefix / "share/vulkan/icd.d"
            lib_dir = prefix / "lib"
            icd_dir.mkdir(parents=True)
            lib_dir.mkdir(parents=True)
            lib_path = lib_dir / "libvulkan_asahi.so"
            lib_path.write_bytes(b"fake-icd-lib")
            icd_manifest = icd_dir / "asahi_icd.aarch64.json"
            _write_json(
                icd_manifest,
                {
                    "file_format_version": "1.0.0",
                    "ICD": {
                        "library_path": str(lib_path),
                        "api_version": "1.4.0",
                    },
                },
            )

            # Live ICD check passes
            icd_res = hk_coopmat_readiness.check_live_icd(
                vk_driver_files=str(icd_manifest),
                prefix_path=str(prefix),
            )
            self.assertTrue(icd_res["ok"])
            self.assertEqual(icd_res["verdict"], "PASS")
            self.assertTrue(icd_res["library_exists"])

            # Direct CLI --check-icd works
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = hk_coopmat_readiness.main([
                    "--check-icd",
                    "--vk-driver-files", str(icd_manifest),
                    "--prefix", str(prefix),
                    "--json",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "PASS")

            # Missing deqp-vk fails closed honestly with CTS_RUNNER_ABSENT
            rc, rec, _ = _run_cli([
                "tp06-hk-cts",
                "--deqp-bin", str(root / "no-deqp-vk"),
                "--vk-driver-files", str(icd_manifest),
                "--prefix", str(prefix),
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertFalse(rec["ok"])
            self.assertEqual(rec["verdict"], "CTS_RUNNER_ABSENT")

            # Dry run always exits 0
            rc, rec, err = _run_cli([
                "tp06-hk-cts",
                "--deqp-bin", str(root / "no-deqp-vk"),
                "--vk-driver-files", str(icd_manifest),
                "--prefix", str(prefix),
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertEqual(rec["verdict"], "DRY_RUN")

            # Missing VK_DRIVER_FILES fails closed with ICD_NOT_CONFIGURED
            old_vk = os.environ.pop("VK_DRIVER_FILES", None)
            try:
                fake_deqp_ok = _write_exec_script(
                    root / "deqp_ok.py",
                    "print('Passed: 12/12 (100.0%)')\nprint('Failed: 0/12 (0.0%)')\n",
                )
                rc, rec, _ = _run_cli([
                    "tp06-hk-cts",
                    "--deqp-bin", fake_deqp_ok,
                    "--execute", "--json",
                ])
                self.assertEqual(rc, 1)
                assert rec is not None
                self.assertEqual(rec["verdict"], "ICD_NOT_CONFIGURED")
            finally:
                if old_vk is not None:
                    os.environ["VK_DRIVER_FILES"] = old_vk

            # Live passing mock deqp-vk
            rc, rec, err = _run_cli([
                "tp06-hk-cts",
                "--deqp-bin", fake_deqp_ok,
                "--vk-driver-files", str(icd_manifest),
                "--prefix", str(prefix),
                "--execute", "--json",
            ])
            self.assertEqual(rc, 0, err)
            assert rec is not None
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["verdict"], "PASS")
            self.assertIsNotNone(rec["steps"][0]["stdout_sha256"])

            # Live failing mock deqp-vk
            fake_deqp_fail = _write_exec_script(
                root / "deqp_fail.py",
                "import sys\nprint('Passed: 10/12')\nprint('Failed: 2/12')\nsys.exit(1)\n",
            )
            rc, rec, _ = _run_cli([
                "tp06-hk-cts",
                "--deqp-bin", fake_deqp_fail,
                "--vk-driver-files", str(icd_manifest),
                "--prefix", str(prefix),
                "--execute", "--json",
            ])
            self.assertEqual(rc, 1)
            assert rec is not None
            self.assertFalse(rec["ok"])
            self.assertEqual(rec["verdict"], "HOLD_CTS_FAILURE")


if __name__ == "__main__":
    sys.exit(unittest.main())
