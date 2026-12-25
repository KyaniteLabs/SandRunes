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


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _script(path: Path, body: str) -> str:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IRUSR)
    return str(path)


def _wjson(path: Path, obj: object) -> str:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return str(path)


def _cli(argv: list[str]) -> tuple[int, dict[str, object] | None, str]:
    bo, be = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(bo), contextlib.redirect_stderr(be):
        rc = offline_exec.main(argv)
    out = bo.getvalue().strip()
    return rc, (json.loads(out) if out.startswith("{") else None), be.getvalue()


class TestOfflineExecValidation(unittest.TestCase):
    def test_reject_bad_args_and_output_missing(self) -> None:
        for bad in ("/tmp/a;rm", "/tmp/a|b", "/tmp/a&b", "/tmp/$(id)", "/tmp/`id`", "/tmp/a\nb", "/tmp/a\x00b", "/tmp/a>out"):
            with self.assertRaises(ValueError):
                offline_exec.validate_safe_arg(bad, "arg")
        for bad in ("/tmp/a/../b", "-rf"):
            with self.assertRaises(ValueError):
                offline_exec.validate_safe_path(bad, "p")
        rc, _, err = _cli(["qt03-awq-fwht", "--input-gguf", "/tmp/in;id.gguf", "--output-gguf", "/tmp/out.gguf", "--dry-run", "--json"])
        self.assertTrue(rc == 2 and "ERROR:" in err)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            noop = _script(root / "noop.py", "import sys\nsys.exit(0)\n")
            step = offline_exec.execute_step("noop", [noop], execute=True, expected_outputs=(str(root / "missing.gguf"),))
            self.assertEqual((step["ok"], step["status"], step["artifacts"]), (False, "OUTPUT_MISSING", []))


class TestAllEightSubcommands(unittest.TestCase):
    def test_qt03_awq_fwht(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            in_g, out_g, imat, rec_f = root / "in.gguf", root / "out.gguf", root / "imatrix.dat", root / "receipt.json"
            in_g.write_bytes(b"base-weights")
            imat.write_bytes(b"salience")
            w, a = rotation_quant.make_demo_fixture(out_features=4, in_features=64, n_samples=8)
            fix = _wjson(root / "fixture.json", {"weights": w, "activations": a, "bits": 4, "group_size": 32})
            payload = b"quantized-awq-fwht"
            fq = _script(root / "fq.py", f"import pathlib,sys\nargs=sys.argv[1:]\nfor k in ('--hadamard','--hadamard-block-size','--hadamard-seed','--imatrix'): assert k in args\npathlib.Path(args[-2]).write_bytes({payload!r})\n")
            base = ["qt03-awq-fwht", "--input-gguf", str(in_g), "--output-gguf", str(out_g), "--imatrix", str(imat), "--hadamard-block-size", "64", "--hadamard-seed", "7", "--quantize-bin", fq, "--eval-fixture-json", fix]
            rc, r, err = _cli([*base, "--dry-run", "--json"])
            self.assertTrue(rc == 0 and r["schema"] == offline_exec.SCHEMA and r["verdict"] == "DRY_RUN" and not r["shell"] and not out_g.exists(), err)
            rc, r, err = _cli([*base, "--kld-measured", "0.02", "--kld-max", "0.05", "--receipt-out", str(rec_f), "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["verdict"] == "PASS" and r["artifacts"][0]["sha256"] == _sha256(payload), err)
            self.assertEqual(json.loads(rec_f.read_text())["verdict"], "PASS")
            rc, r, _ = _cli(["qt03-awq-fwht", "--input-gguf", str(in_g), "--output-gguf", str(out_g), "--imatrix", str(imat), "--hadamard-seed", "7", "--quantize-bin", fq, "--kld-measured", "0.12", "--kld-max", "0.05", "--execute", "--json"])
            self.assertEqual((rc, r["ok"], r["verdict"]), (1, False, "FAIL_KLD_EXCEEDED"))
            rc, r, _ = _cli(["qt03-awq-fwht", "--input-gguf", str(in_g), "--output-gguf", str(out_g), "--quantize-bin", str(root / "missing-quantize"), "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "TOOL_ABSENT"))

    def test_qt10_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            base_d = {"layer_importances": [1.0, 1.0, 0.2, 0.1, 0.8, 1.0, 1.0, 1.0], "target_keep_ratio": 0.75, "protect_first": 2, "protect_last": 2, "kld_max": 0.05}
            pin, pbad = _wjson(root / "pin.json", {**base_d, "kld_measured": 0.02}), _wjson(root / "pbad.json", {**base_d, "kld_measured": 0.20})
            base_g, out_g, out_b = root / "base.gguf", root / "pruned.gguf", b"pruned-gguf-bytes"
            base_g.write_bytes(b"base")
            fx = _script(root / "fp.py", f"import json,pathlib,sys\nargs=sys.argv[1:]\nassert 'kept_layers' in json.loads(pathlib.Path(args[args.index('--plan')+1]).read_text())\npathlib.Path(args[args.index('--out')+1]).write_bytes({out_b!r})\n")
            rc, r, err = _cli(["qt10-prune", "--plan-input", pin, "--base-gguf", str(base_g), "--out-gguf", str(out_g), "--executor-bin", fx, "--dry-run", "--json"])
            self.assertEqual((rc, r["verdict"]), (0, "DRY_RUN"), err)
            rc, r, err = _cli(["qt10-prune", "--plan-input", pin, "--base-gguf", str(base_g), "--out-gguf", str(out_g), "--executor-bin", fx, "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["artifacts"][0]["sha256"] == _sha256(out_b) and len(r["artifacts"]) == 2, err)
            rc, r, _ = _cli(["qt10-prune", "--plan-input", pbad, "--base-gguf", str(base_g), "--out-gguf", str(out_g), "--executor-bin", fx, "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "FAIL_KLD_EXCEEDED"))

    def test_qt11_distill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out_dir = root / "distill_out"
            out_dir.mkdir()
            art, art_b = out_dir / "student.gguf", b"distilled-student"
            ft = _script(root / "ft.py", f"import pathlib,sys\nargs=sys.argv[1:]\npathlib.Path(args[args.index('--out')+1]).write_bytes({art_b!r})\n")
            common = ["qt11-distill", "--family", "logit_kd", "--output-dir", str(out_dir), "--trainer-bin", ft, "--artifact-path", str(art)]
            ok_args = [*common, "--teacher-id", "t7b", "--student-id", "s1b", "--teacher-params-b", "7.0", "--student-params-b", "1.0", "--vram-gib", "24.0"]
            rc, r, err = _cli([*ok_args, "--dry-run", "--json"])
            self.assertEqual((rc, r["verdict"]), (0, "DRY_RUN"), err)
            rc, r, err = _cli([*ok_args, "--kld-measured", "0.05", "--kld-max", "0.15", "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["artifacts"][0]["sha256"] == _sha256(art_b), err)
            rc, r, _ = _cli([*common, "--teacher-id", "h70b", "--student-id", "b32b", "--teacher-params-b", "70.0", "--student-params-b", "32.0", "--vram-gib", "1.0", "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "INFEASIBLE_TRAINING_VRAM"))

    def test_qt12_qat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            base_g, out_g, out_b = root / "base.gguf", root / "qat_q1_0.gguf", b"qat-q1-0-bytes"
            base_g.write_bytes(b"base")
            fq = _script(root / "fq.py", f"import pathlib,sys\npathlib.Path(sys.argv[1:][-2]).write_bytes({out_b!r})\n")
            common = ["qt12-qat", "--format", "q1_0", "--base-gguf", str(base_g), "--out-gguf", str(out_g), "--quantize-bin", fq]
            ok_args = [*common, "--model-params-b", "1.5", "--vram-gib", "32.0"]
            rc, r, err = _cli([*ok_args, "--dry-run", "--json"])
            self.assertEqual((rc, r["verdict"]), (0, "DRY_RUN"), err)
            rc, r, err = _cli([*ok_args, "--ptq-kld", "0.10", "--qat-kld", "0.04", "--ptq-ppl-delta-pct", "7.0", "--qat-ppl-delta-pct", "2.5", "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["artifacts"][0]["sha256"] == _sha256(out_b), err)
            rc, r, _ = _cli([*ok_args, "--ptq-kld", "0.05", "--qat-kld", "0.08", "--ptq-ppl-delta-pct", "3.0", "--qat-ppl-delta-pct", "4.0", "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "FAIL_NO_IMPROVEMENT"))
            rc, r, _ = _cli([*common, "--model-params-b", "70.0", "--vram-gib", "4.0", "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "INFEASIBLE_QAT_VRAM"))

    def test_mo02_moe_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            tp = _wjson(root / "trace.json", {"layers": [{"layer": 0, "n_experts": 4, "top_k": 2, "expert_hits": {"0": 100, "1": 90, "2": 5, "3": 2}, "expert_sigs": {"0": [1.0, 0.0], "1": [0.0, 1.0], "2": [0.99, 0.01], "3": [-1.0, 0.0]}, "expert_bytes": 1000, "shared_bytes": 200}]})
            base_g, out_g, out_b = root / "moe_base.gguf", root / "moe_pruned.gguf", b"moe-pruned-bytes"
            base_g.write_bytes(b"moe-base")
            fx = _script(root / "fm.py", f"import pathlib,sys\nargs=sys.argv[1:]\npathlib.Path(args[args.index('--out')+1]).write_bytes({out_b!r})\n")
            common = ["mo02-moe-prune", "--trace", tp, "--base-gguf", str(base_g), "--out-gguf", str(out_g), "--executor-bin", fx]
            rc, r, err = _cli([*common, "--dry-run", "--json"])
            self.assertEqual((rc, r["verdict"]), (0, "DRY_RUN"), err)
            rc, r, err = _cli([*common, "--kld-measured", "0.01", "--kld-max", "0.05", "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["artifacts"][0]["sha256"] == _sha256(out_b), err)
            rc, r, _ = _cli([*common, "--require-kld", "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "HOLD_UNVERIFIED"))

    def test_sp13_drafter_train_chain_and_stop_on_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out_dir = root / "drafter_out"
            out_dir.mkdir()
            exp_f, log_f, exp_b = out_dir / "drafter.gguf", root / "chain.log", b"drafter-gguf-export"
            hv = _script(root / "h.py", f"with open({str(log_f)!r},'a') as f: f.write('harvest\\n')\n")
            tok = _script(root / "t.py", f"with open({str(log_f)!r},'a') as f: f.write('train\\n')\n")
            tfl = _script(root / "tf.py", f"import sys\nwith open({str(log_f)!r},'a') as f: f.write('train_fail\\n')\nsys.exit(3)\n")
            ex = _script(root / "e.py", f"import pathlib,sys\nwith open({str(log_f)!r},'a') as f: f.write('export\\n')\nargs=sys.argv[1:]\npathlib.Path(args[args.index('--outfile')+1]).write_bytes({exp_b!r})\n")
            common = ["sp13-drafter-train", "--target-model", str(root / "target.gguf"), "--drafter-family", "draft-eagle3", "--dataset-path", str(root / "data.jsonl"), "--out-dir", str(out_dir), "--hidden-size", "1024", "--vocab-size", "32000", "--harvest-bin", hv, "--export-bin", ex, "--artifact-path", str(exp_f)]
            rc, r, err = _cli([*common, "--train-bin", tok, "--dry-run", "--json"])
            self.assertTrue(rc == 0 and r["verdict"] == "DRY_RUN" and len(r["steps"]) == 3 and not log_f.exists(), err)
            rc, r, err = _cli([*common, "--train-bin", tok, "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and log_f.read_text().splitlines() == ["harvest", "train", "export"] and r["artifacts"][0]["sha256"] == _sha256(exp_b), err)
            log_f.unlink()
            rc, r, _ = _cli([*common, "--train-bin", tfl, "--execute", "--json"])
            self.assertTrue(rc == 1 and not r["ok"] and log_f.read_text().splitlines() == ["harvest", "train_fail"] and len(r["steps"]) == 2)

    def test_kv14_lowrank_merge_real_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            lr_in = _wjson(root / "lr_in.json", {"n_layers": 8, "n_kv_heads": 4, "head_dim": 64, "seq_len": 4096, "rank_k": 16, "rank_v": 16, "dtype_bytes": 2})
            lr_out = root / "lr_out.json"
            mg_in = _wjson(root / "mg_in.json", {"keys": [[1.0, 0.0], [0.99, 0.01], [0.98, 0.02], [0.0, 1.0], [0.01, 0.99]], "values": [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]], "scores": [1.0, 0.2, 0.2, 0.2, 1.0], "n_sink": 1, "n_recent": 1, "target_tokens": 4})
            mg_out = root / "mg_out.json"
            rc, r, err = _cli(["kv14-lowrank-merge", "--mode", "lowrank", "--input", lr_in, "--out-json", str(lr_out), "--dry-run", "--json"])
            self.assertEqual((rc, r["verdict"]), (0, "DRY_RUN"), err)
            rc, r, err = _cli(["kv14-lowrank-merge", "--mode", "lowrank", "--input", lr_in, "--out-json", str(lr_out), "--kld-measured", "0.01", "--niah-measured", "0.99", "--require-quality", "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["verdict"] == "PASS" and lr_out.is_file() and r["artifacts"][0]["sha256"] == _sha256(lr_out.read_bytes()), err)
            rc, r, _ = _cli(["kv14-lowrank-merge", "--mode", "lowrank", "--input", lr_in, "--out-json", str(lr_out), "--kld-measured", "0.25", "--kld-max", "0.05", "--niah-measured", "0.99", "--execute", "--json"])
            self.assertEqual((rc, r["verdict"]), (1, "FAIL_QUALITY_GATE"))
            rc, r, err = _cli(["kv14-lowrank-merge", "--mode", "merge", "--input", mg_in, "--out-json", str(mg_out), "--kld-measured", "0.01", "--niah-measured", "0.98", "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["artifacts"][0]["sha256"] == _sha256(mg_out.read_bytes()), err)

    def test_tp06_hk_cts_absent_and_live_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            prefix = root / "mesa-hk"
            icd_dir, lib_dir = prefix / "share/vulkan/icd.d", prefix / "lib"
            icd_dir.mkdir(parents=True)
            lib_dir.mkdir(parents=True)
            lib_path = lib_dir / "libvulkan_asahi.so"
            lib_path.write_bytes(b"fake-icd-lib")
            icd_manifest = icd_dir / "asahi_icd.aarch64.json"
            _wjson(icd_manifest, {"file_format_version": "1.0.0", "ICD": {"library_path": str(lib_path), "api_version": "1.4.0"}})
            icd_res = hk_coopmat_readiness.check_live_icd(vk_driver_files=str(icd_manifest), prefix_path=str(prefix))
            self.assertEqual((icd_res["ok"], icd_res["verdict"], icd_res["library_exists"]), (True, "PASS", True))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = hk_coopmat_readiness.main(["--check-icd", "--vk-driver-files", str(icd_manifest), "--prefix", str(prefix), "--json"])
            self.assertEqual((rc, json.loads(buf.getvalue())["verdict"]), (0, "PASS"))
            missing = str(root / "no-deqp-vk")
            rc, r, _ = _cli(["tp06-hk-cts", "--deqp-bin", missing, "--vk-driver-files", str(icd_manifest), "--prefix", str(prefix), "--execute", "--json"])
            self.assertEqual((rc, r["ok"], r["verdict"]), (1, False, "CTS_RUNNER_ABSENT"))
            rc, r, err = _cli(["tp06-hk-cts", "--deqp-bin", missing, "--vk-driver-files", str(icd_manifest), "--prefix", str(prefix), "--dry-run", "--json"])
            self.assertEqual((rc, r["verdict"]), (0, "DRY_RUN"), err)
            dok = _script(root / "deqp_ok.py", "print('Passed: 12/12 (100.0%)')\nprint('Failed: 0/12 (0.0%)')\n")
            dfail = _script(root / "deqp_fail.py", "import sys\nprint('Passed: 10/12')\nprint('Failed: 2/12')\nsys.exit(1)\n")
            old_vk = os.environ.pop("VK_DRIVER_FILES", None)
            try:
                rc, r, _ = _cli(["tp06-hk-cts", "--deqp-bin", dok, "--execute", "--json"])
                self.assertEqual((rc, r["verdict"]), (1, "ICD_NOT_CONFIGURED"))
            finally:
                if old_vk is not None:
                    os.environ["VK_DRIVER_FILES"] = old_vk
            rc, r, err = _cli(["tp06-hk-cts", "--deqp-bin", dok, "--vk-driver-files", str(icd_manifest), "--prefix", str(prefix), "--execute", "--json"])
            self.assertTrue(rc == 0 and r["ok"] and r["verdict"] == "PASS" and r["steps"][0]["stdout_sha256"] is not None, err)
            rc, r, _ = _cli(["tp06-hk-cts", "--deqp-bin", dfail, "--vk-driver-files", str(icd_manifest), "--prefix", str(prefix), "--execute", "--json"])
            self.assertEqual((rc, r["ok"], r["verdict"]), (1, False, "HOLD_CTS_FAILURE"))


if __name__ == "__main__":
    sys.exit(unittest.main())
