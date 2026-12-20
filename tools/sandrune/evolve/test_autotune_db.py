"""KE-05 shape-specialized autotune database: fail-closed, dominance, atomicity, and CLI tests."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.sandrune.evolve.autotune_db import (
    ABBA_VERDICT_WIN,
    AUTOTUNE_DB_SCHEMA,
    AutotuneDBCorruptError,
    AutotuneDBError,
    ShapeSpecializedAutotuneDB,
    canonical_abba_verdict,
    db_key,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SHA = "a" * 64
COMMIT = "3ca66b85cbbac4325c193b38816b9196eddcf7a4"
STAMP = "2026-12-20T00:00:00Z"

BASE_QUERY = {
    "gpu_vendor": "nvidia",
    "device_id": "rtx2060maxq",
    "driver_version": "550.120",
    "op": "mul_mm_cm1",
    "quant": "q4_K",
    "kv_type": "none",
    "m": 4096,
    "n": 512,
    "k": 14336,
}

BASE_CONFIG = {
    "tile_bm": 128,
    "tile_bn": 128,
    "tile_bk": 64,
    "n_warps": 8,
    "split_k": 1,
    "env_overrides": {"GGML_VK_Q1_0_MM_MIN_N": "2048"},
}


def _kwargs(**overrides):
    kw = {
        **BASE_QUERY,
        "config": copy.deepcopy(BASE_CONFIG),
        "baseline_us": 1000.0,
        "candidate_us": 900.0,
        "verdict": ABBA_VERDICT_WIN,
        "receipt_sha256": SHA,
        "commit": COMMIT,
        "recorded_at": STAMP,
    }
    kw.update(overrides)
    return kw


def _query(**overrides):
    q = dict(BASE_QUERY)
    q.update(overrides)
    return q


class TestAutotuneDB(unittest.TestCase):
    def test_exact_lookup_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            res = db.record(**_kwargs())
            self.assertEqual(res["action"], "created")
            hit = db.lookup(_query())
            self.assertEqual(hit["status"], "hit")
            self.assertEqual(hit["match"], "exact")
            self.assertEqual(hit["bucket_distance"], 0)
            self.assertEqual(hit["entry"]["config"]["tile_bm"], 128)
            self.assertEqual(hit["entry"]["verdict"], "WIN")
            self.assertEqual(hit["entry"]["receipt_sha256"], SHA)
            self.assertEqual(hit["entry"]["commit"], COMMIT)
            self.assertEqual(hit["entry"]["recorded_at"], STAMP)
            self.assertAlmostEqual(hit["entry"]["speedup_pct"], 10.0)
            # Mutating the returned entry must not touch the stored one.
            hit["entry"]["config"]["tile_bm"] = 1
            self.assertEqual(db.lookup(_query())["entry"]["config"]["tile_bm"], 128)

    def test_db_key_deterministic_and_shape_sensitive(self):
        self.assertEqual(db_key(**_query()), db_key(**_query()))
        for field in ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type", "m", "n", "k"):
            with self.subTest(field=field):
                self.assertNotEqual(db_key(**_query()), db_key(**_query(**{field: _query()[field] + ("x" if field in
                    ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type") else 1)})))

    def test_verdict_canonicalization_maps_roofline_tokens(self):
        self.assertEqual(canonical_abba_verdict("WIN"), "WIN")
        self.assertEqual(canonical_abba_verdict("PASS_WIN"), "WIN")
        self.assertEqual(canonical_abba_verdict("FAIL_REGRESSION"), "LOSS")
        self.assertEqual(canonical_abba_verdict("BLOCKED_QUALITY"), "LOSS")
        self.assertEqual(canonical_abba_verdict("REGRESSION"), "LOSS")
        self.assertEqual(canonical_abba_verdict("HOLD_NO_DOMINANCE"), "INCONCLUSIVE")
        self.assertEqual(canonical_abba_verdict("NEUTRAL"), "INCONCLUSIVE")
        with self.assertRaises(AutotuneDBError):
            canonical_abba_verdict("SPECTACULAR")
        with self.assertRaises(AutotuneDBError):
            canonical_abba_verdict(7)

    def test_record_refuses_non_win_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            for verdict in ("LOSS", "NOISE", "INCONCLUSIVE", "FAIL_REGRESSION", "HOLD_NO_DOMINANCE",
                            "BLOCKED_QUALITY", "REGRESSION", "NEUTRAL", "win", ""):
                with self.subTest(verdict=verdict):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(verdict=verdict))
            self.assertEqual(len(db), 0)

    def test_record_refuses_non_finite_and_nonpositive_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            bad_timings = [float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "900"]
            for field in ("baseline_us", "candidate_us", "baseline_t_s", "candidate_t_s"):
                for val in bad_timings:
                    with self.subTest(field=field, val=val):
                        with self.assertRaises(AutotuneDBError):
                            db.record(**_kwargs(**{field: val}))
            # NaN leaking through a config dict must also fail closed.
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(config={"tile_bm": float("nan")}))

    def test_record_refuses_invalid_identity_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            for field in ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type"):
                with self.subTest(field=field):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(**{field: "  "}))
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(**{field: 42}))
            for field in ("m", "n", "k"):
                with self.subTest(field=field):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(**{field: 0}))
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(**{field: True}))
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(**{field: 4096.0}))
            for bad_config in ({}, [], {"env_overrides": {"K": 1}}, {"env_overrides": {"A=B": "1"}},
                               {"env_overrides": []}, {"tile_bm": None}):
                with self.subTest(bad_config=bad_config):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(config=bad_config))

    def test_record_requires_receipt_sha_and_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(receipt_sha256="deadbeef"))
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(receipt_sha256=64))
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(commit="  "))
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(recorded_at="2026-12-20 00:00:00"))
            # Uppercase hex is normalized deterministically to the canonical lowercase form.
            res = db.record(**_kwargs(receipt_sha256="A" * 64))
            self.assertEqual(res["entry"]["receipt_sha256"], "a" * 64)

    def test_nearest_bucket_match_within_same_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            db.record(**_kwargs(m=512, n=256, k=8192))
            # Same identity, nearby shape: bucket exponent distance m:1 n:1 k:0 -> 2.
            near = db.lookup(_query(m=1024, n=512, k=14336), allow_nearest=True)
            self.assertEqual(near["status"], "hit")
            self.assertEqual(near["match"], "nearest")
            self.assertEqual(near["bucket_distance"], 2)
            self.assertEqual((near["entry"]["key"]["m"], near["entry"]["key"]["n"], near["entry"]["key"]["k"]), (512, 256, 8192))
            # Exact match wins over nearest even with fallback enabled.
            self.assertEqual(db.lookup(_query(m=512, n=256, k=8192), allow_nearest=True)["match"], "exact")
            # Without allow_nearest the nearby shape is a hard miss.
            self.assertEqual(db.lookup(_query(m=1024, n=512, k=14336))["status"], "miss")

    def test_nearest_respects_bucket_distance_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            db.record(**_kwargs(m=4096, n=512, k=14336))
            # k exponent distance 3 exceeds the default bound of 2.
            far = db.lookup(_query(m=4096, n=512, k=1024), allow_nearest=True)
            self.assertEqual(far["status"], "miss")
            # Widening the bound stays inside the same identity group and hits.
            wide = db.lookup(_query(m=4096, n=512, k=1024), allow_nearest=True, max_bucket_distance=3)
            self.assertEqual(wide["status"], "hit")
            self.assertEqual(wide["bucket_distance"], 3)
            with self.assertRaises(AutotuneDBError):
                db.lookup(_query(), allow_nearest=True, max_bucket_distance=-1)
            with self.assertRaises(AutotuneDBError):
                db.lookup(_query(), allow_nearest=True, max_bucket_distance=1.5)

    def test_nearest_tiebreak_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            db.record(**_kwargs(m=64, n=256, k=4096, config={"tile_bm": 64}))
            db.record(**_kwargs(m=256, n=64, k=4096, config={"tile_bm": 256}))
            picks = set()
            for _ in range(5):
                res = db.lookup(_query(m=128, n=128, k=4096), allow_nearest=True)
                self.assertEqual(res["match"], "nearest")
                picks.add((res["entry"]["key"]["m"], res["entry"]["key"]["n"]))
            self.assertEqual(picks, {(64, 256)})

    def test_nearest_never_crosses_identity_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            db.record(**_kwargs())
            flips = {
                "gpu_vendor": "amd",
                "device_id": "rx6700xt",
                "driver_version": "24.1",
                "op": "mul_mat_vecq",
                "quant": "q8_0",
                "kv_type": "f16",
            }
            for field, other in flips.items():
                with self.subTest(field=field):
                    self.assertEqual(db.lookup(_query(**{field: other}), allow_nearest=True)["status"], "miss")
                    self.assertEqual(
                        db.export_env_overrides(_query(**{field: other}), allow_nearest=True), {}
                    )

    def test_dominance_update_replaces_only_strictly_faster(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            first = db.record(**_kwargs(candidate_us=900.0))
            self.assertEqual(first["action"], "created")
            slower = db.record(**_kwargs(candidate_us=950.0, config={"tile_bm": 256}))
            self.assertEqual(slower["action"], "kept")
            self.assertEqual(db.entry(db_key(**_query()))["config"]["tile_bm"], 128)
            equal = db.record(**_kwargs(candidate_us=900.0, config={"tile_bm": 256}))
            self.assertEqual(equal["action"], "kept")
            self.assertEqual(db.entry(db_key(**_query()))["config"]["tile_bm"], 128)
            faster = db.record(**_kwargs(candidate_us=800.0, config={"tile_bm": 96}))
            self.assertEqual(faster["action"], "replaced")
            self.assertEqual(faster["previous"]["candidate_us"], 900.0)
            self.assertEqual(db.entry(db_key(**_query()))["config"]["tile_bm"], 96)

    def test_atomic_save_reload_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "db.json"
            db = ShapeSpecializedAutotuneDB(path)
            db.record(**_kwargs())
            db.record(**_kwargs(quant="q8_0", candidate_us=850.0))
            db.save()
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["db.json"])
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema"], AUTOTUNE_DB_SCHEMA)
            self.assertEqual(len(raw["entries"]), 2)
            reloaded = ShapeSpecializedAutotuneDB(path)
            self.assertEqual(reloaded.keys(), db.keys())
            self.assertEqual(reloaded.entry(db_key(**_query())), db.entry(db_key(**_query())))
            # Second save must not leave stale tmp files behind.
            reloaded.save()
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["db.json"])

    def test_corrupt_file_fails_closed_and_recover_quarantines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            path.write_text("{not json at all", encoding="utf-8")
            with self.assertRaises(AutotuneDBCorruptError):
                ShapeSpecializedAutotuneDB(path)
            recovered = ShapeSpecializedAutotuneDB(path, recover=True)
            self.assertEqual(len(recovered), 0)
            quarantined = [p for p in Path(tmp).iterdir() if ".corrupt." in p.name]
            self.assertEqual(len(quarantined), 1)
            recovered.record(**_kwargs())
            recovered.save()
            self.assertEqual(ShapeSpecializedAutotuneDB(path).keys(), recovered.keys())
            # NaN constants injected into the file are rejected, not parsed.
            path.write_text(json.dumps({"schema": AUTOTUNE_DB_SCHEMA, "entries": {}})[:-1] + ',"x": NaN}', encoding="utf-8")
            with self.assertRaises(AutotuneDBCorruptError):
                ShapeSpecializedAutotuneDB(path)

    def test_load_rejects_schema_mismatch_and_tampered_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            good = ShapeSpecializedAutotuneDB(path)
            good.record(**_kwargs())
            good.save()
            payload = json.loads(path.read_text(encoding="utf-8"))

            payload["schema"] = "sandrune.autotune_db_ke05.v2"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(AutotuneDBCorruptError):
                ShapeSpecializedAutotuneDB(path)

            payload["schema"] = AUTOTUNE_DB_SCHEMA
            tampering = [
                ("verdict_loss", lambda ent: ent.update(verdict="LOSS")),
                ("zero_timing", lambda ent: ent.update(candidate_us=0.0)),
                ("bad_receipt_sha", lambda ent: ent.update(receipt_sha256="zz")),
                ("missing_config", lambda ent: ent.pop("config")),
                ("non_canonical_key", lambda ent: ent["key"].update(m=1)),
            ]
            for label, mutate in tampering:
                tampered = copy.deepcopy(payload)
                for ent in tampered["entries"].values():
                    mutate(ent)
                path.write_text(json.dumps(tampered), encoding="utf-8")
                with self.subTest(tamper=label):
                    with self.assertRaises(AutotuneDBCorruptError):
                        ShapeSpecializedAutotuneDB(path)

    def test_export_env_overrides_sorted_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            db = ShapeSpecializedAutotuneDB(path)
            db.record(**_kwargs(config={
                "tile_bm": 128,
                "env_overrides": {"ZZ_TOP": "1", "AA_BOT": "2", "MM_MID": "3"},
            }))
            env = db.export_env_overrides(_query())
            self.assertEqual(list(env.keys()), sorted(env.keys()))
            self.assertEqual(env, {"AA_BOT": "2", "MM_MID": "3", "ZZ_TOP": "1"})
            self.assertEqual(db.export_env_overrides(_query()), env)
            db.save()
            self.assertEqual(ShapeSpecializedAutotuneDB(path).export_env_overrides(_query()), env)
            # Entries without env_overrides export an empty dict; misses too.
            db.record(**_kwargs(quant="q8_0", config={"tile_bn": 64}))
            self.assertEqual(db.export_env_overrides(_query(quant="q8_0")), {})
            self.assertEqual(db.export_env_overrides(_query(quant="q6_K")), {})

    def test_missing_database_and_unknown_query_fail_soft_on_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "absent.json"
            self.assertFalse(path.exists())
            db = ShapeSpecializedAutotuneDB(path)
            self.assertEqual(len(db), 0)
            self.assertEqual(db.lookup(_query())["status"], "miss")
            self.assertEqual(db.lookup(_query(), allow_nearest=True)["status"], "miss")
            self.assertEqual(db.export_env_overrides(_query(), allow_nearest=True), {})
            self.assertFalse(db_key(**_query()) in db)

    def test_symlink_save_and_load_refused_and_precreated_tmp_symlink_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            victim = Path(tmp) / "victim.txt"
            victim.write_text("KEEP", encoding="utf-8")

            # Symlink at DB path refused on load and save.
            link_path = Path(tmp) / "db_link.json"
            os.symlink(victim, link_path)
            with self.assertRaises(AutotuneDBCorruptError):
                ShapeSpecializedAutotuneDB(link_path)
            with self.assertRaises(AutotuneDBCorruptError):
                ShapeSpecializedAutotuneDB(link_path, recover=True)

            real_path = Path(tmp) / "db.json"
            db = ShapeSpecializedAutotuneDB(real_path)
            db.record(**_kwargs())
            db.path = link_path
            with self.assertRaises(AutotuneDBError):
                db.save()
            self.assertEqual(victim.read_text(encoding="utf-8"), "KEEP")

            # Directory at DB path refused on load and save.
            dir_path = Path(tmp) / "db_dir"
            dir_path.mkdir()
            with self.assertRaises(AutotuneDBCorruptError):
                ShapeSpecializedAutotuneDB(dir_path)
            db.path = dir_path
            with self.assertRaises(AutotuneDBError):
                db.save()

            # Pre-created tmp symlink must never be followed, overwritten, or unlinked.
            db.path = real_path
            fixed_hex = "deadbeef0102"
            expected_tmp = real_path.with_name(f"{real_path.name}.tmp.{os.getpid()}.{db._save_seq + 1}.{fixed_hex}")
            os.symlink(victim, expected_tmp)
            with mock.patch("tools.sandrune.evolve.autotune_db.secrets.token_hex", return_value=fixed_hex):
                with self.assertRaises(FileExistsError):
                    db.save()
            self.assertEqual(victim.read_text(encoding="utf-8"), "KEEP")
            self.assertTrue(expected_tmp.is_symlink())
            self.assertFalse(real_path.exists())

    def test_win_regression_guard_rejects_non_improving_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            for b_us, c_us in ((1000.0, 1000.0), (1000.0, 1050.0)):
                with self.subTest(baseline_us=b_us, candidate_us=c_us):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(baseline_us=b_us, candidate_us=c_us))
            self.assertEqual(len(db), 0)

    def test_caller_config_deepcopy_and_circular_config_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            caller_cfg = {
                "tile_bm": 128,
                "nested": {"list": [1, 2, 3]},
                "env_overrides": {"K": "V"},
            }
            db.record(**_kwargs(config=caller_cfg))
            caller_cfg["nested"]["list"].append(999)
            caller_cfg["env_overrides"]["K"] = "MUTATED"
            stored = db.lookup(_query())["entry"]["config"]
            self.assertEqual(stored["nested"]["list"], [1, 2, 3])
            self.assertEqual(stored["env_overrides"]["K"], "V")

            # Circular dict and list must fail closed with AutotuneDBError, not RecursionError.
            circ_dict = {"tile_bm": 128}
            circ_dict["self"] = circ_dict
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(quant="q8_0", config=circ_dict))

            circ_list = []
            circ_list.append(circ_list)
            with self.assertRaises(AutotuneDBError):
                db.record(**_kwargs(quant="q6_K", config={"loop": circ_list}))

    def test_control_chars_and_invalid_calendar_timestamp_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ShapeSpecializedAutotuneDB(Path(tmp) / "db.json")
            for bad in ("a\x00b", "a\nb", "a\rb", "a\tb", "a\x7fb", "\x1b[31mred"):
                with self.subTest(bad=bad):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(op=bad))
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(config={"env_overrides": {bad: "1"}}))
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(config={"env_overrides": {"KEY": bad}}))
            for bad_ts in ("2026-02-30T00:00:00Z", "2026-13-01T00:00:00Z", "2026-01-01T25:00:00Z"):
                with self.subTest(bad_ts=bad_ts):
                    with self.assertRaises(AutotuneDBError):
                        db.record(**_kwargs(recorded_at=bad_ts))

    def test_quarantine_corrupt_uses_unique_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.json"
            path.write_text("{corrupt1", encoding="utf-8")
            ShapeSpecializedAutotuneDB(path, recover=True)
            path.write_text("{corrupt2", encoding="utf-8")
            ShapeSpecializedAutotuneDB(path, recover=True)
            quarantined = sorted(p.name for p in Path(tmp).iterdir() if ".corrupt." in p.name)
            self.assertEqual(len(quarantined), 2)


class TestAutotuneDBCLI(unittest.TestCase):
    def _run(self, *cli_args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.evolve.autotune_db", *cli_args],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120,
        )

    def _query_args(self, **overrides):
        q = _query(**overrides)
        args = ["--db", q.pop("_db", "")]
        for field in ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type"):
            args += [f"--{field.replace('_', '-')}", q[field]]
        for field in ("m", "n", "k"):
            args += [f"--{field}", str(q[field])]
        return args

    def test_cli_record_lookup_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "db.json")
            rec = self._run("db-record",
                            "--config", json.dumps(BASE_CONFIG),
                            "--baseline-us", "1000", "--candidate-us", "900",
                            "--verdict", "WIN", "--receipt-sha256", SHA, "--commit", COMMIT,
                            "--recorded-at", STAMP,
                            *self._query_args(_db=db_path))
            self.assertEqual(rec.returncode, 0, rec.stderr)
            rec_json = json.loads(rec.stdout)
            self.assertEqual(rec_json["action"], "created")
            # Re-recording a slower candidate keeps the stored winner.
            rec2 = self._run("db-record",
                             "--config", json.dumps({"tile_bm": 256}),
                             "--baseline-us", "1000", "--candidate-us", "999",
                             "--receipt-sha256", SHA, "--commit", COMMIT,
                             *self._query_args(_db=db_path))
            self.assertEqual(rec2.returncode, 0, rec2.stderr)
            self.assertEqual(json.loads(rec2.stdout)["action"], "kept")

            lu = self._run("db-lookup", *self._query_args(_db=db_path))
            self.assertEqual(lu.returncode, 0, lu.stderr)
            self.assertEqual(json.loads(lu.stdout)["match"], "exact")

            lu_near = self._run("db-lookup", "--allow-nearest", *self._query_args(_db=db_path, m=4099))
            self.assertEqual(lu_near.returncode, 0, lu_near.stderr)
            self.assertEqual(json.loads(lu_near.stdout)["match"], "nearest")

            ex = self._run("db-export", *self._query_args(_db=db_path))
            self.assertEqual(ex.returncode, 0, ex.stderr)
            ex_json = json.loads(ex.stdout)
            self.assertEqual(ex_json["status"], "hit")
            self.assertEqual(ex_json["env_overrides"], {"GGML_VK_Q1_0_MM_MIN_N": "2048"})
            self.assertEqual(list(ex_json["env_overrides"].keys()), sorted(ex_json["env_overrides"].keys()))

    def test_cli_lookup_miss_and_export_miss_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "db.json")
            lu = self._run("db-lookup", *self._query_args(_db=db_path))
            self.assertEqual(lu.returncode, 1)
            self.assertEqual(json.loads(lu.stdout)["status"], "miss")
            ex = self._run("db-export", *self._query_args(_db=db_path))
            self.assertEqual(ex.returncode, 1)
            self.assertEqual(json.loads(ex.stdout)["env_overrides"], {})

    def test_cli_refuses_non_win_verdict_and_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "db.json")
            rec = self._run("db-record",
                            "--config", json.dumps({"tile_bm": 128}),
                            "--baseline-us", "1000", "--candidate-us", "900",
                            "--verdict", "NOISE", "--receipt-sha256", SHA, "--commit", COMMIT,
                            *self._query_args(_db=db_path))
            self.assertEqual(rec.returncode, 2)
            self.assertIn("ERROR", rec.stderr)
            rec_nan = self._run("db-record",
                                "--config", json.dumps({"tile_bm": 128}),
                                "--baseline-us", "nan", "--candidate-us", "900",
                                "--receipt-sha256", SHA, "--commit", COMMIT,
                                *self._query_args(_db=db_path))
            self.assertEqual(rec_nan.returncode, 2)
            self.assertIn("ERROR", rec_nan.stderr)
            # Nothing was persisted by the refused recordings.
            self.assertFalse(Path(db_path).exists())


if __name__ == "__main__":
    unittest.main()
