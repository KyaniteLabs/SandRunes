"""KE-05 shape-specialized autotune database: fail-closed, dominance, atomicity, and CLI tests."""
import copy, json, os, tempfile, unittest
from pathlib import Path
from unittest import mock

from tools.sandrune.evolve import autotune_db as adb
from tools.sandrune.evolve._test_helpers import assert_all_raise, run_py_mod

SHA, COMMIT, STAMP = "a" * 64, "3ca66b85cbbac4325c193b38816b9196eddcf7a4", "2026-12-20T00:00:00Z"
BASE_Q = {"gpu_vendor": "nvidia", "device_id": "rtx2060maxq", "driver_version": "550.120",
          "op": "mul_mm_cm1", "quant": "q4_K", "kv_type": "none", "m": 4096, "n": 512, "k": 14336}
BASE_CFG = {"tile_bm": 128, "tile_bn": 128, "tile_bk": 64, "n_warps": 8, "split_k": 1,
            "env_overrides": {"GGML_VK_Q1_0_MM_MIN_N": "2048"}}
_kw = lambda **ov: {**BASE_Q, "config": copy.deepcopy(BASE_CFG), "baseline_us": 1000.0, "candidate_us": 900.0,
                    "verdict": adb.ABBA_VERDICT_WIN, "receipt_sha256": SHA, "commit": COMMIT, "recorded_at": STAMP, **ov}
_q = lambda **ov: {**BASE_Q, **ov}


class TestAutotuneDB(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.db_p = self.tmp / "db.json"

    def _db(self, path=None, **kw):
        return adb.ShapeSpecializedAutotuneDB(path or self.db_p, **kw)

    def test_exact_lookup_key_and_verdict_canonicalization(self):
        db = self._db()
        self.assertEqual(db.record(**_kw())["action"], "created")
        hit = db.lookup(_q())
        ent = hit["entry"]
        self.assertEqual((hit["status"], hit["match"], hit["bucket_distance"], ent["config"]["tile_bm"],
                          ent["verdict"], ent["receipt_sha256"], ent["commit"], ent["recorded_at"]),
                         ("hit", "exact", 0, 128, "WIN", SHA, COMMIT, STAMP))
        self.assertAlmostEqual(ent["speedup_pct"], 10.0)
        ent["config"]["tile_bm"] = 1
        self.assertEqual(db.lookup(_q())["entry"]["config"]["tile_bm"], 128)

        self.assertEqual(adb.db_key(**_q()), adb.db_key(**_q()))
        sfs = ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type")
        for f in (*sfs, "m", "n", "k"):
            self.assertNotEqual(adb.db_key(**_q()), adb.db_key(**_q(**{f: _q()[f] + ("x" if f in sfs else 1)})))

        for raw, exp in (("WIN", "WIN"), ("PASS_WIN", "WIN"), ("FAIL_REGRESSION", "LOSS"), ("BLOCKED_QUALITY", "LOSS"),
                         ("REGRESSION", "LOSS"), ("HOLD_NO_DOMINANCE", "INCONCLUSIVE"), ("NEUTRAL", "INCONCLUSIVE")):
            self.assertEqual(adb.canonical_abba_verdict(raw), exp)
        assert_all_raise(self, adb.AutotuneDBError, adb.canonical_abba_verdict, ("SPECTACULAR", 7))

    def test_record_validation_verdicts_timings_identity_config_and_provenance(self):
        db = self._db()
        bad_v = ("LOSS", "NOISE", "INCONCLUSIVE", "FAIL_REGRESSION", "HOLD_NO_DOMINANCE",
                 "BLOCKED_QUALITY", "REGRESSION", "NEUTRAL", "win", "")
        assert_all_raise(self, adb.AutotuneDBError, lambda v: db.record(**_kw(verdict=v)), bad_v)
        self.assertEqual(len(db), 0)

        bad_t = (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "900")
        assert_all_raise(self, adb.AutotuneDBError, lambda f, v: db.record(**_kw(**{f: v})),
                         [(f, v) for f in ("baseline_us", "candidate_us", "baseline_t_s", "candidate_t_s") for v in bad_t], unpack="*")
        assert_all_raise(self, adb.AutotuneDBError, lambda c: db.record(**_kw(config=c)),
                         ({"tile_bm": float("nan")}, {}, [], {"env_overrides": {"K": 1}}, {"env_overrides": {"A=B": "1"}}, {"env_overrides": []}, {"tile_bm": None}))
        assert_all_raise(self, adb.AutotuneDBError, lambda f, b: db.record(**_kw(**{f: b})),
                         [(f, b) for f in ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type") for b in ("  ", 42)]
                         + [(f, b) for f in ("m", "n", "k") for b in (0, True, 4096.0)], unpack="*")
        assert_all_raise(self, adb.AutotuneDBError, lambda **ov: db.record(**_kw(**ov)), (
            {"receipt_sha256": "deadbeef"}, {"receipt_sha256": 64}, {"commit": "  "}, {"recorded_at": "2026-12-20 00:00:00"},
            {"baseline_us": 1000.0, "candidate_us": 1000.0}, {"baseline_us": 1000.0, "candidate_us": 1050.0},
        ), unpack="**")
        self.assertEqual(len(db), 0)
        self.assertEqual(db.record(**_kw(receipt_sha256="A" * 64))["entry"]["receipt_sha256"], "a" * 64)

    def test_nearest_bucket_bounds_tiebreak_and_identity_boundaries(self):
        db = self._db()
        db.record(**_kw(m=512, n=256, k=8192))
        near = db.lookup(_q(m=1024, n=512, k=14336), allow_nearest=True)
        self.assertEqual((near["status"], near["match"], near["bucket_distance"],
                          near["entry"]["key"]["m"], near["entry"]["key"]["n"], near["entry"]["key"]["k"],
                          db.lookup(_q(m=512, n=256, k=8192), allow_nearest=True)["match"],
                          db.lookup(_q(m=1024, n=512, k=14336))["status"]),
                         ("hit", "nearest", 2, 512, 256, 8192, "exact", "miss"))

        db2 = self._db(self.tmp / "db2.json")
        db2.record(**_kw(m=4096, n=512, k=14336))
        wide = db2.lookup(_q(m=4096, n=512, k=1024), allow_nearest=True, max_bucket_distance=3)
        self.assertEqual((db2.lookup(_q(m=4096, n=512, k=1024), allow_nearest=True)["status"], wide["status"], wide["bucket_distance"]), ("miss", "hit", 3))
        assert_all_raise(self, adb.AutotuneDBError, lambda d: db2.lookup(_q(), allow_nearest=True, max_bucket_distance=d), (-1, 1.5))

        db3 = self._db(self.tmp / "db3.json")
        db3.record(**_kw(m=64, n=256, k=4096, config={"tile_bm": 64}))
        db3.record(**_kw(m=256, n=64, k=4096, config={"tile_bm": 256}))
        picks = {(r["entry"]["key"]["m"], r["entry"]["key"]["n"]) for _ in range(5)
                 for r in [db3.lookup(_q(m=128, n=128, k=4096), allow_nearest=True)] if r["match"] == "nearest"}
        self.assertEqual(picks, {(64, 256)})

        for f, o in (("gpu_vendor", "amd"), ("device_id", "rx6700xt"), ("driver_version", "24.1"),
                     ("op", "mul_mat_vecq"), ("quant", "q8_0"), ("kv_type", "f16")):
            self.assertEqual((db2.lookup(_q(**{f: o}), allow_nearest=True)["status"],
                              db2.export_env_overrides(_q(**{f: o}), allow_nearest=True)), ("miss", {}))

    def test_dominance_save_reload_missing_and_env_export(self):
        db = self._db()
        self.assertEqual(db.record(**_kw(candidate_us=900.0))["action"], "created")
        for us in (950.0, 900.0):
            self.assertEqual((db.record(**_kw(candidate_us=us, config={"tile_bm": 256}))["action"],
                              db.entry(adb.db_key(**_q()))["config"]["tile_bm"]), ("kept", 128))
        fast = db.record(**_kw(candidate_us=800.0, config={"tile_bm": 96}))
        self.assertEqual((fast["action"], fast["previous"]["candidate_us"], db.entry(adb.db_key(**_q()))["config"]["tile_bm"]), ("replaced", 900.0, 96))

        path = self.tmp / "nested/db.json"
        db2 = self._db(path)
        db2.record(**_kw(config={"tile_bm": 128, "env_overrides": {"ZZ_TOP": "1", "AA_BOT": "2", "MM_MID": "3"}}))
        db2.record(**_kw(quant="q8_0", candidate_us=850.0, config={"tile_bn": 64}))
        db2.save()
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((sorted(p.name for p in path.parent.iterdir()), raw["schema"], len(raw["entries"])), (["db.json"], adb.AUTOTUNE_DB_SCHEMA, 2))
        rt = self._db(path)
        env = rt.export_env_overrides(_q())
        self.assertEqual((rt.keys(), rt.entry(adb.db_key(**_q())), list(env.keys()), env,
                          rt.export_env_overrides(_q(quant="q8_0")), rt.export_env_overrides(_q(quant="q6_K"))),
                         (db2.keys(), db2.entry(adb.db_key(**_q())), sorted(env.keys()), {"AA_BOT": "2", "MM_MID": "3", "ZZ_TOP": "1"}, {}, {}))
        rt.save()
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["db.json"])

        abs_db = self._db(self.tmp / "absent.json")
        self.assertEqual((len(abs_db), abs_db.lookup(_q())["status"], abs_db.lookup(_q(), allow_nearest=True)["status"],
                          abs_db.export_env_overrides(_q(), allow_nearest=True), adb.db_key(**_q()) in abs_db),
                         (0, "miss", "miss", {}, False))

    def test_corrupt_quarantine_tamper_symlinks_cycles_and_control_chars(self):
        self.db_p.write_text("{not json at all", encoding="utf-8")
        with self.assertRaises(adb.AutotuneDBCorruptError):
            self._db()
        rec = self._db(recover=True)
        self.assertEqual((len(rec), len([p for p in self.tmp.iterdir() if ".corrupt." in p.name])), (0, 1))
        rec.record(**_kw())
        rec.save()
        self.assertEqual(self._db().keys(), rec.keys())

        self.db_p.write_text(json.dumps({"schema": adb.AUTOTUNE_DB_SCHEMA, "entries": {}})[:-1] + ',"x": NaN}', encoding="utf-8")
        with self.assertRaises(adb.AutotuneDBCorruptError):
            self._db()
        self.db_p.write_text("{corrupt2", encoding="utf-8")
        self._db(recover=True)
        self.assertEqual(len([p for p in self.tmp.iterdir() if ".corrupt." in p.name]), 2)

        gp = self.tmp / "good.json"
        g = self._db(gp)
        g.record(**_kw())
        g.save()
        pl = json.loads(gp.read_text(encoding="utf-8"))
        gp.write_text(json.dumps({**pl, "schema": "sandrune.autotune_db_ke05.v2"}), encoding="utf-8")
        with self.assertRaises(adb.AutotuneDBCorruptError):
            self._db(gp)
        for lbl, mut in (("verdict", lambda e: e.update(verdict="LOSS")), ("zero", lambda e: e.update(candidate_us=0.0)),
                         ("sha", lambda e: e.update(receipt_sha256="zz")), ("nocfg", lambda e: e.pop("config")), ("key", lambda e: e["key"].update(m=1))):
            t = copy.deepcopy(pl)
            for ent in t["entries"].values():
                mut(ent)
            gp.write_text(json.dumps(t), encoding="utf-8")
            with self.subTest(tamper=lbl), self.assertRaises(adb.AutotuneDBCorruptError):
                self._db(gp)

        vic, lnk, dpth = self.tmp / "victim.txt", self.tmp / "db_link.json", self.tmp / "db_dir"
        vic.write_text("KEEP", encoding="utf-8")
        os.symlink(vic, lnk)
        dpth.mkdir()
        assert_all_raise(self, adb.AutotuneDBCorruptError, lambda p, r: self._db(p, recover=r), ((lnk, False), (lnk, True), (dpth, False)), unpack="*")
        db_s = self._db(self.tmp / "s.json")
        db_s.record(**_kw())
        for bad_p in (lnk, dpth):
            db_s.path = bad_p
            with self.assertRaises(adb.AutotuneDBError):
                db_s.save()
        db_s.path = self.tmp / "s2.json"
        etmp = db_s.path.with_name(f"{db_s.path.name}.tmp.{os.getpid()}.{db_s._save_seq + 1}.deadbeef0102")
        os.symlink(vic, etmp)
        with mock.patch("tools.sandrune.evolve.autotune_db.secrets.token_hex", return_value="deadbeef0102"), self.assertRaises(FileExistsError):
            db_s.save()
        self.assertEqual((vic.read_text(encoding="utf-8"), etmp.is_symlink(), db_s.path.exists()), ("KEEP", True, False))

        ccfg = {"tile_bm": 128, "nested": {"list": [1, 2, 3]}, "env_overrides": {"K": "V"}}
        db_c = self._db(self.tmp / "c.json")
        db_c.record(**_kw(config=ccfg))
        ccfg["nested"]["list"].append(999)
        ccfg["env_overrides"]["K"] = "MUTATED"
        st = db_c.lookup(_q())["entry"]["config"]
        self.assertEqual((st["nested"]["list"], st["env_overrides"]["K"]), ([1, 2, 3], "V"))
        cd: dict = {"tile_bm": 128}
        cd["self"] = cd
        cl: list = []
        cl.append(cl)
        assert_all_raise(self, adb.AutotuneDBError, lambda q, c: db_c.record(**_kw(quant=q, config=c)), (("q8_0", cd), ("q6_K", {"loop": cl})), unpack="*")
        for bad in ("a\x00b", "a\nb", "a\rb", "a\tb", "a\x7fb", "\x1b[31mred"):
            assert_all_raise(self, adb.AutotuneDBError, lambda **ov: db_c.record(**_kw(**ov)),
                             ({"op": bad}, {"config": {"env_overrides": {bad: "1"}}}, {"config": {"env_overrides": {"KEY": bad}}}), unpack="**")
        assert_all_raise(self, adb.AutotuneDBError, lambda ts: db_c.record(**_kw(recorded_at=ts)),
                         ("2026-02-30T00:00:00Z", "2026-13-01T00:00:00Z", "2026-01-01T25:00:00Z"))


class TestAutotuneDBCLI(unittest.TestCase):
    def _run(self, *args):
        return run_py_mod("tools.sandrune.evolve.autotune_db", *args, timeout=120)

    def _qargs(self, db_p, **ov):
        q = _q(**ov)
        return ["--db", db_p, *[a for f in ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type") for a in (f"--{f.replace('_', '-')}", q[f])],
                *[a for f in ("m", "n", "k") for a in (f"--{f}", str(q[f]))]]

    def test_cli_record_lookup_export_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_p, miss_p = str(Path(tmp) / "db.json"), str(Path(tmp) / "miss.json")
            r1 = self._run("db-record", "--config", json.dumps(BASE_CFG), "--baseline-us", "1000", "--candidate-us", "900",
                           "--verdict", "WIN", "--receipt-sha256", SHA, "--commit", COMMIT, "--recorded-at", STAMP, *self._qargs(db_p))
            r2 = self._run("db-record", "--config", json.dumps({"tile_bm": 256}), "--baseline-us", "1000", "--candidate-us", "999",
                           "--receipt-sha256", SHA, "--commit", COMMIT, *self._qargs(db_p))
            lu, ln = self._run("db-lookup", *self._qargs(db_p)), self._run("db-lookup", "--allow-nearest", *self._qargs(db_p, m=4099))
            ex = self._run("db-export", *self._qargs(db_p))
            exj = json.loads(ex.stdout)
            self.assertEqual((r1.returncode, json.loads(r1.stdout)["action"], r2.returncode, json.loads(r2.stdout)["action"],
                              lu.returncode, json.loads(lu.stdout)["match"], ln.returncode, json.loads(ln.stdout)["match"],
                              ex.returncode, exj["status"], exj["env_overrides"], list(exj["env_overrides"].keys())),
                             (0, "created", 0, "kept", 0, "exact", 0, "nearest", 0, "hit", {"GGML_VK_Q1_0_MM_MIN_N": "2048"}, ["GGML_VK_Q1_0_MM_MIN_N"]))

            lm, em = self._run("db-lookup", *self._qargs(miss_p)), self._run("db-export", *self._qargs(miss_p))
            self.assertEqual((lm.returncode, json.loads(lm.stdout)["status"], em.returncode, json.loads(em.stdout)["env_overrides"]), (1, "miss", 1, {}))
            for bad in (("--baseline-us", "1000", "--verdict", "NOISE"), ("--baseline-us", "nan")):
                rb = self._run("db-record", "--config", json.dumps({"tile_bm": 128}), "--candidate-us", "900",
                               "--receipt-sha256", SHA, "--commit", COMMIT, *bad, *self._qargs(miss_p))
                self.assertTrue(rb.returncode == 2 and "ERROR" in rb.stderr)
            self.assertFalse(Path(miss_p).exists())


if __name__ == "__main__":
    unittest.main()
