#!/usr/bin/env python3
"""Unit tests for SV-03 disaggregated prefill/decode planner (tools/sandrune/disagg_pd.py)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
from tools.sandrune import disagg_pd  # noqa: E402


def _pool(*, net_bw_gbps: float = 100.0, rtt_ms: float = 5.0, prefill_vram: int = 16 * 1024**3, decode_vram: int = 64 * 1024**3, kv_dtypes_supported: tuple[str, ...] = disagg_pd.DEFAULT_KV_DTYPES) -> list[disagg_pd.ComputeNode]:
    return [
        disagg_pd.ComputeNode("fast-prefill", 10_000.0, 40.0, prefill_vram, net_bw_gbps, rtt_ms, kv_dtypes_supported),
        disagg_pd.ComputeNode("fast-decode", 2_000.0, 120.0, decode_vram, net_bw_gbps, rtt_ms, kv_dtypes_supported),
    ]


class TestDisaggPD(unittest.TestCase):
    def test_schema_short_long_asymmetric_and_slow_link(self) -> None:
        self.assertEqual(disagg_pd.SCHEMA, "sandrune.disagg_pd_sv03.v1")
        self.assertEqual(disagg_pd.KV_COMPRESSION_RATIOS, {"f16": 1.0, "q8_0": 0.53125, "q4_0": 0.28125, "iq4_nl": 0.28125, "sph3": 0.1953125})

        rs = disagg_pd.plan_prefill_decode_split(_pool(rtt_ms=50.0), disagg_pd.PrefillDecodeRequest(10, 128, 65_536.0, "f16"), transfer_kv_dtype="q8_0")
        self.assertEqual((rs["mode"], rs["prefill_node"], rs["decode_node"], rs["kv_transfer_bytes"], rs["kv_transfer_ms"], rs["effective_bw_gbps"], rs["effective_rtt_ms"], rs["reason"]),
                         ("colocated", "fast-decode", "fast-decode", 0, 0.0, None, 0.0, "colocated_faster_or_equal"))
        self.assertTrue(rs["crossover_prompt_tokens"] is not None and rs["crossover_prompt_tokens"] > 10)

        rl = disagg_pd.plan_prefill_decode_split(_pool(), disagg_pd.PrefillDecodeRequest(16_384, 256, 65_536.0, "f16"), transfer_kv_dtype="q8_0")
        eb = math.ceil(16_384 * 65_536.0 * 0.53125)
        ex = 5.0 + eb / (100.0 * 125_000.0)
        et = (16_384 / 10_000.0) * 1000.0 + ex
        ed = (256 / 120.0) * 1000.0
        self.assertEqual((rl["mode"], rl["prefill_node"], rl["decode_node"], rl["reason"], rl["kv_transfer_bytes"], rl["effective_bw_gbps"], rl["effective_rtt_ms"]),
                         ("disaggregated", "fast-prefill", "fast-decode", "disaggregated_lower_total_ms", eb, 100.0, 5.0))
        for k, v in (("kv_transfer_ms", ex), ("ttft_ms", et), ("decode_ms", ed), ("total_ms", et + ed)):
            self.assertAlmostEqual(rl[k], v, places=9)
        self.assertTrue(rl["total_ms"] < rl["best_colocated"]["total_ms"] and rl["speedup_vs_colocated"] > 1.0)

        asym = [disagg_pd.ComputeNode("p", 10_000.0, 30.0, 32 * 1024**3, 100.0, 0.5), disagg_pd.ComputeNode("d", 1_000.0, 100.0, 64 * 1024**3, 10.0, 3.5)]
        ra = disagg_pd.plan_prefill_decode_split(asym, disagg_pd.PrefillDecodeRequest(8_192, 128, 32_768.0), transfer_kv_dtype="q4_0")
        self.assertEqual((ra["mode"], ra["effective_bw_gbps"], ra["effective_rtt_ms"]), ("disaggregated", 10.0, 3.5))
        self.assertAlmostEqual(ra["kv_transfer_ms"], 3.5 + math.ceil(8_192 * 32_768.0 * 0.28125) / (10.0 * 125_000.0), places=9)

        slow = disagg_pd.plan_prefill_decode_split(_pool(net_bw_gbps=0.1, rtt_ms=10.0), disagg_pd.PrefillDecodeRequest(32_768, 256, 65_536.0), transfer_kv_dtype="q8_0")
        self.assertEqual((slow["mode"], slow["prefill_node"], slow["decode_node"], slow["kv_transfer_bytes"], slow["crossover_prompt_tokens"]),
                         ("colocated", "fast-prefill", "fast-prefill", 0, None))

    def test_compressed_kv_crossover_single_mismatch_tie_and_vram(self) -> None:
        nodes = _pool(net_bw_gbps=1.0, rtt_ms=20.0)
        req = disagg_pd.PrefillDecodeRequest(8_192, 256, 65_536.0, "f16")
        rs = {dt: disagg_pd.plan_prefill_decode_split(nodes, req, transfer_kv_dtype=dt) for dt in ("f16", "q8_0", "iq4_nl", "sph3")}
        self.assertEqual([rs[dt]["mode"] for dt in ("f16", "q8_0", "iq4_nl", "sph3")], ["colocated", "disaggregated", "disaggregated", "disaggregated"])
        self.assertTrue(rs["sph3"]["total_ms"] < rs["iq4_nl"]["total_ms"] < rs["q8_0"]["total_ms"])
        self.assertTrue(rs["f16"]["crossover_prompt_tokens"] is None and rs["sph3"]["crossover_prompt_tokens"] < rs["iq4_nl"]["crossover_prompt_tokens"] < rs["q8_0"]["crossover_prompt_tokens"])

        pn = _pool(rtt_ms=50.0)
        cross = disagg_pd.plan_prefill_decode_split(pn, disagg_pd.PrefillDecodeRequest(16, 128, 65_536.0), transfer_kv_dtype="q8_0")["crossover_prompt_tokens"]
        self.assertTrue(cross is not None and cross > 1)
        self.assertEqual(disagg_pd.plan_prefill_decode_split(pn, disagg_pd.PrefillDecodeRequest(cross - 1, 128, 65_536.0), transfer_kv_dtype="q8_0")["mode"], "colocated")
        self.assertEqual(disagg_pd.plan_prefill_decode_split(pn, disagg_pd.PrefillDecodeRequest(cross, 128, 65_536.0), transfer_kv_dtype="q8_0")["mode"], "disaggregated")

        solo = disagg_pd.plan_prefill_decode_split([disagg_pd.ComputeNode("solo", 4_000.0, 60.0, 32 * 1024**3, 100.0, 0.0)], disagg_pd.PrefillDecodeRequest(4_096, 128, 32_768.0), transfer_kv_dtype="q8_0")
        self.assertEqual((solo["mode"], solo["prefill_node"], solo["decode_node"], solo["best_disaggregated"], solo["crossover_prompt_tokens"], solo["reason"]),
                         ("colocated", "solo", "solo", None, None, "colocated_no_feasible_disagg_pair"))

        mm = [disagg_pd.ComputeNode("p", 10_000.0, 40.0, 32 * 1024**3, 100.0, 0.1, ("f16", "q8_0")), disagg_pd.ComputeNode("d", 2_000.0, 120.0, 64 * 1024**3, 100.0, 0.1, ("f16",))]
        rm = disagg_pd.plan_prefill_decode_split(mm, disagg_pd.PrefillDecodeRequest(8_192, 128, 65_536.0, "f16"), transfer_kv_dtype="q8_0")
        self.assertEqual((rm["mode"], rm["best_disaggregated"], rm["reason"]), ("colocated", None, "colocated_no_feasible_disagg_pair"))

        dv = [disagg_pd.ComputeNode("p", 10_000.0, 40.0, 600_000, 100.0, 1.0), disagg_pd.ComputeNode("d", 2_000.0, 120.0, 1_000_000, 100.0, 1.0)]
        rd = disagg_pd.plan_prefill_decode_split(dv, disagg_pd.PrefillDecodeRequest(1_000, 500, 1_000.0, "f16"), transfer_kv_dtype="q8_0")
        self.assertEqual((rd["mode"], rd["best_colocated"], rd["speedup_vs_colocated"], rd["reason"]), ("disaggregated", None, None, "disaggregated_only_feasible"))
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split(_pool(prefill_vram=1024, decode_vram=1024), disagg_pd.PrefillDecodeRequest(4_096, 256, 65_536.0), transfer_kv_dtype="sph3")

        tie = [disagg_pd.ComputeNode("p", 1000.0 / 0.00575, 10.0, 10**9, 1.0, 0.0), disagg_pd.ComputeNode("d", 100_000.0, 100.0, 10**9, 1.0, 0.0)]
        rt = disagg_pd.plan_prefill_decode_split(tie, disagg_pd.PrefillDecodeRequest(1000, 100, 1000.0), transfer_kv_dtype="q8_0")
        self.assertEqual((rt["best_disaggregated"]["total_ms"], rt["mode"]), (rt["best_colocated"]["total_ms"], "colocated"))

    def test_validation_rejections(self) -> None:
        good_n, good_r = _pool()[0], disagg_pd.PrefillDecodeRequest(512, 64, 1024.0)
        CN, PDR = disagg_pd.ComputeNode, disagg_pd.PrefillDecodeRequest
        bad_nodes = (
            CN("n", True, 50.0, 10**9, 10.0, 1.0), CN("n", 100.0, False, 10**9, 10.0, 1.0), CN("n", 100.0, 50.0, True, 10.0, 1.0),
            CN("n", 100.0, 50.0, 10**9, True, 1.0), CN("n", 100.0, 50.0, 10**9, 10.0, False), CN("n", 100.0, 50.0, 10**400, 10.0, 1.0),
            CN("n", 0.0, 50.0, 10**9, 10.0, 0.0), CN("n", -1.0, 50.0, 10**9, 10.0, 0.0), CN("n", 100.0, 0.0, 10**9, 10.0, 0.0),
            CN("n", 100.0, 50.0, 0, 10.0, 0.0), CN("n", 100.0, 50.0, -100, 10.0, 0.0), CN("n", 100.0, 50.0, 10**9, 0.0, 0.0),
            CN("n", 100.0, 50.0, 10**9, -5.0, 0.0), CN("n", 100.0, 50.0, 10**9, 10.0, -0.1),
            CN("bad", 100.0, 50.0, 10**9, 10.0, 1.0, ("f16", "bogus")), CN("bad-str", 100.0, 50.0, 10**9, 10.0, 1.0, "f16"),  # type: ignore[arg-type]
            *(CN(bid, 100.0, 50.0, 10**9, 10.0, 1.0) for bid in ("", "   ", "node\n1", "node\x00x", "node\t1", "node\x7f", " lead", "trail ")),
        )
        for n in bad_nodes:
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([n], good_r)
        for b in (float("nan"), float("inf"), float("-inf"), 10**400):
            for n in (CN("n", b, 50.0, 10**9, 10.0, 1.0), CN("n", 100.0, 50.0, 10**9, b, 1.0), CN("n", 100.0, 50.0, 10**9, 10.0, b)):
                with self.assertRaises(ValueError):
                    disagg_pd.plan_prefill_decode_split([n], good_r)
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([good_n], PDR(512, 64, b))
        for br in (PDR(True, 64, 1024.0), PDR(512, False, 1024.0), PDR(512, 64, True), PDR(10**400, 64, 1024.0), PDR(0, 64, 1024.0), PDR(-10, 64, 1024.0), PDR(512, 0, 1024.0), PDR(512, -1, 1024.0), PDR(512, 64, 0.0), PDR(512, 64, -1.0), PDR(512, 64, 1024.0, "q2_k")):  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split([good_n], br)
        for args in (([], good_r), ([CN("s", 100.0, 50.0, 10**9, 10.0, 1.0), CN("s", 200.0, 80.0, 10**9, 10.0, 1.0)], good_r)):
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(*args)
        with self.assertRaises(ValueError):
            disagg_pd.plan_prefill_decode_split([good_n], good_r, transfer_kv_dtype="fp8")

    def test_parse_cli_and_ascii(self) -> None:
        base_n = '{"node_id":"p","prefill_tps":1000,"decode_tps":50,"free_vram_bytes":1000000000,"net_bw_gbps":10,"rtt_ms":1}'
        for bn in ("NaN", "Infinity", "-Infinity", "1e400", str(10**400)):
            with self.assertRaises(ValueError):
                disagg_pd.plan_prefill_decode_split(*disagg_pd.parse_spec_json_text(f'{{"nodes":[{base_n}],"request":{{"prompt_tokens":128,"expected_gen_tokens":32,"kv_bytes_per_token_f16":{bn}}}}}'))
        with self.assertRaises(ValueError):
            disagg_pd.parse_spec_json_text(f'{{"nodes":[{base_n}],"request":{{"prompt_tokens":128,"prompt_tokens":256,"expected_gen_tokens":32,"kv_bytes_per_token_f16":1024}}}}')
        spec = {
            "nodes": [
                {"node_id": "prefill-gpu", "prefill_tps": 10000.0, "decode_tps": 40.0, "free_vram_bytes": 16 * 1024**3, "net_bw_gbps": 100.0, "rtt_ms": 5.0, "kv_dtypes_supported": ["f16", "q8_0", "iq4_nl"]},
                {"node_id": "decode-node", "prefill_tps": 2000.0, "decode_tps": 120.0, "free_vram_bytes": 64 * 1024**3, "net_bw_gbps": 100.0, "rtt_ms": 5.0, "kv_dtypes_supported": ["f16", "q8_0", "iq4_nl"]},
            ],
            "request": {"prompt_tokens": 16384, "expected_gen_tokens": 256, "kv_bytes_per_token_f16": 65536.0, "preferred_kv_dtype": "f16"},
            "transfer_kv_dtype": "q8_0",
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            sp = td / "spec.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            oj, ej, ot = io.StringIO(), io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(oj), contextlib.redirect_stderr(ej):
                rc = disagg_pd.main(["--spec", str(sp), "--json"])
            parsed = json.loads(oj.getvalue(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad constant {c}")))
            self.assertEqual((rc, ej.getvalue(), parsed["schema"], parsed["mode"], parsed["prefill_node"], parsed["decode_node"]), (0, "", disagg_pd.SCHEMA, "disaggregated", "prefill-gpu", "decode-node"))
            with contextlib.redirect_stdout(ot):
                self.assertEqual(disagg_pd.main(["--spec", str(sp)]), 0)
            self.assertIn("mode=disaggregated", ot.getvalue())
            (td / "bad-utf8.json").write_bytes(b"\xff\xfe\x00")
            (td / "nan.json").write_text('{"nodes":[{"node_id":"a","prefill_tps":NaN,"decode_tps":10,"free_vram_bytes":1000,"net_bw_gbps":1,"rtt_ms":0}],"request":{"prompt_tokens":1,"expected_gen_tokens":1,"kv_bytes_per_token_f16":1}}', encoding="utf-8")
            (td / "huge.json").write_text('{"nodes":[{"node_id":"a","prefill_tps":' + str(10**400) + ',"decode_tps":10,"free_vram_bytes":1000,"net_bw_gbps":1,"rtt_ms":0}],"request":{"prompt_tokens":1,"expected_gen_tokens":1,"kv_bytes_per_token_f16":1}}', encoding="utf-8")
            for name in ("does-not-exist.json", "bad-utf8.json", "nan.json", "huge.json"):
                ob, eb = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(ob), contextlib.redirect_stderr(eb):
                    self.assertEqual(disagg_pd.main(["--spec", str(td / name), "--json"]), 2)
                self.assertTrue(eb.getvalue().startswith("ERROR:") and ob.getvalue() == "")
        for rel in ("disagg_pd.py", "tests/test_disagg_pd.py"):
            self.assertTrue(all(b < 128 for b in (Path(__file__).resolve().parents[1] / rel).read_bytes()), rel)


if __name__ == "__main__":
    unittest.main()
