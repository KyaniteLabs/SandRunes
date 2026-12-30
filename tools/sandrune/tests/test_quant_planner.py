#!/usr/bin/env python3
"""Deterministic unit tests for the QT-01 automatic mixed-precision quant planner."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import quant_planner as qp  # noqa: E402
import roofline_ceiling as rc  # noqa: E402

LADDER, BPW = qp.CANDIDATE_DTYPES, qp.DTYPE_BPW


def _dense_spec(*, n_layers: int = 4, n_embd: int = 512, n_ffn: int = 1376, vocab: int = 4096, dtype: str = "f16") -> dict:
    tensors = [
        {"name": "token_embd.weight", "shape": [n_embd, vocab], "dtype": dtype},
        {"name": "output.weight", "shape": [n_embd, vocab], "dtype": dtype},
    ]
    for i in range(n_layers):
        p = f"blk.{i}."
        tensors += [
            {"name": p + "attn_norm.weight", "shape": [n_embd], "dtype": dtype},
            *({"name": p + f"attn_{a}.weight", "shape": [n_embd, n_embd], "dtype": dtype} for a in "qkvo"),
            {"name": p + "attn_output_norm.weight", "shape": [n_embd], "dtype": dtype},
            {"name": p + "ffn_norm.weight", "shape": [n_embd], "dtype": dtype},
            {"name": p + "ffn_gate.weight", "shape": [n_embd, n_ffn], "dtype": dtype},
            {"name": p + "ffn_up.weight", "shape": [n_embd, n_ffn], "dtype": dtype},
            {"name": p + "ffn_down.weight", "shape": [n_ffn, n_embd], "dtype": dtype},
        ]
    return {"schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "default", "tensors": tensors}


def _moe_spec() -> dict:
    return {
        "schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "default",
        "model": {"id": "moe-test", "active_params_b": 0.002, "n_kv_heads": 4, "head_dim": 64},
        "tensors": [
            {"name": "token_embd.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "output.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "blk.0.attn_norm.weight", "shape": [512], "dtype": "f16"},
            *({"name": f"blk.0.attn_{a}.weight", "shape": [512, 512], "dtype": "f16"} for a in "qkvo"),
            {"name": "blk.0.ffn_gate_inp.weight", "shape": [512, 8], "dtype": "f16"},
            {"name": "blk.0.ffn_gate_exps.weight", "shape": [1376, 512, 8], "dtype": "f16"},
            {"name": "blk.0.ffn_down_exps.weight", "shape": [512, 1376, 8], "dtype": "f16"},
            {"name": "blk.0.ssm_conv1d.weight", "shape": [512, 512], "dtype": "f16"},
        ],
    }


def _sensitive_spec() -> dict:
    return {
        "schema": qp.QUANT_PLANNER_SCHEMA,
        "tensors": [
            {"name": "token_embd.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "output.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "blk.0.ffn_gate.weight", "shape": [512, 1376], "dtype": "f16"},
            {"name": "blk.1.ffn_gate.weight", "shape": [512, 1376], "dtype": "f16"},
            {"name": "blk.0.attn_q.weight", "shape": [512, 512], "dtype": "f16"},
            {"name": "blk.0.attn_v.weight", "shape": [512, 512], "dtype": "f16"},
        ],
        "sensitivity": {"format": "kld", "entries": {
            "blk.0.ffn_gate.weight": 3.0, "blk.1.ffn_gate.weight": 0.05,
            "token_embd.weight": 1.0, "output.weight": 1.0, "blk.0.attn_q.weight": 1.0, "blk.0.attn_v.weight": 1.0,
        }},
    }


def _floor_gib(spec: dict) -> float:
    total = 0
    for t in spec["tensors"]:
        floor = qp.CLASS_FLOOR[qp.classify_tensor(t["name"])]
        if BPW[floor] > BPW[t["dtype"]]:
            floor = t["dtype"]
        total += qp.dtype_nbytes(math.prod(t["shape"]), floor)
    return total / qp.GIB


def _chosen(receipt: dict) -> dict[str, str]:
    return {r["name"]: r["to"] for r in receipt["tensors"]}


class TestQuantPlannerCore(unittest.TestCase):
    def test_classify_tensor_names_and_floors(self) -> None:
        cases = {
            "token_embd.weight": "token_embd", "output.weight": "output", "lm_head.weight": "output",
            "output_norm.weight": "norm", "blk.0.attn_norm.weight": "norm", "blk.0.attn_q_norm.weight": "norm",
            "blk.0.attn_k_norm.weight": "norm", "blk.0.ffn_norm.weight": "norm",
            "blk.0.attn_q.weight": "attn_q", "blk.0.attn_k.weight": "attn_k", "blk.0.attn_v.weight": "attn_v",
            "blk.0.attn_o.weight": "attn_o", "blk.0.ffn_gate_inp.weight": "router",
            "blk.0.ffn_gate.weight": "ffn", "blk.0.ffn_up.3.weight": "ffn", "blk.0.ffn_down.weight": "ffn",
            "blk.0.ffn_gate_up_exps.weight": "ffn", "blk.0.ffn_down_exps.weight": "ffn",
            "blk.0.ssm_conv1d.weight": "other", "v.blocks.0.attn_q.weight": "attn_q",
        }
        for name, cls in cases.items():
            with self.subTest(name=name):
                self.assertEqual(qp.classify_tensor(name), cls)
        self.assertEqual(set(qp.CLASS_FLOOR), set(qp.CLASS_PRIOR))
        self.assertTrue(all(f in LADDER for f in qp.CLASS_FLOOR.values()))
        self.assertEqual((qp.CLASS_FLOOR["norm"], qp.CLASS_FLOOR["ffn"]), ("f16", LADDER[0]))

    def test_budget_determinism_bpw_and_infeasible(self) -> None:
        spec = _dense_spec()
        r1, r2 = qp.plan_quant(spec, max_model_gib=0.011), qp.plan_quant(spec, max_model_gib=0.011)
        self.assertEqual((r1, r1["schema"], r1["plan"]["within_budget"], r1["solver"]["deterministic"]), (r2, qp.QUANT_PLANNER_SCHEMA, True, True))
        self.assertTrue(r1["plan"]["total_bytes"] <= 0.011 * qp.GIB and r1["plan"]["total_bytes"] == sum(t["bytes_after"] for t in r1["tensors"]) and r1["solver"]["upgrade_steps"] > 0)
        self.assertAlmostEqual(r1["plan"]["estimated_kld"], sum(t["estimated_kld"] for t in r1["tensors"]), places=6)
        bpw_only = qp.plan_quant(spec, target_bpw=5.0)
        self.assertTrue(bpw_only["plan"]["effective_bpw"] <= 5.0 and bpw_only["budget"]["max_model_gib"] is None)
        self.assertEqual(qp.plan_quant(spec, target_bpw=5.0, max_model_gib=0.02)["plan"], bpw_only["plan"])
        tight = qp.plan_quant(spec, target_bpw=9.0, max_model_gib=0.011)
        self.assertTrue(tight["plan"]["total_bytes"] <= 0.011 * qp.GIB and tight["plan"]["effective_bpw"] <= 9.0)
        spec["budget"] = {"max_model_gib": 0.011}
        fs = qp.plan_quant(spec)
        self.assertEqual((fs["plan"], fs["budget"]["budget_bytes"]), (tight["plan"], int(0.011 * qp.GIB)))
        fg = _floor_gib(spec)
        for bad in (fg * 0.5, fg - 1e-9):
            with self.assertRaises(qp.QuantPlanError) as ctx:
                qp.plan_quant(spec, max_model_gib=bad)
            self.assertEqual(ctx.exception.code, "INFEASIBLE_BUDGET")
            if bad == fg * 0.5:
                self.assertTrue("minimum-floor plan" in str(ctx.exception) and "token_embd>=q6_k" in str(ctx.exception))
        at_floor = qp.plan_quant(spec, max_model_gib=fg + 1e-7)
        self.assertTrue(at_floor["solver"]["upgrade_steps"] == 0 and all(r["to"] == r["floor"] for r in at_floor["tensors"]))

    def test_protection_floors_moe_ffn_and_source_caps(self) -> None:
        spec = _dense_spec()
        for gib in (0.009, 0.011, 0.014):
            ch = _chosen(qp.plan_quant(spec, max_model_gib=gib))
            self.assertTrue(BPW[ch["token_embd.weight"]] >= BPW["q6_k"] and BPW[ch["output.weight"]] >= BPW["q6_k"])
        spec_lm = _dense_spec()
        spec_lm["tensors"][1]["name"] = "lm_head.weight"
        self.assertGreaterEqual(BPW[_chosen(qp.plan_quant(spec_lm, max_model_gib=0.009))["lm_head.weight"]], BPW["q6_k"])
        ch9 = _chosen(qp.plan_quant(spec, max_model_gib=0.009))
        for name, dtype in ch9.items():
            if re.search(r"\.attn_[qkvo]\.weight$", name):
                self.assertGreaterEqual(BPW[dtype], BPW["q6_k" if name.split(".")[2][5] == "v" else "q5_k"], name)
        spec_f32 = _dense_spec(dtype="f32")
        for gib in (0.012, 0.02):
            self.assertTrue(all(d == "f16" for n, d in _chosen(qp.plan_quant(spec_f32, max_model_gib=gib)).items() if n.endswith("norm.weight")))
        rn = [r for r in qp.plan_quant(spec_f32, max_model_gib=0.012)["tensors"] if r["class"] == "norm"]
        self.assertTrue(all(r["to"] == "f16" and r["bytes_after"] == r["n_params"] * 2 for r in rn))

        moe = _moe_spec()
        chm = _chosen(qp.plan_quant(moe, max_model_gib=_floor_gib(moe) + 1e-7))
        self.assertTrue(BPW[chm["blk.0.ffn_gate_inp.weight"]] >= BPW["q8_0"] and chm["blk.0.ffn_gate_exps.weight"] == "iq2_xs" and chm["blk.0.ffn_down_exps.weight"] == "iq2_xs" and BPW[chm["blk.0.ssm_conv1d.weight"]] >= BPW["q8_0"])
        for gib in (0.008, 0.012):
            chm = _chosen(qp.plan_quant(moe, max_model_gib=gib))
            self.assertTrue(BPW[chm["blk.0.ffn_gate_inp.weight"]] >= BPW["q8_0"] and BPW[chm["blk.0.ffn_gate_exps.weight"]] <= BPW["q6_k"])

        rec = qp.plan_quant(spec, max_model_gib=0.011)
        saved: dict[str, int] = {}
        for r in rec["tensors"]:
            saved[r["class"]] = saved.get(r["class"], 0) + r["bytes_before"] - r["bytes_after"]
        self.assertTrue(0.5 < saved["ffn"] / sum(saved.values()) < 1.0)
        mean_bpw = {c: sum(r["bytes_after"] * 8.0 for r in rec["tensors"] if r["class"] == c) / sum(r["n_params"] for r in rec["tensors"] if r["class"] == c) for c in {r["class"] for r in rec["tensors"] if r["class"] != "norm"}}
        self.assertEqual(min(mean_bpw, key=mean_bpw.get), "ffn")
        self.assertTrue(all(BPW[r["to"]] <= BPW["q5_k"] for r in rec["tensors"] if r["class"] == "ffn"))
        self.assertTrue(all(BPW[r["to"]] >= BPW["q5_k"] for r in rec["tensors"] if r["class"] in ("attn_q", "attn_v")))

        cap = _dense_spec()
        for t in cap["tensors"]:
            if t["name"] in {"blk.0.attn_v.weight": "q4_0", "blk.0.ffn_up.weight": "iq4_xs", "blk.0.ffn_gate.weight": "q4_k"}:
                t["dtype"] = {"blk.0.attn_v.weight": "q4_0", "blk.0.ffn_up.weight": "iq4_xs", "blk.0.ffn_gate.weight": "q4_k"}[t["name"]]
        rows = {r["name"]: r for r in qp.plan_quant(cap, max_model_gib=0.03)["tensors"]}
        self.assertEqual((rows["blk.0.attn_v.weight"]["to"], rows["blk.0.attn_v.weight"]["source_below_floor"], rows["blk.1.attn_v.weight"]["source_below_floor"]), ("q4_k", True, False))
        self.assertTrue(BPW[rows["blk.0.ffn_up.weight"]["to"]] <= BPW["iq4_xs"] and BPW[rows["blk.0.ffn_gate.weight"]["to"]] <= BPW["q4_k"] and BPW[rows["blk.1.attn_v.weight"]["to"]] >= BPW["q6_k"])

    def test_sensitivity_imatrix_and_pareto(self) -> None:
        spec = _sensitive_spec()
        for gib in (0.0042, 0.0044, 0.0046):
            ch = _chosen(qp.plan_quant(spec, max_model_gib=gib))
            self.assertTrue(BPW[ch["blk.0.ffn_gate.weight"]] > BPW[ch["blk.1.ffn_gate.weight"]] and BPW[ch["blk.1.ffn_gate.weight"]] <= BPW["q3_k"])
        r = qp.plan_quant(spec, max_model_gib=0.0044)
        self.assertEqual((r["sensitivity_source"], r["tensors"][2]["sensitivity"], r["tensors"][3]["sensitivity"]), ("table:kld", 3.0, 0.05))
        entries = spec["sensitivity"]["entries"]
        im = _sensitive_spec()
        im["sensitivity"] = {"format": "imatrix", "entries": [{"name": k, "counts": [v, v * 3.0]} for k, v in entries.items()]}
        ri = qp.plan_quant(im, max_model_gib=0.0044)
        rows = {row["name"]: row for row in ri["tensors"]}
        self.assertEqual((ri["sensitivity_source"], rows["blk.0.ffn_gate.weight"]["sensitivity"], rows["blk.1.ffn_gate.weight"]["sensitivity"]), ("table:imatrix", 6.0, 0.1))
        inline = _sensitive_spec()
        del inline["sensitivity"]
        for t in inline["tensors"]:
            t["sensitivity"] = entries[t["name"]]
        self.assertEqual(_chosen(qp.plan_quant(inline, max_model_gib=0.0044)), _chosen(r))
        for probe in (0.0042, 0.0044, 0.0046, 0.0048):
            uni = qp.plan_quant(spec, max_model_gib=probe)["pareto"]["uniform_baseline"]
            self.assertTrue(uni["fits_budget"] and uni["dtype"] in ("q3_k", "q4_k", "q5_k", "q6_k") and uni["estimated_kld"] <= qp.KLD_PRIOR[uni["dtype"]])
            rcp = qp.plan_quant(spec, max_model_gib=uni["total_bytes"] / qp.GIB)
            self.assertTrue(rcp["plan"]["total_bytes"] <= uni["total_bytes"] and rcp["plan"]["estimated_kld"] < uni["estimated_kld"] and rcp["pareto"]["dominates_uniform"] and rcp["pareto"]["kld_reduction_vs_uniform_pct"] > 5.0)
        drec = qp.plan_quant(_dense_spec(), max_model_gib=0.011)
        self.assertTrue(drec["pareto"]["uniform_baseline"]["fits_budget"] and drec["pareto"]["uniform_baseline"]["total_bytes"] <= 0.011 * qp.GIB and drec["plan"]["estimated_kld"] <= drec["pareto"]["uniform_baseline"]["estimated_kld"])
        huge = qp.plan_quant(_dense_spec(), max_model_gib=1.0)
        self.assertEqual((huge["pareto"]["uniform_baseline"]["dtype"], huge["plan"]["estimated_kld"], huge["pareto"]["dominates_uniform"]), ("f16", 0.0, False))

    def test_flags_coalescer_iq2_and_argv(self) -> None:
        spec = _dense_spec()
        spec["tensors"][5]["dtype"] = "q4_0"
        rec = qp.plan_quant(spec, max_model_gib=0.010)
        flags = rec["tensor_types"]
        self.assertTrue(1 < len(flags) < len(rec["tensors"]))
        seen: dict[str, str] = {}
        for f in flags:
            self.assertRegex(f["flag"], r"^(\^.*\$)=([a-z0-9_]+)$")
            self.assertTrue(f["flag"] == f"{f['regex']}={f['dtype']}" and f["dtype"] in LADDER)
            pat = re.compile(f["regex"])
            self.assertEqual(f["bytes"], sum(qp.dtype_nbytes(t["n_params"], f["dtype"]) for t in rec["tensors"] if t["name"] in f["tensors"]))
            for name in f["tensors"]:
                self.assertTrue(pat.fullmatch(name) and name not in seen)
                seen[name] = f["dtype"]
        self.assertEqual((set(seen), sum(f["bytes"] for f in flags)), ({t["name"] for t in rec["tensors"]}, rec["plan"]["total_bytes"]))
        self.assertTrue(all(seen[r["name"]] == r["to"] for r in rec["tensors"]))
        for f in flags:
            self.assertEqual(sorted(n for n in seen if re.fullmatch(f["regex"], n)), sorted(f["tensors"]))
        for left, right in (("blk.0.x1.weight", "blk.0.x-y.weight"), ("blk.0.a-b.weight", "blk.0.a.b.weight")):
            fl = qp.plan_quant({"schema": qp.QUANT_PLANNER_SCHEMA, "device": None, "tensors": [{"name": left, "shape": [256, 256], "dtype": "f16"}, {"name": right, "shape": [256, 256], "dtype": "f16"}]}, max_model_gib=0.01)["tensor_types"]
            pat = re.compile(fl[0]["regex"])
            self.assertTrue(len(fl) == 1 and pat.fullmatch(left) and pat.fullmatch(right) and not pat.fullmatch("blk.0.other.weight") and sorted(fl[0]["tensors"]) == sorted([left, right]))
        iq = _dense_spec(n_layers=1)
        for t in iq["tensors"]:
            if t["name"] == "blk.0.ffn_gate.weight":
                t["dtype"] = "iq2_xxs"
        riq = qp.plan_quant(iq, max_model_gib=0.05)
        g = {r["name"]: r for r in riq["tensors"]}["blk.0.ffn_gate.weight"]
        self.assertEqual((g["from"], g["to"], g["source_below_floor"], g["bytes_after"]), ("iq2_xxs", "iq2_xxs", True, qp.dtype_nbytes(g["n_params"], "iq2_xxs")))
        mf = [f for f in riq["tensor_types"] if "blk.0.ffn_gate.weight" in f["tensors"]]
        self.assertTrue(len(mf) == 1 and mf[0]["dtype"] == "iq2_xxs" and re.compile(mf[0]["regex"]).fullmatch("blk.0.ffn_gate.weight"))
        argv = qp.plan_quant(_dense_spec(), max_model_gib=0.010)["quantize_argv"]
        self.assertEqual((argv[0], argv[-3:]), ("llama-quantize", ["<input.gguf>", "<output.gguf>", "q4_k"]))
        self.assertTrue("--token-embedding-type" in argv and "--output-tensor-type" in argv)
        self.assertIn(argv[-1], max(qp.plan_quant(_dense_spec(), max_model_gib=0.010)["classes"], key=lambda c: c["n_params"])["dtypes"])

    def test_quality_gate_roof_and_gguf_import(self) -> None:
        spec = _dense_spec()
        rec = qp.plan_quant(spec, max_model_gib=0.010)
        gate = rec["quality_gate"]
        self.assertEqual((gate["kld_gate"]["verdict"], gate["kld_gate"]["kld_max"], gate["registry"]["verdict"], gate["registry"]["missing"], gate["registry"]["registry_version"]),
                         ("PASS", rc.QUALITY_GATE_REGISTRY["default"].kld_max, "FAIL_MISSING_METRIC", ["ppl_delta_pct", "niah"], rc.QUALITY_GATE_REGISTRY_VERSION))
        self.assertLessEqual(gate["kld_gate"]["estimated_kld"], gate["kld_gate"]["kld_max"])
        fg = _floor_gib(spec)
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(spec, max_model_gib=fg + 1e-7, quality_track="muse_glimmer")
        self.assertTrue(ctx.exception.code == "QUALITY_TRACK_INFEASIBLE" and "muse_glimmer" in str(ctx.exception))
        self.assertEqual(qp.plan_quant(spec, max_model_gib=fg + 1e-7, quality_track="default")["quality_track"], "default")
        spec_t = _dense_spec()
        spec_t["quality_track"] = "qwen3_4b"
        self.assertEqual(qp.plan_quant(spec_t, max_model_gib=0.011)["quality_track"], "qwen3_4b")
        roof = rec["roof"]
        self.assertTrue(roof["device"] == "m1pro_hk_0x6f" and roof["plan_track"] == "kld_gated" and roof["plan_decode_tps"] > roof["baseline_decode_tps"] and roof["speedup"] > 1.0)
        self.assertAlmostEqual(roof["delta_tps"], round(roof["plan_decode_tps"] - roof["baseline_decode_tps"], 3), places=3)
        self.assertEqual((rec["model"]["n_layers"], rec["model"]["n_embd"], rec["model"]["vocab"]), (4, 512, 4096))
        self.assertEqual(qp.plan_quant(spec, max_model_gib=0.010, device="rtx2060_maxq")["roof"]["device"], "rtx2060_maxq")
        spec_no = _dense_spec()
        spec_no["device"] = None
        self.assertEqual((qp.plan_quant(spec_no, max_model_gib=0.010)["roof"], qp.plan_quant(spec_no, max_model_gib=0.010)["model"]), (None, None))
        moe = _moe_spec()
        del moe["model"]
        with self.assertRaises(qp.QuantPlanError) as cm:
            qp.plan_quant(moe, max_model_gib=0.01)
        self.assertTrue(cm.exception.code == "INVALID_SPEC" and "active_params_b" in str(cm.exception))
        moe["device"] = None
        self.assertIsNone(qp.plan_quant(moe, max_model_gib=0.01)["roof"])
        with self.assertRaises(qp.QuantPlanError) as cr:
            qp.plan_quant(spec, max_model_gib=0.01, device="not_a_device")
        self.assertEqual(cr.exception.code, "ROOF_ERROR")

        entries = [
            ("token_embd.weight", [512, 4096], 1, 0), ("output.weight", [512, 4096], 1, 0),
            ("blk.0.attn_norm.weight", [512], 1, 0), ("blk.0.attn_q.weight", [512, 512], 1, 0),
            ("blk.0.attn_v.weight", [512, 512], 2, 0), ("blk.0.ffn_gate.weight", [512, 1376], 1, 0),
            ("blk.0.ffn_up.weight", [512, 1376], 1, 0), ("blk.0.ffn_down.weight", [1376, 512], 1, 0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = _ts.write_synthetic_gguf(Path(tmp) / "model.gguf", metadata={"general.architecture": "llama"}, tensors=entries)
            gspec = qp.spec_from_gguf(path, model={"n_kv_heads": 4, "head_dim": 64})
            self.assertEqual((gspec["schema"], gspec["model"]["arch"], [t["dtype"] for t in gspec["tensors"]]),
                             (qp.QUANT_PLANNER_SCHEMA, "llama", ["f16", "f16", "f16", "f16", "q4_0", "f16", "f16", "f16"]))
            gr = qp.plan_quant(gspec, max_model_gib=0.0045)
            self.assertTrue(gr["plan"]["within_budget"] and gr["model"]["arch"] == "llama" and gr["model"]["n_kv_heads"] == 4)
            with self.assertRaises(qp.QuantPlanError) as cx:
                qp.spec_from_gguf(Path(tmp) / "missing.gguf")
            self.assertEqual(cx.exception.code, "INVALID_SPEC")


class TestQuantPlannerRejectionAndCli(unittest.TestCase):
    def _reject(self, spec: object, **kwargs: object) -> None:
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(spec, **kwargs)  # type: ignore[arg-type]
        self.assertTrue(ctx.exception.code == "INVALID_SPEC" and ctx.exception.message.strip(), str(ctx.exception))

    def test_malformed_specs_and_sensitivity_tables_rejected(self) -> None:
        good = _dense_spec(n_layers=1)

        def mut(**ch: object) -> dict:
            return {**json.loads(json.dumps(good)), **ch}

        for sp, kw in (
            (mut(), {}), (mut(schema="sandrune.quant_planner_qt01.v2"), {}), (mut(extra_key=1), {}),
            (mut(tensors=[]), {}), (mut(tensors={"name": "x"}), {}), (mut(tensors=["x"]), {}),
            (mut(quality_track="nope"), {}), (mut(quality_track=["unhashable"]), {}), (mut(device=7), {}),
            (mut(model={"quant_gib": 1.0}), {}), (mut(model={"act_mb_per_token": math.nan}), {"max_model_gib": 0.05}),
            (mut(model={"n_kv_heads": 0}), {"max_model_gib": 0.05}), (mut(model={"head_dim": 0}), {"max_model_gib": 0.05}),
            (mut(model={"full_attn_frac": 0.0}), {"max_model_gib": 0.05}),
            ({"schema": qp.QUANT_PLANNER_SCHEMA, "tensors": [{"name": "blk.0.attn_norm.weight", "shape": [512], "dtype": "f16"}]}, {"max_model_gib": 0.01}),
            (mut(budget={}), {}), (mut(budget={"max_model_gib": 0}), {}), (mut(budget={"max_model_gib": -1.0}), {}),
            (mut(budget={"max_model_gib": math.nan}), {}), (mut(budget={"max_model_gib": math.inf}), {}),
            (mut(budget={"max_model_gib": "4.0"}), {}), (mut(budget={"max_model_gib": True}), {}),
            (mut(budget={"target_bpw": math.nan}), {}), (mut(budget={"max_gib": 4.0}), {}),
            ("not a dict", {}), (good, {"max_model_gib": math.nan}), (good, {"max_model_gib": 0.0}),
            (good, {"max_model_gib": True}), (good, {"target_bpw": -3.0}), (good, {"quality_track": "unknown-track"}),
        ):
            self._reject(sp, **kw)
        for patch in (
            {"sensitivity": math.nan}, {"sensitivity": math.inf}, {"sensitivity": -0.1}, {"sensitivity": "0.5"}, {"sensitivity": True},
            {"n_params": -5}, {"n_params": 0}, {"n_params": 512.0}, {"n_params": True}, {"n_params": 7},
            {"shape": []}, {"shape": [0, 4]}, {"shape": [-512, 4096]}, {"shape": [512.0, 4096]}, {"shape": "512x4096"},
            {"dtype": "q4_k_m"}, {"dtype": "F16"}, {"dtype": None}, {"dtype": 1},
            {"name": ""}, {"name": "has space.weight"}, {"name": "blk.0.attn_q(weight)"}, {"name": 3}, {"unknown": 1},
        ):
            s = json.loads(json.dumps(good))
            s["tensors"][0].update(patch)
            self._reject(s)
        no_sh = json.loads(json.dumps(good))
        del no_sh["tensors"][0]["shape"]
        dup = json.loads(json.dumps(good))
        dup["tensors"].append(dict(dup["tensors"][0]))
        self._reject(no_sh)
        self._reject(dup)

        ss = _sensitive_spec()
        names = [t["name"] for t in ss["tensors"]]
        entries = dict(ss["sensitivity"]["entries"])
        for patch in (
            {"format": "guess"}, {"entries": [1, 2, 3]}, {"entries": {"ghost.weight": 1.0}},
            {"entries": {k: v for k, v in entries.items() if k != names[2]}},
            {"entries": {n: 0.0 for n in names}}, {"entries": {n: -1.0 for n in names}},
            {"entries": {**entries, names[2]: math.nan}},
            {"entries": [{"name": names[0], "counts": []}]},
            {"entries": [{"name": names[0], "counts": [1.0, -1.0]}]},
            {"entries": [{"name": names[0], "counts": [1.0], "extra": 1}]},
            {"entries": [{"name": names[0], "counts": [1.0]}, {"name": names[0], "counts": [2.0]}]},
        ):
            out = json.loads(json.dumps(ss))
            out["sensitivity"].update(patch)
            self._reject(out)
        both = json.loads(json.dumps(ss))
        both["tensors"][2]["sensitivity"] = 1.0
        self._reject(both)

    def test_cli_roundtrip_human_and_fail_closed(self) -> None:
        def _run(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, "-m", "tools.sandrune.quant_planner", *args], cwd=str(_ts.REPO_ROOT), capture_output=True, text=True, check=False, timeout=120)

        spec = {**_dense_spec(), "budget": {"target_bpw": 5.0}}
        exp = qp.plan_quant(spec, max_model_gib=0.012)
        with tempfile.TemporaryDirectory() as tmp:
            sp, sp_nb, op = Path(tmp) / "spec.json", Path(tmp) / "nobudget.json", Path(tmp) / "receipt.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            sp_nb.write_text(json.dumps(_dense_spec()), encoding="utf-8")
            r = _run("--spec", str(sp), "--max-gib", "0.012", "--json", "--out", str(op))
            self.assertTrue(r.returncode == 0 and json.loads(r.stdout) == exp and json.loads(op.read_text()) == exp, r.stderr)
            rh = _run("--spec", str(sp), "--max-gib", "0.010")
            self.assertTrue(rh.returncode == 0 and all(s in rh.stdout for s in ("llama-quantize", "--tensor-type '^", "est KLD", "decode roof")) and not rh.stdout.startswith("{"), rh.stderr)
            for args, code, check_ok in (
                (("--spec", str(sp), "--max-gib", "0.00001", "--json"), "INFEASIBLE_BUDGET", True),
                (("--spec", str(sp_nb), "--json"), "INVALID_SPEC", False),
                (("--spec", str(sp), "--max-gib", "0.01", "--json", "--out", str(sp / "x.json")), "INVALID_SPEC", False),
            ):
                rr = _run(*args)
                pl = json.loads(rr.stdout)
                self.assertEqual((rr.returncode, pl["error"]["code"]), (1, code))
                if check_ok:
                    self.assertEqual((pl["schema"], pl["ok"]), (qp.QUANT_PLANNER_SCHEMA, False))
            rt = _run("--spec", str(sp), "--max-gib", "0.00001")
            self.assertTrue(rt.returncode == 1 and "ERROR [INFEASIBLE_BUDGET]" in rt.stderr and rt.stdout == "")
            for name, text, code in (
                ("broken.json", "{not json", "INVALID_SPEC"),
                ("nan.json", json.dumps({**_dense_spec(n_layers=1), "model": {"act_mb_per_token": 0.0}}).replace("0.0", "NaN"), "INVALID_SPEC"),
            ):
                bp = Path(tmp) / name
                bp.write_text(text, encoding="utf-8")
                rb = _run("--spec", str(bp), "--max-gib", "0.01", "--json")
                self.assertEqual((rb.returncode, json.loads(rb.stdout)["error"]["code"]), (1, code))
            rm = _run("--spec", str(Path(tmp) / "nope.json"), "--max-gib", "0.01")
            self.assertTrue(rm.returncode == 1 and "ERROR [INVALID_SPEC]" in rm.stderr)


class TestSlimQTiedEmbeddingAdvisor(unittest.TestCase):
    def test_slimq_large_vocab_q6k_to_q4k_exact_savings(self) -> None:
        # Qwen3.5 / Qwen4 248,320 vocab, n_embd=2560, tied embeddings (Q6_K -> Q4_K)
        vocab, n_embd = 248_320, 2560
        expected_q6k = qp.dtype_nbytes(vocab * n_embd, "q6_k")
        expected_q4k = qp.dtype_nbytes(vocab * n_embd, "q4_k")
        expected_saved = expected_q6k - expected_q4k
        # 248320 * (2560 / 256) * (210 - 144) = 248320 * 10 * 66 = 163,891,200 B (~0.1526 GiB)
        self.assertEqual(expected_saved, 248_320 * 10 * (210 - 144))

        total_model_bytes = 4 * 1024 ** 3
        adv = qp.advise_slimq_tied_embedding(
            vocab_size=vocab,
            n_embd=n_embd,
            total_model_bytes=total_model_bytes,
            tied_embeddings=True,
            current_dtype="q6_k",
            target_dtype="q4_k",
            bw_gbs=200.0,
        )
        self.assertEqual(adv["schema"], qp.SLIMQ_ADVISORY_SCHEMA)
        self.assertTrue(adv["recommended"])
        self.assertTrue(adv["keep_tied"])
        self.assertFalse(adv["untie_embeddings"])
        self.assertTrue(adv["row_block_aligned"])
        self.assertEqual(adv["current_bytes"], expected_q6k)
        self.assertEqual(adv["target_bytes"], expected_q4k)
        self.assertEqual(adv["saved_bytes"], expected_saved)
        self.assertAlmostEqual(adv["saved_gib"], expected_saved / qp.GIB, places=6)
        self.assertAlmostEqual(adv["embd_reduction_pct"], 100.0 * (210 - 144) / 210, places=3)
        self.assertAlmostEqual(adv["gguf_reduction_pct"], 100.0 * expected_saved / total_model_bytes, places=4)
        self.assertEqual(adv["quantize_flags"], ["--token-embedding-type", "q4_k"])
        self.assertGreater(adv["bandwidth_impact"]["lm_head_ms_saved_per_tok"], 0.0)

        # Gemma 4 262,144 vocab, n_embd=3840
        g4 = qp.advise_slimq_tied_embedding(vocab_size=262_144, n_embd=3840, tied_embeddings=True)
        self.assertTrue(g4["recommended"])
        self.assertEqual(g4["saved_bytes"], 262_144 * (3840 // 256) * (210 - 144))

        # Below threshold (151,936 vocab) or untied -> not recommended
        small = qp.advise_slimq_tied_embedding(vocab_size=151_936, n_embd=2560, tied_embeddings=True)
        self.assertFalse(small["recommended"])
        self.assertEqual(small["reason"], "below_vocab_threshold")
        self.assertEqual(small["quantize_flags"], [])

        untied = qp.advise_slimq_tied_embedding(vocab_size=248_320, n_embd=2560, tied_embeddings=False)
        self.assertFalse(untied["recommended"])
        self.assertEqual(untied["reason"], "untied_embeddings")

    def test_plan_quant_attaches_slimq_advisory_for_tied_large_vocab(self) -> None:
        spec = {
            "schema": qp.QUANT_PLANNER_SCHEMA,
            "quality_track": "default",
            "device": "m1pro_hk_0x6f",
            "tensors": [
                {"name": "token_embd.weight", "shape": [512, 248_320], "dtype": "f16"},
                {"name": "blk.0.attn_norm.weight", "shape": [512], "dtype": "f16"},
                {"name": "blk.0.attn_q.weight", "shape": [512, 512], "dtype": "f16"},
                {"name": "blk.0.ffn_gate.weight", "shape": [512, 1376], "dtype": "f16"},
            ],
        }
        rec = qp.plan_quant(spec, max_model_gib=0.12)
        adv = rec["slimq_advisory"]
        self.assertIsNotNone(adv)
        self.assertTrue(adv["recommended"])
        self.assertTrue(adv["keep_tied"])
        self.assertIn("SLIM-Q tied-embd advisory", qp.format_plan(rec))

        # Untied or small-vocab plan leaves slimq_advisory as None
        self.assertIsNone(qp.plan_quant(_dense_spec(), max_model_gib=0.011)["slimq_advisory"])

    def test_slimq_advisory_fail_closed(self) -> None:
        for fn in (
            lambda: qp.advise_slimq_tied_embedding(vocab_size=0, n_embd=2560),
            lambda: qp.advise_slimq_tied_embedding(vocab_size=248_320, n_embd=2560, tied_embeddings=1),  # type: ignore[arg-type]
            lambda: qp.advise_slimq_tied_embedding(vocab_size=248_320, n_embd=2560, current_dtype="bogus"),
            lambda: qp.advise_slimq_tied_embedding(vocab_size=248_320, n_embd=2560, total_model_bytes=1024),
            lambda: qp.advise_slimq_tied_embedding(vocab_size=248_320, n_embd=2560, bw_gbs=math.nan),
        ):
            with self.assertRaises(qp.QuantPlanError) as ctx:
                fn()
            self.assertEqual(ctx.exception.code, "INVALID_SPEC")


if __name__ == "__main__":
    unittest.main()
