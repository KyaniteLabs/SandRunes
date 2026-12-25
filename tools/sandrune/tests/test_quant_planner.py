#!/usr/bin/env python3
"""Deterministic unit tests for the QT-01 automatic mixed-precision quant planner."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import quant_planner as qp  # noqa: E402
import roofline_ceiling as rc  # noqa: E402

LADDER = qp.CANDIDATE_DTYPES
BPW = qp.DTYPE_BPW


def _dense_spec(
    *,
    n_layers: int = 4,
    n_embd: int = 512,
    n_ffn: int = 1376,
    vocab: int = 4096,
    dtype: str = "f16",
) -> dict:
    tensors = [
        {"name": "token_embd.weight", "shape": [n_embd, vocab], "dtype": dtype},
        {"name": "output.weight", "shape": [n_embd, vocab], "dtype": dtype},
    ]
    for layer in range(n_layers):
        p = f"blk.{layer}."
        tensors.append({"name": p + "attn_norm.weight", "shape": [n_embd], "dtype": dtype})
        for a in "qkvo":
            tensors.append({"name": p + f"attn_{a}.weight", "shape": [n_embd, n_embd], "dtype": dtype})
        tensors.append({"name": p + "attn_output_norm.weight", "shape": [n_embd], "dtype": dtype})
        tensors.append({"name": p + "ffn_norm.weight", "shape": [n_embd], "dtype": dtype})
        tensors.append({"name": p + "ffn_gate.weight", "shape": [n_embd, n_ffn], "dtype": dtype})
        tensors.append({"name": p + "ffn_up.weight", "shape": [n_embd, n_ffn], "dtype": dtype})
        tensors.append({"name": p + "ffn_down.weight", "shape": [n_ffn, n_embd], "dtype": dtype})
    return {"schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "default", "tensors": tensors}


def _moe_spec() -> dict:
    return {
        "schema": qp.QUANT_PLANNER_SCHEMA,
        "quality_track": "default",
        "model": {"id": "moe-test", "active_params_b": 0.002, "n_kv_heads": 4, "head_dim": 64},
        "tensors": [
            {"name": "token_embd.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "output.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "blk.0.attn_norm.weight", "shape": [512], "dtype": "f16"},
            {"name": "blk.0.attn_q.weight", "shape": [512, 512], "dtype": "f16"},
            {"name": "blk.0.attn_k.weight", "shape": [512, 512], "dtype": "f16"},
            {"name": "blk.0.attn_v.weight", "shape": [512, 512], "dtype": "f16"},
            {"name": "blk.0.attn_o.weight", "shape": [512, 512], "dtype": "f16"},
            {"name": "blk.0.ffn_gate_inp.weight", "shape": [512, 8], "dtype": "f16"},
            {"name": "blk.0.ffn_gate_exps.weight", "shape": [1376, 512, 8], "dtype": "f16"},
            {"name": "blk.0.ffn_down_exps.weight", "shape": [512, 1376, 8], "dtype": "f16"},
            {"name": "blk.0.ssm_conv1d.weight", "shape": [512, 512], "dtype": "f16"},
        ],
    }


def _floor_gib(spec: dict) -> float:
    """Exact byte size of the all-floor plan (never above the source dtype)."""
    total = 0
    for t in spec["tensors"]:
        cls = qp.classify_tensor(t["name"])
        floor = qp.CLASS_FLOOR[cls]
        if BPW[floor] > BPW[t["dtype"]]:
            floor = t["dtype"]
        total += qp.dtype_nbytes(math.prod(t["shape"]), floor)
    return total / qp.GIB


def _chosen(receipt: dict) -> dict[str, str]:
    return {row["name"]: row["to"] for row in receipt["tensors"]}


def _class_rows(receipt: dict, cls: str) -> list[dict]:
    return [row for row in receipt["tensors"] if row["class"] == cls]


def _sensitive_spec() -> dict:
    """Two same-shape FFN tensors with a 60x sensitivity gap plus small protected tensors."""
    spec = {
        "schema": qp.QUANT_PLANNER_SCHEMA,
        "tensors": [
            {"name": "token_embd.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "output.weight", "shape": [512, 4096], "dtype": "f16"},
            {"name": "blk.0.ffn_gate.weight", "shape": [512, 1376], "dtype": "f16"},
            {"name": "blk.1.ffn_gate.weight", "shape": [512, 1376], "dtype": "f16"},
            {"name": "blk.0.attn_q.weight", "shape": [512, 512], "dtype": "f16"},
            {"name": "blk.0.attn_v.weight", "shape": [512, 512], "dtype": "f16"},
        ],
        "sensitivity": {
            "format": "kld",
            "entries": {
                "blk.0.ffn_gate.weight": 3.0,
                "blk.1.ffn_gate.weight": 0.05,
                "token_embd.weight": 1.0,
                "output.weight": 1.0,
                "blk.0.attn_q.weight": 1.0,
                "blk.0.attn_v.weight": 1.0,
            },
        },
    }
    return spec


class TestQuantPlannerClassification(unittest.TestCase):
    def test_classify_tensor_names(self) -> None:
        cases = {
            "token_embd.weight": "token_embd",
            "output.weight": "output",
            "lm_head.weight": "output",
            "output_norm.weight": "norm",
            "blk.0.attn_norm.weight": "norm",
            "blk.0.attn_q_norm.weight": "norm",
            "blk.0.attn_k_norm.weight": "norm",
            "blk.0.ffn_norm.weight": "norm",
            "blk.0.attn_q.weight": "attn_q",
            "blk.0.attn_k.weight": "attn_k",
            "blk.0.attn_v.weight": "attn_v",
            "blk.0.attn_o.weight": "attn_o",
            "blk.0.ffn_gate_inp.weight": "router",
            "blk.0.ffn_gate.weight": "ffn",
            "blk.0.ffn_up.3.weight": "ffn",
            "blk.0.ffn_down.weight": "ffn",
            "blk.0.ffn_gate_up_exps.weight": "ffn",
            "blk.0.ffn_down_exps.weight": "ffn",
            "blk.0.ssm_conv1d.weight": "other",
            "v.blocks.0.attn_q.weight": "attn_q",
        }
        for name, cls in cases.items():
            with self.subTest(name=name):
                self.assertEqual(qp.classify_tensor(name), cls)

    def test_floors_are_total_over_classes(self) -> None:
        self.assertEqual(set(qp.CLASS_FLOOR), set(qp.CLASS_PRIOR))
        for cls, floor in qp.CLASS_FLOOR.items():
            self.assertIn(floor, LADDER, cls)
        self.assertEqual(qp.CLASS_FLOOR["norm"], "f16")
        self.assertEqual(qp.CLASS_FLOOR["ffn"], LADDER[0])


class TestQuantPlannerBudget(unittest.TestCase):
    def test_budget_satisfied_and_deterministic(self) -> None:
        spec = _dense_spec()
        first = qp.plan_quant(spec, max_model_gib=0.011)
        second = qp.plan_quant(spec, max_model_gib=0.011)
        self.assertEqual(first, second)
        self.assertEqual(first["schema"], qp.QUANT_PLANNER_SCHEMA)
        self.assertTrue(first["plan"]["within_budget"])
        self.assertLessEqual(first["plan"]["total_bytes"], 0.011 * qp.GIB)
        self.assertEqual(first["plan"]["total_bytes"], sum(t["bytes_after"] for t in first["tensors"]))
        self.assertAlmostEqual(first["plan"]["estimated_kld"], sum(t["estimated_kld"] for t in first["tensors"]), places=6)
        self.assertTrue(first["solver"]["deterministic"])
        self.assertGreater(first["solver"]["upgrade_steps"], 0)

    def test_target_bpw_budget_and_combined_minimum(self) -> None:
        spec = _dense_spec()
        bpw_only = qp.plan_quant(spec, target_bpw=5.0)
        self.assertLessEqual(bpw_only["plan"]["effective_bpw"], 5.0)
        self.assertIsNone(bpw_only["budget"]["max_model_gib"])
        both = qp.plan_quant(spec, target_bpw=5.0, max_model_gib=0.02)
        self.assertEqual(both["plan"], bpw_only["plan"])
        tight = qp.plan_quant(spec, target_bpw=9.0, max_model_gib=0.011)
        self.assertLessEqual(tight["plan"]["total_bytes"], 0.011 * qp.GIB)
        self.assertLessEqual(tight["plan"]["effective_bpw"], 9.0)
        spec["budget"] = {"max_model_gib": 0.011}
        from_spec = qp.plan_quant(spec)
        self.assertEqual(from_spec["plan"], tight["plan"])
        self.assertEqual(from_spec["budget"]["budget_bytes"], int(0.011 * qp.GIB))

    def test_infeasible_budget_fails_closed(self) -> None:
        spec = _dense_spec()
        floor_gib = _floor_gib(spec)
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(spec, max_model_gib=floor_gib * 0.5)
        self.assertEqual(ctx.exception.code, "INFEASIBLE_BUDGET")
        self.assertIn("minimum-floor plan", str(ctx.exception))
        self.assertIn("token_embd>=q6_k", str(ctx.exception))
        with self.assertRaises(qp.QuantPlanError):
            qp.plan_quant(spec, max_model_gib=floor_gib - 1e-9)
        at_floor = qp.plan_quant(spec, max_model_gib=floor_gib + 1e-7)
        self.assertEqual(at_floor["solver"]["upgrade_steps"], 0)
        for row in at_floor["tensors"]:
            self.assertEqual(row["to"], row["floor"])


class TestQuantPlannerProtectionFloors(unittest.TestCase):
    def test_token_embd_and_output_floors_hold(self) -> None:
        spec = _dense_spec()
        for gib in (0.009, 0.011, 0.014):
            with self.subTest(gib=gib):
                chosen = _chosen(qp.plan_quant(spec, max_model_gib=gib))
                self.assertGreaterEqual(BPW[chosen["token_embd.weight"]], BPW["q6_k"])
                self.assertGreaterEqual(BPW[chosen["output.weight"]], BPW["q6_k"])
        spec["tensors"][1]["name"] = "lm_head.weight"
        chosen = _chosen(qp.plan_quant(spec, max_model_gib=0.009))
        self.assertGreaterEqual(BPW[chosen["lm_head.weight"]], BPW["q6_k"])

    def test_attention_floors_hold(self) -> None:
        spec = _dense_spec()
        chosen = _chosen(qp.plan_quant(spec, max_model_gib=0.009))
        for name, dtype in chosen.items():
            if not re.search(r"\.attn_[qkvo]\.weight$", name):
                continue
            letter = name.split(".")[2][5]
            floor = "q6_k" if letter == "v" else "q5_k"
            self.assertGreaterEqual(BPW[dtype], BPW[floor], name)

    def test_norms_never_quantized(self) -> None:
        spec = _dense_spec(dtype="f32")
        for gib in (0.012, 0.02):
            chosen = _chosen(qp.plan_quant(spec, max_model_gib=gib))
            for name, dtype in chosen.items():
                if name.endswith("norm.weight"):
                    self.assertEqual(dtype, "f16", name)
        receipt = qp.plan_quant(spec, max_model_gib=0.012)
        for row in _class_rows(receipt, "norm"):
            self.assertEqual(row["to"], "f16")
            self.assertEqual(row["bytes_after"], row["n_params"] * 2)

    def test_moe_router_floor_and_expert_levers(self) -> None:
        spec = _moe_spec()
        floor_gib = _floor_gib(spec)
        receipt = qp.plan_quant(spec, max_model_gib=floor_gib + 1e-7)
        chosen = _chosen(receipt)
        self.assertGreaterEqual(BPW[chosen["blk.0.ffn_gate_inp.weight"]], BPW["q8_0"])
        self.assertEqual(chosen["blk.0.ffn_gate_exps.weight"], "iq2_xs")
        self.assertEqual(chosen["blk.0.ffn_down_exps.weight"], "iq2_xs")
        self.assertGreaterEqual(BPW[chosen["blk.0.ssm_conv1d.weight"]], BPW["q8_0"])
        for gib in (0.008, 0.012):
            chosen = _chosen(qp.plan_quant(spec, max_model_gib=gib))
            self.assertGreaterEqual(BPW[chosen["blk.0.ffn_gate_inp.weight"]], BPW["q8_0"])
            self.assertLessEqual(BPW[chosen["blk.0.ffn_gate_exps.weight"]], BPW["q6_k"])

    def test_ffn_tensors_are_the_primary_compression_lever(self) -> None:
        spec = _dense_spec()
        receipt = qp.plan_quant(spec, max_model_gib=0.011)
        saved_by_class: dict[str, int] = {}
        for row in receipt["tensors"]:
            saved_by_class[row["class"]] = saved_by_class.get(row["class"], 0) + row["bytes_before"] - row["bytes_after"]
        total_saved = sum(saved_by_class.values())
        self.assertGreater(total_saved, 0)
        ffn_share = saved_by_class["ffn"] / total_saved
        self.assertGreater(ffn_share, 0.5)
        self.assertLess(ffn_share, 1.0)
        mean_bpw: dict[str, float] = {}
        for row in receipt["tensors"]:
            if row["class"] == "norm":
                continue
            acc = mean_bpw.setdefault(row["class"], 0.0)
            mean_bpw[row["class"]] = acc + row["bytes_after"] * 8.0
        params = {c: sum(r["n_params"] for r in receipt["tensors"] if r["class"] == c) for c in mean_bpw}
        mean_bpw = {c: v / params[c] for c, v in mean_bpw.items()}
        self.assertEqual(min(mean_bpw, key=mean_bpw.get), "ffn")
        chosen = _chosen(receipt)
        self.assertTrue(all(BPW[row["to"]] <= BPW["q5_k"] for row in _class_rows(receipt, "ffn")))
        self.assertTrue(all(BPW[row["to"]] >= BPW["q5_k"] for row in _class_rows(receipt, "attn_q")))
        self.assertTrue(all(BPW[row["to"]] >= BPW["q5_k"] for row in _class_rows(receipt, "attn_v")))
        self.assertEqual(len(chosen), len(receipt["tensors"]))

    def test_source_dtype_caps_and_below_floor_flag(self) -> None:
        spec = _dense_spec()
        for t in spec["tensors"]:
            if t["name"] == "blk.0.attn_v.weight":
                t["dtype"] = "q4_0"
            if t["name"] == "blk.0.ffn_up.weight":
                t["dtype"] = "iq4_xs"
            if t["name"] == "blk.0.ffn_gate.weight":
                t["dtype"] = "q4_k"
        receipt = qp.plan_quant(spec, max_model_gib=0.03)
        rows = {row["name"]: row for row in receipt["tensors"]}
        self.assertEqual(rows["blk.0.attn_v.weight"]["to"], "q4_k")
        self.assertTrue(rows["blk.0.attn_v.weight"]["source_below_floor"])
        self.assertFalse(rows["blk.1.attn_v.weight"]["source_below_floor"])
        self.assertLessEqual(BPW[rows["blk.0.ffn_up.weight"]["to"]], BPW["iq4_xs"])
        self.assertLessEqual(BPW[rows["blk.0.ffn_gate.weight"]["to"]], BPW["q4_k"])
        self.assertGreaterEqual(BPW[rows["blk.1.attn_v.weight"]["to"]], BPW["q6_k"])


class TestQuantPlannerAllocation(unittest.TestCase):
    def test_sensitivity_driven_allocation(self) -> None:
        spec = _sensitive_spec()
        for gib in (0.0042, 0.0044, 0.0046):
            with self.subTest(gib=gib):
                chosen = _chosen(qp.plan_quant(spec, max_model_gib=gib))
                self.assertGreater(BPW[chosen["blk.0.ffn_gate.weight"]], BPW[chosen["blk.1.ffn_gate.weight"]])
                self.assertLessEqual(BPW[chosen["blk.1.ffn_gate.weight"]], BPW["q3_k"])
        receipt = qp.plan_quant(spec, max_model_gib=0.0044)
        self.assertEqual(receipt["sensitivity_source"], "table:kld")
        self.assertEqual(receipt["tensors"][2]["sensitivity"], 3.0)
        self.assertEqual(receipt["tensors"][3]["sensitivity"], 0.05)

    def test_imatrix_counts_are_averaged_into_sensitivity(self) -> None:
        spec = _sensitive_spec()
        entries = spec["sensitivity"]["entries"]
        spec["sensitivity"] = {
            "format": "imatrix",
            "entries": [{"name": name, "counts": [value, value * 3.0]} for name, value in entries.items()],
        }
        receipt = qp.plan_quant(spec, max_model_gib=0.0044)
        self.assertEqual(receipt["sensitivity_source"], "table:imatrix")
        rows = {row["name"]: row for row in receipt["tensors"]}
        self.assertEqual(rows["blk.0.ffn_gate.weight"]["sensitivity"], 6.0)
        self.assertEqual(rows["blk.1.ffn_gate.weight"]["sensitivity"], 0.1)
        inline = _sensitive_spec()
        for t in inline["tensors"]:
            t["sensitivity"] = entries[t["name"]]
        del inline["sensitivity"]
        self.assertEqual(
            _chosen(qp.plan_quant(inline, max_model_gib=0.0044)),
            _chosen(qp.plan_quant(_sensitive_spec(), max_model_gib=0.0044)),
        )

    def test_pareto_dominates_uniform_at_equal_bytes(self) -> None:
        spec = _sensitive_spec()
        checked = 0
        for probe_gib in (0.0042, 0.0044, 0.0046, 0.0048):
            with self.subTest(probe_gib=probe_gib):
                uniform = qp.plan_quant(spec, max_model_gib=probe_gib)["pareto"]["uniform_baseline"]
                self.assertTrue(uniform["fits_budget"])
                self.assertIn(uniform["dtype"], ("q3_k", "q4_k", "q5_k", "q6_k"))
                # Uniform floors: protected classes never drop below their floor.
                self.assertLessEqual(uniform["estimated_kld"], qp.KLD_PRIOR[uniform["dtype"]])
                receipt = qp.plan_quant(spec, max_model_gib=uniform["total_bytes"] / qp.GIB)
                plan = receipt["plan"]
                self.assertLessEqual(plan["total_bytes"], uniform["total_bytes"])
                self.assertLess(plan["estimated_kld"], uniform["estimated_kld"])
                self.assertTrue(receipt["pareto"]["dominates_uniform"])
                self.assertGreater(receipt["pareto"]["kld_reduction_vs_uniform_pct"], 5.0)
                self.assertEqual(receipt["pareto"]["uniform_baseline"]["dtype"], uniform["dtype"])
                checked += 1
        self.assertEqual(checked, 4)

    def test_uniform_baseline_never_exceeds_budget_when_one_fits(self) -> None:
        spec = _dense_spec()
        receipt = qp.plan_quant(spec, max_model_gib=0.011)
        uniform = receipt["pareto"]["uniform_baseline"]
        self.assertTrue(uniform["fits_budget"])
        self.assertLessEqual(uniform["total_bytes"], 0.011 * qp.GIB)
        self.assertLessEqual(receipt["plan"]["estimated_kld"], uniform["estimated_kld"])
        huge = qp.plan_quant(spec, max_model_gib=1.0)
        self.assertEqual(huge["pareto"]["uniform_baseline"]["dtype"], "f16")
        self.assertEqual(huge["plan"]["estimated_kld"], 0.0)
        self.assertFalse(huge["pareto"]["dominates_uniform"])


class TestQuantPlannerFlags(unittest.TestCase):
    def test_tensor_type_flags_are_valid_anchored_and_exact(self) -> None:
        spec = _dense_spec()
        spec["tensors"][5]["dtype"] = "q4_0"  # one attn tensor capped -> exact-name flag
        receipt = qp.plan_quant(spec, max_model_gib=0.010)
        flags = receipt["tensor_types"]
        self.assertGreater(len(flags), 1)
        self.assertLess(len(flags), len(receipt["tensors"]))
        seen: dict[str, str] = {}
        for flag in flags:
            self.assertRegex(flag["flag"], r"^(\^.*\$)=([a-z0-9_]+)$")
            self.assertEqual(flag["flag"], f"{flag['regex']}={flag['dtype']}")
            self.assertIn(flag["dtype"], LADDER)
            pattern = re.compile(flag["regex"])
            self.assertEqual(flag["bytes"], sum(qp.dtype_nbytes(t["n_params"], flag["dtype"]) for t in receipt["tensors"] if t["name"] in flag["tensors"]))
            for name in flag["tensors"]:
                self.assertIsNotNone(pattern.fullmatch(name), name)
                self.assertNotIn(name, seen)
                seen[name] = flag["dtype"]
        self.assertEqual(set(seen), {t["name"] for t in receipt["tensors"]})
        for row in receipt["tensors"]:
            self.assertEqual(seen[row["name"]], row["to"])
        for flag in flags:
            matches = [n for n in seen if re.fullmatch(flag["regex"], n)]
            self.assertEqual(sorted(matches), sorted(flag["tensors"]))
        self.assertEqual(sum(f["bytes"] for f in flags), receipt["plan"]["total_bytes"])

    def test_regex_coalescer_preserves_escape_boundaries(self) -> None:
        pairs = [
            ("blk.0.x1.weight", "blk.0.x-y.weight"),
            ("blk.0.a-b.weight", "blk.0.a.b.weight"),
        ]
        for left, right in pairs:
            with self.subTest(pair=(left, right)):
                spec = {
                    "schema": qp.QUANT_PLANNER_SCHEMA,
                    "device": None,
                    "tensors": [
                        {"name": left, "shape": [256, 256], "dtype": "f16"},
                        {"name": right, "shape": [256, 256], "dtype": "f16"},
                    ],
                }
                receipt = qp.plan_quant(spec, max_model_gib=0.01)
                flags = receipt["tensor_types"]
                self.assertEqual(len(flags), 1)
                pattern = re.compile(flags[0]["regex"])
                self.assertIsNotNone(pattern.fullmatch(left))
                self.assertIsNotNone(pattern.fullmatch(right))
                self.assertIsNone(pattern.fullmatch("blk.0.other.weight"))
                self.assertEqual(sorted(flags[0]["tensors"]), sorted([left, right]))

    def test_iq2_xxs_source_is_never_up_quantized(self) -> None:
        spec = _dense_spec(n_layers=1)
        for t in spec["tensors"]:
            if t["name"] == "blk.0.ffn_gate.weight":
                t["dtype"] = "iq2_xxs"
        receipt = qp.plan_quant(spec, max_model_gib=0.05)
        rows = {row["name"]: row for row in receipt["tensors"]}
        gate = rows["blk.0.ffn_gate.weight"]
        self.assertEqual(gate["from"], "iq2_xxs")
        self.assertEqual(gate["to"], "iq2_xxs")
        self.assertTrue(gate["source_below_floor"])
        self.assertEqual(gate["bytes_after"], qp.dtype_nbytes(gate["n_params"], "iq2_xxs"))
        matched_flags = [f for f in receipt["tensor_types"] if "blk.0.ffn_gate.weight" in f["tensors"]]
        self.assertEqual(len(matched_flags), 1)
        self.assertEqual(matched_flags[0]["dtype"], "iq2_xxs")
        self.assertIsNotNone(re.compile(matched_flags[0]["regex"]).fullmatch("blk.0.ffn_gate.weight"))

    def test_quantize_argv_shape(self) -> None:
        receipt = qp.plan_quant(_dense_spec(), max_model_gib=0.010)
        argv = receipt["quantize_argv"]
        self.assertEqual(argv[0], "llama-quantize")
        self.assertEqual(argv[-3:], ["<input.gguf>", "<output.gguf>", "q4_k"])
        self.assertIn("--token-embedding-type", argv)
        self.assertIn("--output-tensor-type", argv)
        tensor_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "--tensor-type"]
        self.assertEqual(sorted(tensor_flags), sorted(f["flag"] for f in receipt["tensor_types"]))
        self.assertEqual(argv.count("--tensor-type"), len(receipt["tensor_types"]))
        self.assertEqual(receipt["quantize_command"].count("--tensor-type"), len(receipt["tensor_types"]))
        dominant = max(receipt["classes"], key=lambda c: c["n_params"])
        self.assertIn(argv[-1], dominant["dtypes"])


class TestQuantPlannerQualityGate(unittest.TestCase):
    def test_kld_gate_and_registry_verdict(self) -> None:
        receipt = qp.plan_quant(_dense_spec(), max_model_gib=0.010)
        gate = receipt["quality_gate"]
        self.assertEqual(gate["kld_gate"]["verdict"], "PASS")
        self.assertEqual(gate["kld_gate"]["kld_max"], rc.QUALITY_GATE_REGISTRY["default"].kld_max)
        self.assertLessEqual(gate["kld_gate"]["estimated_kld"], gate["kld_gate"]["kld_max"])
        self.assertEqual(gate["registry"], rc.evaluate_quality_gate(
            "default", kld=receipt["plan"]["estimated_kld"], ppl_delta_pct=None, niah=None,
        ))
        self.assertEqual(gate["registry"]["verdict"], "FAIL_MISSING_METRIC")
        self.assertEqual(gate["registry"]["missing"], ["ppl_delta_pct", "niah"])
        self.assertEqual(gate["registry"]["registry_version"], rc.QUALITY_GATE_REGISTRY_VERSION)

    def test_quality_track_infeasible_fails_closed(self) -> None:
        spec = _dense_spec()
        floor_gib = _floor_gib(spec)
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(spec, max_model_gib=floor_gib + 1e-7, quality_track="muse_glimmer")
        self.assertEqual(ctx.exception.code, "QUALITY_TRACK_INFEASIBLE")
        self.assertIn("muse_glimmer", str(ctx.exception))
        looser = qp.plan_quant(spec, max_model_gib=floor_gib + 1e-7, quality_track="default")
        self.assertEqual(looser["quality_track"], "default")
        spec["quality_track"] = "qwen3_4b"
        self.assertEqual(qp.plan_quant(spec, max_model_gib=0.011)["quality_track"], "qwen3_4b")


class TestQuantPlannerRoof(unittest.TestCase):
    def test_decode_roof_delta_reported(self) -> None:
        receipt = qp.plan_quant(_dense_spec(), max_model_gib=0.010)
        roof = receipt["roof"]
        self.assertEqual(roof["device"], "m1pro_hk_0x6f")
        self.assertEqual(roof["plan_track"], "kld_gated")
        self.assertGreater(roof["plan_decode_tps"], roof["baseline_decode_tps"])
        self.assertAlmostEqual(roof["delta_tps"], round(roof["plan_decode_tps"] - roof["baseline_decode_tps"], 3), places=3)
        self.assertGreater(roof["speedup"], 1.0)
        self.assertEqual(receipt["model"]["n_layers"], 4)
        self.assertEqual(receipt["model"]["n_embd"], 512)
        self.assertEqual(receipt["model"]["vocab"], 4096)
        self.assertAlmostEqual(receipt["model"]["total_params_b"] * 1e9, sum(math.prod(t["shape"]) for t in _dense_spec()["tensors"]), places=3)
        spec = _dense_spec()
        spec["device"] = "steamdeck_rdna2"
        self.assertEqual(qp.plan_quant(spec, max_model_gib=0.010)["roof"]["device"], "steamdeck_rdna2")
        self.assertEqual(qp.plan_quant(spec, max_model_gib=0.010, device="rtx2060_maxq")["roof"]["device"], "rtx2060_maxq")

    def test_roof_disabled_and_moe_requires_active_params(self) -> None:
        spec = _dense_spec()
        spec["device"] = None
        receipt = qp.plan_quant(spec, max_model_gib=0.010)
        self.assertIsNone(receipt["roof"])
        self.assertIsNone(receipt["model"])
        moe = _moe_spec()
        del moe["model"]
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(moe, max_model_gib=0.01)
        self.assertEqual(ctx.exception.code, "INVALID_SPEC")
        self.assertIn("active_params_b", str(ctx.exception))
        moe["device"] = None
        self.assertIsNone(qp.plan_quant(moe, max_model_gib=0.01)["roof"])
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(_dense_spec(), max_model_gib=0.01, device="not_a_device")
        self.assertEqual(ctx.exception.code, "ROOF_ERROR")


class TestQuantPlannerGgufImport(unittest.TestCase):
    def test_spec_from_gguf_tensors(self) -> None:
        entries = [
            ("token_embd.weight", (512, 4096), 1),
            ("output.weight", (512, 4096), 1),
            ("blk.0.attn_norm.weight", (512,), 1),
            ("blk.0.attn_q.weight", (512, 512), 1),
            ("blk.0.attn_v.weight", (512, 512), 2),
            ("blk.0.ffn_gate.weight", (512, 1376), 1),
            ("blk.0.ffn_up.weight", (512, 1376), 1),
            ("blk.0.ffn_down.weight", (1376, 512), 1),
        ]
        meta = {"general.architecture": "llama"}
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, len(entries), len(meta))
        for key, value in meta.items():
            kb = key.encode("utf-8")
            vb = value.encode("utf-8")
            buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb
        offset = 0
        for name, dims, gtype in entries:
            nb = name.encode("utf-8")
            buf += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", gtype, offset)
            offset += rc._tensor_nbytes(dims, gtype)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(bytes(buf))
            spec = qp.spec_from_gguf(path, model={"n_kv_heads": 4, "head_dim": 64})
            self.assertEqual(spec["schema"], qp.QUANT_PLANNER_SCHEMA)
            self.assertEqual(spec["model"]["arch"], "llama")
            self.assertEqual([t["dtype"] for t in spec["tensors"]], ["f16", "f16", "f16", "f16", "q4_0", "f16", "f16", "f16"])
            self.assertEqual(spec["tensors"][0]["shape"], [512, 4096])
            receipt = qp.plan_quant(spec, max_model_gib=0.0045)
            self.assertTrue(receipt["plan"]["within_budget"])
            self.assertEqual(receipt["model"]["arch"], "llama")
            self.assertEqual(receipt["model"]["n_kv_heads"], 4)
            with self.assertRaises(qp.QuantPlanError) as ctx:
                qp.spec_from_gguf(Path(tmp) / "missing.gguf")
            self.assertEqual(ctx.exception.code, "INVALID_SPEC")


class TestQuantPlannerRejection(unittest.TestCase):
    def _reject(self, spec: object, **kwargs: object) -> None:
        with self.assertRaises(qp.QuantPlanError) as ctx:
            qp.plan_quant(spec, **kwargs)  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.code, "INVALID_SPEC", str(ctx.exception))
        self.assertTrue(ctx.exception.message.strip())

    def test_nan_negative_and_malformed_inputs_fail_closed(self) -> None:
        good = _dense_spec(n_layers=1)

        def mutate(**changes: object) -> dict:
            spec = json.loads(json.dumps(good))
            spec.update(changes)
            return spec

        self._reject(mutate())
        self._reject(mutate(schema="sandrune.quant_planner_qt01.v2"))
        self._reject(mutate(extra_key=1))
        self._reject(mutate(tensors=[]))
        self._reject(mutate(tensors={"name": "x"}))
        self._reject(mutate(tensors=["x"]))
        self._reject(mutate(quality_track="nope"))
        self._reject(mutate(quality_track=["unhashable"]))
        self._reject(mutate(device=7))
        self._reject(mutate(model={"quant_gib": 1.0}))
        self._reject(mutate(model={"act_mb_per_token": math.nan}), max_model_gib=0.05)
        self._reject(mutate(model={"n_kv_heads": 0}), max_model_gib=0.05)
        self._reject(mutate(model={"head_dim": 0}), max_model_gib=0.05)
        self._reject(mutate(model={"full_attn_frac": 0.0}), max_model_gib=0.05)
        all_norm = {
            "schema": qp.QUANT_PLANNER_SCHEMA,
            "tensors": [{"name": "blk.0.attn_norm.weight", "shape": [512], "dtype": "f16"}],
        }
        self._reject(all_norm, max_model_gib=0.01)
        self._reject(mutate(budget={}))
        self._reject(mutate(budget={"max_model_gib": 0}))
        self._reject(mutate(budget={"max_model_gib": -1.0}))
        self._reject(mutate(budget={"max_model_gib": math.nan}))
        self._reject(mutate(budget={"max_model_gib": math.inf}))
        self._reject(mutate(budget={"max_model_gib": "4.0"}))
        self._reject(mutate(budget={"max_model_gib": True}))
        self._reject(mutate(budget={"target_bpw": math.nan}))
        self._reject(mutate(budget={"max_gib": 4.0}))
        self._reject("not a dict")
        self._reject(good, max_model_gib=math.nan)
        self._reject(good, max_model_gib=0.0)
        self._reject(good, max_model_gib=True)
        self._reject(good, target_bpw=-3.0)
        self._reject(good, quality_track="unknown-track")

        def with_tensor(**patch: object) -> dict:
            spec = json.loads(json.dumps(good))
            spec["tensors"][0].update(patch)
            return spec

        for bad in (
            {"sensitivity": math.nan}, {"sensitivity": math.inf}, {"sensitivity": -0.1},
            {"sensitivity": "0.5"}, {"sensitivity": True},
            {"n_params": -5}, {"n_params": 0}, {"n_params": 512.0}, {"n_params": True},
            {"n_params": 7}, {"shape": []}, {"shape": [0, 4]}, {"shape": [-512, 4096]},
            {"shape": [512.0, 4096]}, {"shape": "512x4096"},
            {"dtype": "q4_k_m"}, {"dtype": "F16"}, {"dtype": None}, {"dtype": 1},
            {"name": ""}, {"name": "has space.weight"}, {"name": "blk.0.attn_q(weight)"}, {"name": 3},
            {"unknown": 1},
        ):
            with self.subTest(patch=bad):
                self._reject(with_tensor(**bad))
        no_shape = json.loads(json.dumps(good))
        del no_shape["tensors"][0]["shape"]
        self._reject(no_shape)
        dup = json.loads(json.dumps(good))
        dup["tensors"].append(dict(dup["tensors"][0]))
        self._reject(dup)

    def test_malformed_sensitivity_tables_fail_closed(self) -> None:
        spec = _sensitive_spec()
        names = [t["name"] for t in spec["tensors"]]

        def table(**patch: object) -> dict:
            out = json.loads(json.dumps(spec))
            out["sensitivity"].update(patch)
            return out

        self._reject(table(format="guess"))
        self._reject(table(entries=[1, 2, 3]))
        self._reject(table(entries={"ghost.weight": 1.0}))
        entries = dict(spec["sensitivity"]["entries"])
        del entries[names[2]]
        self._reject(table(entries=entries))
        self._reject(table(entries={n: 0.0 for n in names}))
        self._reject(table(entries={n: -1.0 for n in names}))
        bad_nan = dict(entries)
        bad_nan[names[2]] = math.nan
        self._reject(table(entries=bad_nan))
        self._reject(table(entries=[{"name": names[0], "counts": []}]))
        self._reject(table(entries=[{"name": names[0], "counts": [1.0, -1.0]}]))
        self._reject(table(entries=[{"name": names[0], "counts": [1.0], "extra": 1}]))
        self._reject(table(entries=[{"name": names[0], "counts": [1.0]}, {"name": names[0], "counts": [2.0]}]))
        both = json.loads(json.dumps(spec))
        both["tensors"][2]["sensitivity"] = 1.0
        self._reject(both)


class TestQuantPlannerCli(unittest.TestCase):
    def _run(self, *args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.quant_planner", *args],
            cwd=str(cwd), capture_output=True, text=True, check=False, timeout=120,
        )

    def test_cli_json_roundtrip_matches_library(self) -> None:
        spec = _dense_spec()
        spec["budget"] = {"target_bpw": 5.0}
        expected = qp.plan_quant(spec, max_model_gib=0.012)
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            out_path = Path(tmp) / "receipt.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            res = self._run("--spec", str(spec_path), "--max-gib", "0.012", "--json", "--out", str(out_path))
            self.assertEqual(res.returncode, 0, res.stderr)
            receipt = json.loads(res.stdout)
            self.assertEqual(receipt, expected)
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), expected)
            self.assertTrue(receipt["plan"]["within_budget"])
            self.assertEqual(receipt["budget"]["max_model_gib"], 0.012)
            self.assertEqual(receipt["budget"]["target_bpw"], 5.0)

    def test_cli_human_summary_lists_quantize_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(json.dumps(_dense_spec()), encoding="utf-8")
            res = self._run("--spec", str(spec_path), "--max-gib", "0.010")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("llama-quantize", res.stdout)
            self.assertIn("--tensor-type '^", res.stdout)
            self.assertIn("est KLD", res.stdout)
            self.assertIn("decode roof", res.stdout)
            self.assertIn("budget 0.0100 GiB -> plan", res.stdout)
            self.assertNotIn("{", res.stdout.splitlines()[0])

    def test_cli_fail_closed_json_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(json.dumps(_dense_spec()), encoding="utf-8")
            res = self._run("--spec", str(spec_path), "--max-gib", "0.00001", "--json")
            self.assertEqual(res.returncode, 1)
            payload = json.loads(res.stdout)
            self.assertEqual(payload["schema"], qp.QUANT_PLANNER_SCHEMA)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error"]["code"], "INFEASIBLE_BUDGET")
            res_text = self._run("--spec", str(spec_path), "--max-gib", "0.00001")
            self.assertEqual(res_text.returncode, 1)
            self.assertIn("ERROR [INFEASIBLE_BUDGET]", res_text.stderr)
            self.assertEqual(res_text.stdout, "")
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            res_bad = self._run("--spec", str(broken), "--max-gib", "0.01", "--json")
            self.assertEqual(res_bad.returncode, 1)
            self.assertEqual(json.loads(res_bad.stdout)["error"]["code"], "INVALID_SPEC")
            res_missing = self._run("--spec", str(Path(tmp) / "nope.json"), "--max-gib", "0.01")
            self.assertEqual(res_missing.returncode, 1)
            self.assertIn("ERROR [INVALID_SPEC]", res_missing.stderr)
            res_nobudget = self._run("--spec", str(spec_path), "--json")
            self.assertEqual(res_nobudget.returncode, 1)
            self.assertEqual(json.loads(res_nobudget.stdout)["error"]["code"], "INVALID_SPEC")
            nan_spec = Path(tmp) / "nan.json"
            nan_payload = _dense_spec(n_layers=1)
            nan_payload["model"] = {"act_mb_per_token": 0.0}
            nan_text = json.dumps(nan_payload).replace('"act_mb_per_token": 0.0', '"act_mb_per_token": NaN')
            nan_spec.write_text(nan_text, encoding="utf-8")
            res_nan = self._run("--spec", str(nan_spec), "--max-gib", "0.01", "--json")
            self.assertEqual(res_nan.returncode, 1)
            self.assertEqual(json.loads(res_nan.stdout)["error"]["code"], "INVALID_SPEC")
            bad_out = spec_path / "receipt.json"
            res_out = self._run("--spec", str(spec_path), "--max-gib", "0.01", "--json", "--out", str(bad_out))
            self.assertEqual(res_out.returncode, 1)
            self.assertEqual(json.loads(res_out.stdout)["error"]["code"], "INVALID_SPEC")


if __name__ == "__main__":
    unittest.main()
