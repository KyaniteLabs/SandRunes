#!/usr/bin/env python3
"""Permanent Historical-Regression Replay Battery (Closes Astra M6).

Replays bad-vs-good control pairs for seven real historical SandRunes bugs
through our ACTUAL production ratchet gates and requires exact rejection
reasons, measuring true detection sensitivity (recall) and specificity
(1 - FPR) empirically.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Callable

if __package__:
    from .. import ratchet_evidence
    from ..evolve import verify_kill_gate
    from . import frontier_store, hunter, metamorphic, planning_probe
else:
    _REPO = Path(__file__).resolve().parents[3]
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from tools.sandrune import ratchet_evidence  # type: ignore[no-redef]
    from tools.sandrune.evolve import verify_kill_gate  # type: ignore[no-redef]
    from tools.sandrune.ratchet import frontier_store, hunter, metamorphic, planning_probe  # type: ignore[no-redef]

SCHEMA = "sandrune.ratchet.replay_battery.v1"


def _base_manifest(
    cell_id: str,
    *,
    device: str,
    backend: str = "vulkan",
    quant: str,
    metric: str,
    eos: int = 64,
) -> dict[str, Any]:
    return {
        "schema": ratchet_evidence.MANIFEST_SCHEMA,
        "expected_candidate_commit": "1" * 40,
        "expected_parent_commit": "2" * 40,
        "expected_hwm_commit": "3" * 40,
        "required_cells": [
            {
                "cell_id": cell_id,
                "device_id": device,
                "backend": backend,
                "model_id": "replay_model",
                "model_sha256": "a" * 64,
                "quant": quant,
                "metric": metric,
                "higher_is_better": True,
                "quality_track": "default",
                "min_executables": 2,
                "require_eos_parity": True,
                "expected_eos_tokens": eos,
            }
        ],
    }


def _base_bundle(
    cell_id: str,
    *,
    device: str,
    backend: str = "vulkan",
    quant: str,
    metric: str,
    parent: list[float],
    cand: list[float],
    spills: int = 0,
    stack: int = 0,
    eos_obs: int = 64,
    kld: float = 0.001,
) -> dict[str, Any]:
    return {
        "schema": ratchet_evidence.SCHEMA,
        "epoch_id": f"replay-{device}",
        "candidate_commit": "1" * 40,
        "parent_commit": "2" * 40,
        "hwm_commit": "3" * 40,
        "driver_fingerprint": "replay-driver-1.0",
        "toolchain_fingerprint": "replay-cc-1.0",
        "cells": [
            {
                "cell_id": cell_id,
                "device_id": device,
                "backend": backend,
                "model_id": "replay_model",
                "model_sha256": "a" * 64,
                "quant": quant,
                "metric": metric,
                "higher_is_better": True,
                "raw_arms": {"parent": parent, "hwm": parent, "candidate": cand},
                "telemetry": {
                    "measurement_status": "OBSERVED",
                    "executables_expected": 2,
                    "executables_observed": 2,
                    "spill_count": spills,
                    "stack_bytes": stack,
                    "reg_count": 96,
                    "uma_dup_pages": 0,
                },
                "quality": {
                    "track": "default",
                    "kld": kld,
                    "ppl_delta_pct": 0.05,
                    "niah": 0.99,
                    "eos_tokens_expected": 64,
                    "eos_tokens_observed": eos_obs,
                },
            }
        ],
    }


def _case_gdn_908_submits() -> tuple[bool, bool, str]:
    prof = planning_probe.FROZEN_PROFILES["rtx2060_maxq"]
    topo = planning_probe.build_canonical_topology("hybrid_gdn", n_tokens=512)
    base = planning_probe.simulate_vulkan_submission_plan(
        topo, prof, initial_flops_per_submit=50_000_000_000, include_gdn_flops=False
    )
    bad = planning_probe.simulate_vulkan_submission_plan(
        topo, prof, initial_flops_per_submit=50_000_000_000, include_gdn_flops=True
    )
    good = planning_probe.simulate_vulkan_submission_plan(
        topo, prof, initial_flops_per_submit=50_000_000_000, include_gdn_flops=False
    )
    diff_bad = planning_probe.diff_execution_traces(base, bad)
    diff_good = planning_probe.diff_execution_traces(base, good)
    bad_caught = (not diff_bad["ok"]) and any("submit_count regression" in e for e in diff_bad["errors"])
    good_passed = bool(diff_good["ok"])
    return bad_caught, good_passed, f"submits base={base['submit_count']} bad={bad['submit_count']}"


def _case_rdna2_iq2xs_sdot4() -> tuple[bool, bool, str]:
    cid = "rdna2|vk|cascade3|iq2_xs|tg64"
    m = _base_manifest(cid, device="steamdeck_rdna2", backend="vulkan", quant="iq2_xs", metric="tg64")
    base = [25.6, 25.5, 25.7, 25.8, 25.6, 25.7]
    bad = [22.3, 22.4, 22.2, 22.5, 22.3, 22.4]  # -12.9% live regression
    good = [25.7, 25.6, 25.8, 25.9, 25.7, 25.8]
    rb = ratchet_evidence.compile_and_verify_evidence(
        _base_bundle(cid, device="steamdeck_rdna2", backend="vulkan", quant="iq2_xs", metric="tg64", parent=base, cand=bad),
        m,
        n_resamples=300,
    )
    rg = ratchet_evidence.compile_and_verify_evidence(
        _base_bundle(cid, device="steamdeck_rdna2", backend="vulkan", quant="iq2_xs", metric="tg64", parent=base, cand=good),
        m,
        n_resamples=300,
    )
    bad_caught = (not rb["ok"]) and rb["decision"] == "BLOCK_REGRESSION"
    good_passed = bool(rg["ok"]) and rg["decision"] in ("NON_INFERIOR", "PROMOTE")
    return bad_caught, good_passed, f"bad={rb['decision']} good={rg['decision']}"


def _case_agx_iq4nl_sb4() -> tuple[bool, bool, str]:
    cid = "m1pro|vk|cascade3|iq4_nl|tg64"
    m = _base_manifest(cid, device="m1pro_hk_0x6f", backend="vulkan", quant="iq4_nl", metric="tg64")
    base = [29.5, 29.6, 29.4, 29.5, 29.6, 29.5]
    bad = [28.0, 28.1, 27.9, 28.0, 28.1, 28.0]  # -5.0% live regression
    good = [29.6, 29.7, 29.5, 29.6, 29.7, 29.6]
    rb = ratchet_evidence.compile_and_verify_evidence(
        _base_bundle(cid, device="m1pro_hk_0x6f", backend="vulkan", quant="iq4_nl", metric="tg64", parent=base, cand=bad),
        m,
        n_resamples=300,
    )
    rg = ratchet_evidence.compile_and_verify_evidence(
        _base_bundle(cid, device="m1pro_hk_0x6f", backend="vulkan", quant="iq4_nl", metric="tg64", parent=base, cand=good),
        m,
        n_resamples=300,
    )
    bad_caught = (not rb["ok"]) and rb["decision"] == "BLOCK_REGRESSION"
    good_passed = bool(rg["ok"]) and rg["decision"] in ("NON_INFERIOR", "PROMOTE")
    return bad_caught, good_passed, f"bad={rb['decision']} good={rg['decision']}"


def _case_gen9_spill_cliff() -> tuple[bool, bool, str]:
    bad_prof = verify_kill_gate._parse_perf_and_prof(
        "ggml_vulkan: pipeline stats for mm_q4_k:\n  GRF count: 179\n  Spills: 75\n  Stack Size: 0\n"
    )
    good_prof = verify_kill_gate._parse_perf_and_prof(
        "ggml_vulkan: pipeline stats for mm_q4_k:\n  GRF count: 100\n  Spill Count: 0\n  Stack Size: 0\n"
    )
    bad_caught = not verify_kill_gate._prof_zero_spills_observed(bad_prof["pipelines"], require_spill_count=True)
    good_passed = verify_kill_gate._prof_zero_spills_observed(good_prof["pipelines"], require_spill_count=True)
    return bad_caught, good_passed, "Gen9 75-spill cliff vs 0-spill SIMD16"


def _case_q4kv_eos_50_to_192() -> tuple[bool, bool, str]:
    cid = "m4|metal|qwen4|iq2_xxs|tg128"
    m = _base_manifest(cid, device="m4_metal", backend="metal", quant="iq2_xxs", metric="tg128", eos=50)
    base = [35.0, 35.1, 34.9, 35.0, 35.1, 35.0]
    cand = [36.5, 36.6, 36.4, 36.5, 36.6, 36.5]
    b_bad = _base_bundle(cid, device="m4_metal", backend="metal", quant="iq2_xxs", metric="tg128", parent=base, cand=cand, eos_obs=192)
    b_bad["cells"][0]["quality"]["eos_tokens_expected"] = 50
    b_good = _base_bundle(cid, device="m4_metal", backend="metal", quant="iq2_xxs", metric="tg128", parent=base, cand=cand, eos_obs=50)
    b_good["cells"][0]["quality"]["eos_tokens_expected"] = 50
    rb = ratchet_evidence.compile_and_verify_evidence(b_bad, m, n_resamples=300)
    rg = ratchet_evidence.compile_and_verify_evidence(b_good, m, n_resamples=300)
    bad_caught = (not rb["ok"]) and (rb["decision"] == "BLOCK_QUALITY")
    good_passed = bool(rg["ok"]) and (rg["decision"] == "PROMOTE")
    return bad_caught, good_passed, f"bad={rb['decision']} good={rg['decision']}"


def _case_dflash_moe_amplification() -> tuple[bool, bool, str]:
    """Route DFlash MoE amplification through BOTH production stacking-interaction gates."""
    bad_inter = frontier_store.compute_stacking_interaction(
        t0=100.0, t_a=85.0, t_b=90.0, t_ab=118.0, higher_is_better=False
    )
    good_inter = frontier_store.compute_stacking_interaction(
        t0=100.0, t_a=85.0, t_b=90.0, t_ab=74.0, higher_is_better=False
    )
    bad_est = hunter.estimate_pairwise_interactions(
        [
            {"draft": 0, "moe_k": 0, "step_ms": 100.0},
            {"draft": 1, "moe_k": 0, "step_ms": 85.0},
            {"draft": 0, "moe_k": 1, "step_ms": 90.0},
            {"draft": 1, "moe_k": 1, "step_ms": 118.0},
        ],
        "draft",
        "moe_k",
        low_a=0,
        high_a=1,
        low_b=0,
        high_b=1,
    )
    good_est = hunter.estimate_pairwise_interactions(
        [
            {"draft": 0, "moe_k": 0, "step_ms": 100.0},
            {"draft": 1, "moe_k": 0, "step_ms": 85.0},
            {"draft": 0, "moe_k": 1, "step_ms": 90.0},
            {"draft": 1, "moe_k": 1, "step_ms": 74.0},
        ],
        "draft",
        "moe_k",
        low_a=0,
        high_a=1,
        low_b=0,
        high_b=1,
    )
    bad_caught = (
        bad_inter["classification"] == "cannibalizing"
        and (not bad_inter["beats_both_singles"])
        and bad_est["ok"]
        and bad_est["classification"] == "cannibalizing"
    )
    good_passed = (
        good_inter["classification"] in ("synergistic", "independent")
        and bool(good_inter["beats_both_singles"])
        and good_est["ok"]
        and good_est["classification"] in ("synergistic", "independent")
    )
    return bad_caught, good_passed, f"I_bad={bad_inter['i_ab']:+.4f} I_good={good_inter['i_ab']:+.4f}"


def _case_fp16_swiglu_overflow() -> tuple[bool, bool, str]:
    """Verify FP16 SwiGLU outlier overflow is caught by the metamorphic FP16-accumulation gate."""
    bad_res = metamorphic.check_fused_vs_unfused_swiglu_and_rmsnorm(
        include_outliers=True, candidate_fp16_accumulate=True
    )
    good_res = metamorphic.check_fused_vs_unfused_swiglu_and_rmsnorm(
        include_outliers=True, candidate_fp16_accumulate=False
    )
    bad_caught = (not bad_res["ok"]) and bool(bad_res.get("overflow_detected"))
    good_passed = bool(good_res["ok"]) and (not good_res.get("overflow_detected"))
    return (
        bad_caught,
        good_passed,
        f"fp16_bad_caught={bad_caught} fp32_good_ok={good_passed} max_gate={good_res.get('max_abs_gate')}",
    )


REPLAY_CASES: tuple[tuple[str, Callable[[], tuple[bool, bool, str]]], ...] = (
    ("HIST-GDN-908-SUBMITS", _case_gdn_908_submits),
    ("HIST-RDNA2-IQ2XS-SDOT4", _case_rdna2_iq2xs_sdot4),
    ("HIST-AGX-IQ4NL-SB4", _case_agx_iq4nl_sb4),
    ("HIST-GEN9-SPILL-CLIFF", _case_gen9_spill_cliff),
    ("HIST-Q4KV-EOS-50-TO-192", _case_q4kv_eos_50_to_192),
    ("HIST-DFLASH-MOE-AMP", _case_dflash_moe_amplification),
    ("HIST-FP16-SWIGLU-OVERFLOW", _case_fp16_swiglu_overflow),
)


def run_replay_battery() -> dict[str, Any]:
    """Execute all 7 historical regression controls and compute measured sensitivity & specificity."""
    results: list[dict[str, Any]] = []
    tp = tn = fp = fn = 0
    for case_id, fn_case in REPLAY_CASES:
        bad_caught, good_passed, detail = fn_case()
        if bad_caught:
            tp += 1
        else:
            fn += 1
        if good_passed:
            tn += 1
        else:
            fp += 1
        results.append({
            "case_id": case_id,
            "bad_caught": bool(bad_caught),
            "good_passed": bool(good_passed),
            "ok": bool(bad_caught and good_passed),
            "detail": detail,
        })
    total = len(REPLAY_CASES)
    sensitivity = tp / total if total else 0.0
    specificity = tn / total if total else 0.0
    return {
        "schema": SCHEMA,
        "ok": (fn == 0 and fp == 0 and total > 0),
        "total_cases": total,
        "true_positives": tp,
        "false_negatives": fn,
        "true_negatives": tn,
        "false_positives": fp,
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "cases": results,
    }


def main() -> int:
    res = run_replay_battery()
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
