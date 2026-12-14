#!/usr/bin/env python3
"""
Live MECE Design-Space Matrix & Wave 1 Math Prototype Receipt Builder (Track B.2 / PR #17 Prep).

Builds and validates two deterministic, RFC 8259 strict JSON artifacts:
  1. wave1_receipt.json: empirical CPU-only benchmarks for all 4 Wave 1 prototypes
     (#125 dependent_rounding, #325+Crouzeix stability_cert, discrepancy_quant
      heuristic inspired by #097/DiscQuant, DeepSelect+#131+#113 routing_topk_lab).
  2. design_space_matrix.json: live MECE ledger of all 8 SandRunes mathematical axes
     plus PURE_MATH_NON_TRANSFERABLE, tracking implemented PR #14/#15/#16/#17 items,
     Wave 1 candidates, pre-registered pass/kill gates, and the symmetric Wave 1
     pairwise Composition Matrix {SYNERGY, ORTHOGONAL, CONFLICT}.

Usage:
  python3 tools/sandrune/design_space/matrix.py --write-artifacts
  python3 tools/sandrune/design_space/matrix.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from tools.sandrune.design_space import (
        dependent_rounding,
        discrepancy_quant,
        routing_topk_lab,
        stability_cert,
    )
    from tools.sandrune.design_space._common import (
        SCHEMA_VERSION,
        VALID_COMPOSITION_TAGS,
        VALID_VERDICTS,
        serialize_json_strict,
    )
else:
    from . import dependent_rounding, discrepancy_quant, routing_topk_lab, stability_cert
    from ._common import (
        SCHEMA_VERSION,
        VALID_COMPOSITION_TAGS,
        VALID_VERDICTS,
        serialize_json_strict,
    )

DEFAULT_DIR = Path(__file__).resolve().parent
MATRIX_FILENAME = "design_space_matrix.json"
RECEIPT_FILENAME = "wave1_receipt.json"
BASE_COMMIT = "4cfab37e366ede5cf4eb512f21b112bf3019fa92"

EIGHT_MATH_AXES: tuple[str, ...] = (
    "AXIS_1_SUB4BIT_QUANT_AND_DISCREPANCY",
    "AXIS_2_LINEAR_RNN_GDN_AND_LOOP_STABILITY",
    "AXIS_3_MOE_ROUTING_AND_CAPACITY_BALANCE",
    "AXIS_4_SPECULATIVE_MTP_AND_SCHEDULING",
    "AXIS_5_GPU_TILE_LAYOUT_AND_GF2_ALGEBRA",
    "AXIS_6_FORMAL_VERIFICATION_AND_COMPILER_CERTS",
    "AXIS_7_ATTENTION_SOFTMAX_AND_LONG_CONTEXT",
    "AXIS_8_SYSTEMS_CONTROL_PLANE_AND_MEMORY_BOUNDS",
)
NON_TRANSFERABLE_CATEGORY = "PURE_MATH_NON_TRANSFERABLE"

WAVE1_PROTOTYPE_IDS: tuple[str, ...] = (
    "wave1_125_dependent_rounding",
    "wave1_325_stability_cert",
    "wave1_097_discrepancy_quant",
    "wave1_routing_topk_lab",
)

_PAIRWISE_COMPOSITION_SPECS: dict[tuple[str, str], tuple[str, str]] = {
    ("wave1_125_dependent_rounding", "wave1_325_stability_cert"): (
        "SYNERGY",
        "Schur/Crouzeix perturbation bounds identify which recurrent blocks tolerate 2-3 bit FWHT + PDR rounding.",
    ),
    ("wave1_125_dependent_rounding", "wave1_097_discrepancy_quant"): (
        "CONFLICT",
        "Both own the fractional rounding step f_j -> {0, 1}; independent pipage overwrites GSW calibration nullspace cancellation.",
    ),
    ("wave1_125_dependent_rounding", "wave1_routing_topk_lab"): (
        "ORTHOGONAL",
        "Sub-4-bit block quantization operates on tensor weights/KV storage while MoE routing operates on gate logits.",
    ),
    ("wave1_325_stability_cert", "wave1_097_discrepancy_quant"): (
        "SYNERGY",
        "High-gain non-normal singular directions from stability_cert supply the calibration directions {v_i} for #097 GSW.",
    ),
    ("wave1_325_stability_cert", "wave1_routing_topk_lab"): (
        "SYNERGY",
        "Cross-pass .kloop Crouzeix stability pairs with #131/repulsion/#113 routing diversity to prevent T-pass expert collapse.",
    ),
    ("wave1_097_discrepancy_quant", "wave1_routing_topk_lab"): (
        "ORTHOGONAL",
        "Hessian-direction discrepancy rounding of expert tensors is decoupled from token-to-expert capacity assignment.",
    ),
}


def validate_no_nonfinite_recursive(obj: Any, path: str = "root") -> None:
    """Recursively reject NaN or Inf floats anywhere in a JSON-serializable payload."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, int) or isinstance(obj, str) or obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            validate_no_nonfinite_recursive(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object key at {path} must be str, got {type(k).__name__}")
            validate_no_nonfinite_recursive(v, f"{path}.{k}")
        return
    raise ValueError(f"Unsupported JSON type at {path}: {type(obj).__name__}")


def _sha256_canonical(payload: dict[str, Any]) -> str:
    validate_no_nonfinite_recursive(payload, "canonical")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def build_wave1_receipt() -> dict[str, Any]:
    """Run all 4 deterministic CPU-only Wave 1 math prototypes and package receipt."""
    r125 = dependent_rounding.run_benchmark()
    r325 = stability_cert.run_benchmark()
    r097 = discrepancy_quant.run_benchmark()
    r_moe = routing_topk_lab.run_benchmark()

    prototypes = [r125, r325, r097, r_moe]
    verdict_counts = {
        "PASS": sum(1 for p in prototypes if p["overall_verdict"] == "PASS"),
        "MIXED": sum(1 for p in prototypes if p["overall_verdict"] == "MIXED"),
        "KILL": sum(1 for p in prototypes if p["overall_verdict"] == "KILL"),
    }

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "track": "Track B.2 (PR #17 Prep)",
        "base_commit": BASE_COMMIT,
        "execution_mode": "cpu_only_pure_python_stdlib",
        "verdict_counts": verdict_counts,
        "prototypes": {
            p["prototype_id"]: p for p in prototypes
        },
    }
    validate_no_nonfinite_recursive(body, "wave1_receipt")
    body["payload_sha256"] = _sha256_canonical(body)
    return body


def _build_composition_matrix() -> dict[str, Any]:
    """Construct symmetric 4x4 Wave 1 pairwise Composition Matrix."""
    matrix: dict[str, dict[str, dict[str, str]]] = {
        pid: {} for pid in WAVE1_PROTOTYPE_IDS
    }
    for i, pa in enumerate(WAVE1_PROTOTYPE_IDS):
        for j, pb in enumerate(WAVE1_PROTOTYPE_IDS):
            if i == j:
                matrix[pa][pb] = {
                    "relation": "ORTHOGONAL",
                    "rationale": "Self-identity entry (single prototype).",
                }
            else:
                key = (pa, pb) if (pa, pb) in _PAIRWISE_COMPOSITION_SPECS else (pb, pa)
                if key not in _PAIRWISE_COMPOSITION_SPECS:
                    raise ValueError(f"Missing composition spec for pair ({pa}, {pb})")
                rel, rationale = _PAIRWISE_COMPOSITION_SPECS[key]
                if rel not in VALID_COMPOSITION_TAGS:
                    raise ValueError(f"Invalid composition relation {rel!r}")
                matrix[pa][pb] = {
                    "relation": rel,
                    "rationale": rationale,
                }
    return {
        "prototypes": list(WAVE1_PROTOTYPE_IDS),
        "allowed_relations": sorted(VALID_COMPOSITION_TAGS),
        "matrix": matrix,
    }


def _verify_receipt_digest_and_structure(receipt: dict[str, Any]) -> dict[str, Any]:
    """Validate receipt structure, non-finite safety, and canonical payload_sha256 digest."""
    if not isinstance(receipt, dict):
        raise ValueError(f"receipt must be a dict, got {type(receipt).__name__}")
    validate_no_nonfinite_recursive(receipt, "receipt")

    claimed_sha = receipt.get("payload_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        raise ValueError(f"receipt missing valid 64-char payload_sha256: {claimed_sha!r}")
    try:
        int(claimed_sha, 16)
    except ValueError as exc:
        raise ValueError(f"receipt payload_sha256 is not hex: {claimed_sha!r}") from exc
    if claimed_sha != claimed_sha.lower():
        raise ValueError(f"receipt payload_sha256 must be lowercase hex: {claimed_sha!r}")

    body = {k: v for k, v in receipt.items() if k != "payload_sha256"}
    expected_sha = _sha256_canonical(body)
    if claimed_sha != expected_sha:
        raise ValueError(
            f"receipt payload_sha256 mismatch: claimed={claimed_sha} != expected={expected_sha}"
        )

    protos = receipt.get("prototypes")
    if not isinstance(protos, dict):
        raise ValueError("receipt.prototypes must be a dict")
    for pid in WAVE1_PROTOTYPE_IDS:
        if pid not in protos or not isinstance(protos[pid], dict):
            raise ValueError(f"receipt.prototypes missing valid entry for {pid!r}")
        p_doc = protos[pid]
        if p_doc.get("overall_verdict") not in VALID_VERDICTS:
            raise ValueError(f"receipt.prototypes[{pid!r}] invalid overall_verdict: {p_doc.get('overall_verdict')!r}")
        if p_doc.get("axis") not in EIGHT_MATH_AXES:
            raise ValueError(f"receipt.prototypes[{pid!r}] invalid axis: {p_doc.get('axis')!r}")
    return protos


def _extract_wave1_summary(receipt: dict[str, Any]) -> list[dict[str, Any]]:
    protos = receipt["prototypes"]
    p125 = protos["wave1_125_dependent_rounding"]
    p325 = protos["wave1_325_stability_cert"]
    p097 = protos["wave1_097_discrepancy_quant"]
    pmoe = protos["wave1_routing_topk_lab"]

    return [
        {
            "prototype_id": "wave1_125_dependent_rounding",
            "module": "tools/sandrune/design_space/dependent_rounding.py",
            "axis": p125["axis"],
            "pr_track": "PR #17 Prep (Track B.2)",
            "pre_registered_bar": p125["pre_registered_bar"],
            "verdict": p125["overall_verdict"],
            "key_metrics": {
                "runs": [
                    {
                        "regime": r["regime"],
                        "bits": r["bits"],
                        "pdr_conservation_rate": r["pdr_conservation_rate"],
                        "pdr_iso_mse_gain_vs_rtn_pct": r["pdr_iso_mse_gain_vs_rtn_pct"],
                        "pdr_smooth_mse_gain_vs_rtn_pct": r["pdr_smooth_mse_gain_vs_rtn_pct"],
                        "pdr_smooth_mse_gain_vs_isr_pct": r["pdr_smooth_mse_gain_vs_isr_pct"],
                        "pdr_cos_err_gain_vs_rtn_pct": r["pdr_cos_err_gain_vs_rtn_pct"],
                        "pdr_cos_err_gain_vs_isr_pct": r["pdr_cos_err_gain_vs_isr_pct"],
                        "verdict": r["verdict"],
                    }
                    for r in p125["runs"]
                ]
            },
        },
        {
            "prototype_id": "wave1_325_stability_cert",
            "module": "tools/sandrune/design_space/stability_cert.py",
            "axis": p325["axis"],
            "pr_track": "PR #17 Prep (Track B.2)",
            "pre_registered_bar": p325["pre_registered_bar"],
            "verdict": p325["overall_verdict"],
            "key_metrics": {
                "gdn_contraction_verified": p325["surfaces"][0]["contraction_envelope_verified"],
                "gdn_blowup_detected": p325["surfaces"][0]["blowup_boundary_detected"],
                "kloop_crouzeix_violations": p325["surfaces"][1]["crouzeix_bound_violations"],
                "kloop_regimes": [
                    {
                        "regime": reg["regime"],
                        "W_Phi_lower": reg["W_Phi_lower"],
                        "W_Phi_upper": reg["W_Phi_upper"],
                        "rho_Phi": reg["rho_Phi"],
                        "norm_Phi_T1": reg["norm_Phi_T1"],
                        "is_asymptotically_stable": reg["is_asymptotically_stable"],
                        "is_crouzeix_power_bounded": reg["is_crouzeix_power_bounded"],
                        "is_norm_contractive": reg["is_norm_contractive"],
                        "peak_empirical_norm": reg["peak_empirical_norm"],
                        "verdict": reg["verdict"],
                    }
                    for reg in p325["surfaces"][1]["regimes"]
                ],
            },
        },
        {
            "prototype_id": "wave1_097_discrepancy_quant",
            "module": "tools/sandrune/design_space/discrepancy_quant.py",
            "axis": p097["axis"],
            "pr_track": "PR #17 Prep (Track B.2)",
            "pre_registered_bar": p097["pre_registered_bar"],
            "verdict": p097["overall_verdict"],
            "key_metrics": {
                "runs": [
                    {
                        "regime": r["regime"],
                        "bits": r["bits"],
                        "gsw_proj_reduction_vs_rtn_pct": r["gsw_proj_reduction_vs_rtn_pct"],
                        "gsw_proj_reduction_vs_greedy_pct": r["gsw_proj_reduction_vs_greedy_pct"],
                        "gsw_l2_ratio_vs_rtn": r["gsw_l2_ratio_vs_rtn"],
                        "verdict": r["verdict"],
                    }
                    for r in p097["runs"]
                ]
            },
        },
        {
            "prototype_id": "wave1_routing_topk_lab",
            "module": "tools/sandrune/design_space/routing_topk_lab.py",
            "axis": pmoe["axis"],
            "pr_track": "PR #17 Prep (Track B.2)",
            "pre_registered_bar": pmoe["pre_registered_bar"],
            "verdict": pmoe["overall_verdict"],
            "key_metrics": {
                "configs": [
                    {
                        "n_experts": cfg["n_experts"],
                        "n_passes": cfg["n_passes"],
                        "sinkhorn_gate_pass": cfg["sinkhorn_2switch_gate_pass"],
                        "expander_deepselect_gate_pass": cfg["expander_deepselect_gate_pass"],
                        "verdict": cfg["verdict"],
                    }
                    for cfg in pmoe["runs"]
                ]
            },
        },
    ]


def build_design_space_matrix(receipt: dict[str, Any]) -> dict[str, Any]:
    """Build the MECE 8-axis + PURE_MATH_NON_TRANSFERABLE ledger linked to verified wave1_receipt."""
    protos = _verify_receipt_digest_and_structure(receipt)

    mece_axes: list[dict[str, Any]] = [
        {
            "axis_id": "AXIS_1_SUB4BIT_QUANT_AND_DISCREPANCY",
            "title": "Sub-4-Bit Quantization, FWHT Rotation & Discrepancy Rounding",
            "domain": "1-4 bit block encodings, SoA superblocks, FWHT preconditioning, dependent & discrepancy rounding.",
            "items": [
                {
                    "item_id": "q1_0_sb8_popcnt",
                    "pr": "PR #4 / v0.5",
                    "status": "implemented",
                    "artifact": "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q1_0_pc.comp",
                    "summary": "Zero-pcw two's-complement bit-plane popcount matvec on 144B SB8 blocks.",
                },
                {
                    "item_id": "v07_soa_fwht_h64",
                    "pr": "PR #7 / PR #8 / PR #11",
                    "status": "implemented",
                    "artifact": "tools/sandrune/verify_fwht_kq.py",
                    "summary": (
                        "Cross-vendor Q4_0_SB8, IQ4_NL_SB8, MXFP4_SB16 SoA + H64 FWHT "
                        "(binary-transform families #076, #130, #179, #238, #379; not #005 Catalan)."
                    ),
                },
                {
                    "item_id": "m3_skvp_v1",
                    "pr": "PR #10",
                    "status": "implemented",
                    "artifact": "tools/sandrune/m3_geom_kv/codecs.py",
                    "summary": "Equilibrated geometric KV SKVP v1 and SPH3/2 codecs.",
                },
                {
                    "item_id": "wave1_125_dependent_rounding",
                    "pr": "PR #17 Prep (Track B.2)",
                    "status": f"wave1_{protos['wave1_125_dependent_rounding']['overall_verdict'].lower()}",
                    "artifact": "tools/sandrune/design_space/dependent_rounding.py",
                    "summary": "Theorem #125 Paired Pipage Dependent Rounding vs RTN and ISR.",
                },
                {
                    "item_id": "wave1_097_discrepancy_quant",
                    "pr": "PR #17 Prep (Track B.2)",
                    "status": f"wave1_{protos['wave1_097_discrepancy_quant']['overall_verdict'].lower()}",
                    "artifact": "tools/sandrune/design_space/discrepancy_quant.py",
                    "summary": (
                        "Deterministic discrepancy-minimization heuristic (regularized LS + minimax pivot step) "
                        "inspired by #097 / DiscQuant vs RTN and GreedySequential."
                    ),
                },
            ],
            "wave1_candidates": ["wave1_125_dependent_rounding", "wave1_097_discrepancy_quant"],
            "pre_registered_gate": "100% conservation/bounds; >=5% smooth probe MSE gain (#125) and >=25% worst-proj reduction vs RTN (#097).",
        },
        {
            "axis_id": "AXIS_2_LINEAR_RNN_GDN_AND_LOOP_STABILITY",
            "title": "Linear RNN / GDN / KDA & Recurrent .kloop Stability",
            "domain": "Gated Delta Net chunked WY solves, Schur contraction certificates, and Crouzeix numerical-radius bounds.",
            "items": [
                {
                    "item_id": "gdn_slm_prefill",
                    "pr": "PR #12",
                    "status": "implemented",
                    "artifact": "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp",
                    "summary": "Beat 3 GDN SLM prefill shader.",
                },
                {
                    "item_id": "gdn_chunk_16_oracle",
                    "pr": "PR #14",
                    "status": "implemented",
                    "artifact": "tools/sandrune/gdn_chunk_oracle.py",
                    "summary": "Chunk-16 FlashKDA numerical oracle matching AGX 0x6f 8x8x8 tiling.",
                },
                {
                    "item_id": "wave1_325_stability_cert",
                    "pr": "PR #17 Prep (Track B.2)",
                    "status": f"wave1_{protos['wave1_325_stability_cert']['overall_verdict'].lower()}",
                    "artifact": "tools/sandrune/design_space/stability_cert.py",
                    "summary": "Theorem #325 GDN Schur contraction + Crouzeix W(A) .kloop T-pass diagnostic.",
                },
            ],
            "wave1_candidates": ["wave1_325_stability_cert"],
            "pre_registered_gate": (
                "Exact |g|*max(1,|1-beta|) <= 1+tol certification and 0 Crouzeix bound violations "
                "using certified w_upper across T=1..16."
            ),
        },
        {
            "axis_id": "AXIS_3_MOE_ROUTING_AND_CAPACITY_BALANCE",
            "title": "MoE Top-K Routing, Cross-Pass Repulsion & Capacity Balance",
            "domain": "Sparse gate selection, cumulative loop repulsion, Sinkhorn 2-switch repair, expander masks, and DeepSelect.",
            "items": [
                {
                    "item_id": "minicpm5_loop_repulsion",
                    "pr": "v0.5 / v0.6",
                    "status": "implemented",
                    "artifact": "src/models/minicpm5-moe.cpp",
                    "summary": "MINICPM5_LOOP_REPULSION_BETA and per-layer MINICPM5_LAYER_K_SCHEDULE.",
                },
                {
                    "item_id": "wave1_routing_topk_lab",
                    "pr": "PR #17 Prep (Track B.2)",
                    "status": f"wave1_{protos['wave1_routing_topk_lab']['overall_verdict'].lower()}",
                    "artifact": "tools/sandrune/design_space/routing_topk_lab.py",
                    "summary": "4-router Zipf benchmark: topk_baseline vs cumulative_repulsion vs #113 Sinkhorn vs #131+DeepSelect.",
                },
            ],
            "wave1_candidates": ["wave1_routing_topk_lab"],
            "pre_registered_gate": "0 capacity violations + max/mean <= 1.05 + utility >= 0.80 (#113); <0.75x imbalance + k_eff < top_k + utility >= 0.75 (#131+DeepSelect).",
        },
        {
            "axis_id": "AXIS_4_SPECULATIVE_MTP_AND_SCHEDULING",
            "title": "Speculative Multi-Token Prediction (MTP) & Draft Scheduling",
            "domain": "TVD rejection-sampling bounds, vocabulary-tail truncation, and variable-length draft tree scheduling.",
            "items": [
                {
                    "item_id": "mtp_varlen_scheduler",
                    "pr": "PR #14",
                    "status": "implemented",
                    "artifact": "tools/sandrune/mtp_varlen_scheduler.py",
                    "summary": "Variable-length MTP draft scheduler with deterministic replay receipt.",
                },
                {
                    "item_id": "mtp_tvd_vocab_tail_audit",
                    "pr": "PR #15",
                    "status": "implemented",
                    "artifact": "tools/sandrune/mtp_tvd_audit.py",
                    "summary": "Gemma4 TVD distillation & QWEN4_MTP_VOCAB_LIMIT tail audit (commit 4cfab37).",
                },
            ],
            "wave1_candidates": [],
            "pre_registered_gate": ">= +10.0% relative expected accepted draft tokens across all splits.",
        },
        {
            "axis_id": "AXIS_5_GPU_TILE_LAYOUT_AND_GF2_ALGEBRA",
            "title": "GPU Cooperative Matrix Tiling, GF(2) Swizzles & Schedule Search",
            "domain": "AGX 0x6f / KHR_coopmat tile geometry, GF(2) bank-conflict swizzles, and MAP-Elites island search.",
            "items": [
                {
                    "item_id": "evolve_gf2_map_elites",
                    "pr": "PR #5",
                    "status": "implemented",
                    "artifact": "tools/sandrune/evolve/gf2_layout.py",
                    "summary": "GF(2) layout search, constrained MAP-Elites, and Kill Gate.",
                },
                {
                    "item_id": "sandrune_evolve_islands",
                    "pr": "PR #14",
                    "status": "implemented",
                    "artifact": "tools/sandrune/sandrune_evolve.py",
                    "summary": "Island evolution archive & deterministic replay receipt.",
                },
                {
                    "item_id": "evolve_v2_unseen_chip_track",
                    "pr": "PR #16 (Track B.1)",
                    "status": "planned",
                    "artifact": "tools/sandrune/sandrune_evolve.py",
                    "summary": "Reserved Track B.1 unseen-chip schedule bootstrap track preceding PR #17.",
                },
            ],
            "wave1_candidates": [],
            "pre_registered_gate": "0 TG-SRAM bank conflicts / spills + verified outperformance over stock tile baseline.",
        },
        {
            "axis_id": "AXIS_6_FORMAL_VERIFICATION_AND_COMPILER_CERTS",
            "title": "Formal Verification, SPIR-V Symbolic Proofs & Event Order Certs",
            "domain": "Z3 bit-domain/FP16 equivalence, zero-search SPIR-V certificate checking, and event-order verifiers.",
            "items": [
                {
                    "item_id": "verify_formal_suite",
                    "pr": "v0.6 / PR #6",
                    "status": "implemented",
                    "artifact": "tools/sandrune/verify_formal.py",
                    "summary": "14/14 formal verification suite (Z3, BFS model checker, SymPy, Hypothesis).",
                },
                {
                    "item_id": "spirv_cert_and_event_verifiers",
                    "pr": "PR #14",
                    "status": "implemented",
                    "artifact": "tools/sandrune/verify_spirv/cert_checker.py",
                    "summary": "Standalone SPIR-V proof-record checker & barrier/event verifier.",
                },
            ],
            "wave1_candidates": [],
            "pre_registered_gate": "Zero-search deterministic pass/fail certificate verification with sound symbolic bounds.",
        },
        {
            "axis_id": "AXIS_7_ATTENTION_SOFTMAX_AND_LONG_CONTEXT",
            "title": "FlashAttention, Online Softmax Geometry & Offload Tiers",
            "domain": "FlashAttention cooperative/scalar kernels, geometric KV norms, and zero-VRAM CPU Engram tables.",
            "items": [
                {
                    "item_id": "fa_coopmat_and_scalar",
                    "pr": "PR #12",
                    "status": "implemented",
                    "artifact": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
                    "summary": "Honeykrisp coopmat FA + NVIDIA scalar FA improvements.",
                },
                {
                    "item_id": "kyanite_engram_v2_cpu",
                    "pr": "v0.5",
                    "status": "implemented",
                    "artifact": "src/models/kyanite_engram_v2.hpp",
                    "summary": "Zero-VRAM CPU-resident .keng lookup runtime.",
                },
            ],
            "wave1_candidates": [],
            "pre_registered_gate": "Exact online softmax invariance and bounded attention relative error.",
        },
        {
            "axis_id": "AXIS_8_SYSTEMS_CONTROL_PLANE_AND_MEMORY_BOUNDS",
            "title": "Systems Control Plane, UMA Zero-Bounce & Memory Guardrails",
            "domain": "UMA posix_fadvise streaming, atomic VkPipelineCache, cgroup limits, and pre-PR lint gates.",
            "items": [
                {
                    "item_id": "uma_fadvise_and_atomic_cache",
                    "pr": "v0.5 / v0.6",
                    "status": "implemented",
                    "artifact": "src/llama-model-loader.cpp",
                    "summary": "POSIX_FADV_DONTNEED zero-bounce UMA and race-free atomic VkPipelineCache.",
                },
                {
                    "item_id": "sandrune_preflight_guardrails",
                    "pr": "PR #2 / v0.6",
                    "status": "implemented",
                    "artifact": "tools/sandrune/preflight_check.py",
                    "summary": "Pre-PR formal, pyflakes, dash, version, and ASCII checks.",
                },
            ],
            "wave1_candidates": [],
            "pre_registered_gate": "55/55 reachable pipeline cache states safe; strict CLI validation and cgroup bounds.",
        },
        {
            "axis_id": NON_TRANSFERABLE_CATEGORY,
            "title": "Pure-Math Non-Transferable Constructions (Explicitly Excluded)",
            "domain": "Asymptotic or infinite-precision mathematical constructions that cannot transfer to finite FP16/GPU/UMA hardware.",
            "items": [
                {
                    "item_id": "non_transferable_galactic_matmul",
                    "pr": "N/A",
                    "status": "excluded",
                    "artifact": "N/A",
                    "summary": "Asymptotic omega<2.372 fast matrix multiplication (galactic constants incompatible with BM<=128 SRAM tiles).",
                },
                {
                    "item_id": "non_transferable_real_ram_exact_pivoting",
                    "pr": "N/A",
                    "status": "excluded",
                    "artifact": "N/A",
                    "summary": "Infinite-precision real-RAM unguarded pivoting (violates FP16 saturation / GPU subnormal contracts).",
                },
                {
                    "item_id": "non_transferable_uncoalesced_random_lsh",
                    "pr": "N/A",
                    "status": "excluded",
                    "artifact": "N/A",
                    "summary": "Unstructured pointer-chasing LSH tables (breaks sequential 128-bit uvec4 GPU/UMA coalescing).",
                },
            ],
            "wave1_candidates": [],
            "pre_registered_gate": "Excluded unless finite-precision stability and O(1)/coalesced hardware memory access are demonstrated.",
        },
    ]

    wave1_summaries = _extract_wave1_summary(receipt)
    composition = _build_composition_matrix()

    # Validate MECE invariants before returning
    axis_ids = [ax["axis_id"] for ax in mece_axes]
    expected_ids = list(EIGHT_MATH_AXES) + [NON_TRANSFERABLE_CATEGORY]
    if axis_ids != expected_ids:
        raise ValueError(f"MECE axes mismatch: {axis_ids} != {expected_ids}")

    seen_item_ids: set[str] = set()
    for ax in mece_axes:
        for item in ax["items"]:
            iid = item["item_id"]
            if iid in seen_item_ids:
                raise ValueError(f"Duplicate item_id across MECE axes: {iid}")
            seen_item_ids.add(iid)

    for summary in wave1_summaries:
        if summary["verdict"] not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict {summary['verdict']!r} for {summary['prototype_id']}")
        if summary["axis"] not in EIGHT_MATH_AXES:
            raise ValueError(f"Wave 1 prototype {summary['prototype_id']} mapped to invalid axis {summary['axis']!r}")

    matrix_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "track": "Track B.2 (PR #17 Prep)",
        "base_commit": BASE_COMMIT,
        "wave1_receipt_sha256": receipt["payload_sha256"],
        "mece_axes": mece_axes,
        "wave1_prototypes": wave1_summaries,
        "composition_matrix": composition,
        "mece_validation": {
            "axis_count": len(EIGHT_MATH_AXES),
            "non_transferable_present": True,
            "total_categories": len(mece_axes),
            "unique_item_count": len(seen_item_ids),
            "duplicate_items": 0,
            "symmetric_composition_verified": True,
        },
    }
    validate_no_nonfinite_recursive(matrix_doc, "design_space_matrix")
    return matrix_doc


def _atomic_write_ascii(target_path: Path, text: str) -> None:
    """
    Atomically write strict ASCII text to target_path via a hidden same-directory
    temp file (.<name>.tmp.<pid>), flush + os.fsync(), and os.replace().
    Cleans up the temp file on any write/sync/replace failure.
    """
    raw = text.encode("ascii")
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def write_artifacts(out_dir: Path = DEFAULT_DIR) -> tuple[Path, Path]:
    """
    Generate and write wave1_receipt.json and design_space_matrix.json.

    Consistency contract:
      - Each individual file is replaced atomically via a hidden same-directory
        temp file (temp + flush + os.fsync + os.replace), preventing torn/partial
        JSON writes and cleaning up orphan temp files on failure.
      - Cross-file replacement across wave1_receipt.json and design_space_matrix.json
        is NOT a cross-file OS atomic transaction: a failure between the two
        os.replace() calls leaves an inconsistent pair on disk.
      - Cross-file consistency is authenticated via wave1_receipt_sha256 and
        detected fail-closed by verify_artifacts() (byte-for-byte pair match),
        with deterministic recovery by re-running `matrix.py --write-artifacts`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = build_wave1_receipt()
    matrix_doc = build_design_space_matrix(receipt)

    receipt_text = serialize_json_strict(receipt)
    matrix_text = serialize_json_strict(matrix_doc)

    receipt_path = out_dir / RECEIPT_FILENAME
    matrix_path = out_dir / MATRIX_FILENAME
    _atomic_write_ascii(receipt_path, receipt_text)
    _atomic_write_ascii(matrix_path, matrix_text)
    return matrix_path, receipt_path


def verify_artifacts(out_dir: Path = DEFAULT_DIR) -> tuple[bool, list[str]]:
    """
    Regenerate receipt & matrix in memory and verify exact raw byte-for-byte match
    against on-disk JSON artifacts (rejecting CRLF or whitespace tampering) plus
    MECE and composition invariants.
    """
    errors: list[str] = []
    receipt_path = out_dir / RECEIPT_FILENAME
    matrix_path = out_dir / MATRIX_FILENAME
    if not receipt_path.is_file():
        errors.append(f"Missing artifact: {receipt_path}")
    if not matrix_path.is_file():
        errors.append(f"Missing artifact: {matrix_path}")
    if errors:
        return False, errors

    expected_receipt = build_wave1_receipt()
    expected_matrix = build_design_space_matrix(expected_receipt)
    expected_receipt_bytes = serialize_json_strict(expected_receipt).encode("ascii")
    expected_matrix_bytes = serialize_json_strict(expected_matrix).encode("ascii")

    disk_receipt_bytes = receipt_path.read_bytes()
    disk_matrix_bytes = matrix_path.read_bytes()

    if disk_receipt_bytes != expected_receipt_bytes:
        errors.append(f"{RECEIPT_FILENAME} differs byte-for-byte from deterministic regeneration")
    if disk_matrix_bytes != expected_matrix_bytes:
        errors.append(f"{MATRIX_FILENAME} differs byte-for-byte from deterministic regeneration")

    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes Design-Space Wave 1 Matrix & Receipt Tool")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-artifacts", action="store_true", help="Generate and write JSON artifacts")
    mode.add_argument("--verify-only", action="store_true", help="Verify on-disk artifacts byte-for-byte")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR, help="Target artifact directory")
    args = ap.parse_args(argv)

    if args.write_artifacts:
        m_path, r_path = write_artifacts(args.out_dir)
        ok, errs = verify_artifacts(args.out_dir)
        if not ok:
            for err in errs:
                print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        print(f"[PASS] Wrote & verified {m_path} and {r_path}")
        return 0

    ok, errs = verify_artifacts(args.out_dir)
    if not ok:
        for err in errs:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print(f"[PASS] Verified {args.out_dir / MATRIX_FILENAME} and {args.out_dir / RECEIPT_FILENAME} byte-for-byte")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
