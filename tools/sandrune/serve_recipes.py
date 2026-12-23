#!/usr/bin/env python3
"""
Versioned, receipt-backed per-model/per-device serve recipes (TP-05 / SV-13).

A recipe binds the serve levers SandRunes already ships (quant, KV policy, drafter /
draft-vocab cap, MoE cache, slots/batch/ubatch, context policy) to one target device
profile and one flagship model family. Every lever carries an explicit receipt status:

  receipted       a recorded throughput (A/B or symmetric ABBA) or KLD receipt backs the value
  unreceipted     no receipt exists; the lever stays at its SV-01 safe default
  not_applicable  the lever does not apply to this device/model (0x6f off Apple, MoE cache on
                  a dense model, experts fully resident)
  fallback        synthetic recipe used when no receipt-backed recipe matches the model/device

Labels are explicit and never inferred:

  lossless    every applied lever is lossless (f16 KV, no quality-affecting knob)
  kld_gated   at least one lever is lossy (quantized KV); it is only promoted behind a PASS
              verdict from roofline_ceiling.evaluate_quality_gate. A missing or failing metric
              fails closed: the recipe is never applied automatically and is refused when named.

Memory is checked at the worst case ``ctx x slots`` (every slot holding the full context)
against the host's safe serve budget, so a 16 GiB UMA host cannot OOM. Throughput receipts
were recorded at bench depth 0 (or the stated depth) and are reported as such; the roofline
estimate for the planned context comes from the coupled W/K/A roof when a catalog anchor exists.

The shipped kld_gated candidates record the runtime KLD/PPL receipts that exist today. None
carries a NIAH receipt, so none is promotable until that metric is recorded on hardware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

import roofline_ceiling as rc

RECIPE_SCHEMA_VERSION = "sandrune.serve.recipes.v1"
RECIPE_REGISTRY_VERSION = 1
RECIPE_LABELS: tuple[str, ...] = ("lossless", "kld_gated")
RECEIPT_STATUSES: tuple[str, ...] = ("receipted", "unreceipted", "not_applicable", "fallback")
SELECTION_STATUSES: tuple[str, ...] = ("receipted", "policy", "fallback")
FALLBACK_RECIPE_ID = "fallback-sv01-defaults"

RECIPE_DEVICE_IDS: tuple[str, ...] = (
    "m1pro_hk_0x6f",
    "m4_metal",
    "steamdeck_rdna2",
    "rtx2060_maxq",
    "intel_gen9",
)
RECIPE_DEVICE_BACKENDS: dict[str, str] = {
    "m1pro_hk_0x6f": "apple_linux_vk",
    "m4_metal": "apple_metal",
    "steamdeck_rdna2": "amd_vk",
    "rtx2060_maxq": "nvidia_vk",
    "intel_gen9": "intel_vk",
}
CTX_LADDER: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
DEFAULT_UBATCH = 128
LEVER_ORDER: tuple[str, ...] = ("quant", "kv", "coopmat", "draft", "moe_cache", "slots_batch_ubatch", "context")


class RecipeError(ValueError):
    """Raised for invalid recipe registries, refusals, and memory-guard failures."""


@dataclass(frozen=True)
class QualityReceipt:
    """One recorded KLD / PPL / NIAH measurement (None = metric not recorded)."""

    track: str
    kld: float | None
    ppl_delta_pct: float | None
    niah: float | None
    source: str


@dataclass(frozen=True)
class ThroughputReceipt:
    """One recorded pp512 / tg64 throughput receipt for (device, model, kv, coopmat)."""

    id: str
    source: str
    device: str
    model: str
    kv: str
    coopmat: bool
    depth: int
    pp512_tps: float | None
    tg64_tps: float | None


@dataclass
class ServeRecipe:
    id: str
    version: int
    device: str
    label: str
    models: tuple[str, ...]
    match: tuple[tuple[str, ...], ...]
    exclude: tuple[str, ...]
    quant: str
    kv_type: str
    coopmat: bool
    ctx: int
    ctx_overflow: str
    parallel: int
    batch: int | None
    ubatch: int | None
    draft_vocab_limit: int | None
    moe_cache_mib: int | None
    moe_cache_cpu_share: float | None
    cache_ram: str | None
    quality: QualityReceipt | None
    throughput: tuple[ThroughputReceipt, ...]
    receipt_status: dict[str, str]
    summary: str
    note: str = ""


@dataclass
class RecipeSelection:
    recipe: ServeRecipe | None
    status: str
    reason: str
    device_id: str | None
    gate: dict[str, Any] | None = None
    model_matched: bool = True


def _st(status: str, text: str) -> str:
    return f"{status}: {text}"


# ---
# Receipts. Throughput numbers are copied verbatim from the cited public tables; the
# `depth` is the llama-bench depth the row was recorded at (0 unless stated).
# ---
_BENCH_V080 = "BENCHMARKS.md v0.8.0 scorecard"
_BENCH_MID = "BENCHMARKS.md mid-December multi-driver matrix"
_PHASE2 = "docs/sandrune/M3-GEOMETRIC-KV-PHASE2-REPORT.md"


def _tp(rid, source, device, model, kv, coopmat, depth, pp, tg):
    return ThroughputReceipt(rid, source, device, model, kv, coopmat, depth, pp, tg)


SERVE_RECIPES: tuple[ServeRecipe, ...] = (
    # --- Apple M1 Pro 16 GiB, Linux Honeykrisp 0x6f -------------------------------------------
    ServeRecipe(
        id="m1pro-qwen3-4b-q4km-0x6f-f16", version=1, device="m1pro_hk_0x6f", label="lossless",
        models=("qwen3_4b_q4_k_m",),
        match=(("qwen3-4b",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="f16", coopmat=True, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m1pro-0x6f-qwen3-4b-q4km", f"{_BENCH_V080} s1 (0x6f coopmat, 08f1c76)", "m1pro_hk_0x6f",
                "Qwen3-4B-Instruct Q4_K_M", "f16", True, 0, 390.37, 31.00),
            _tp("bench-v080-m1pro-scalar-qwen3-4b-q4km", f"{_BENCH_V080} s1 (stock Mesa scalar, 08f1c76)", "m1pro_hk_0x6f",
                "Qwen3-4B-Instruct Q4_K_M", "f16", False, 0, 217.26, 30.59),
        ),
        receipt_status={
            "quant": _st("receipted", "Qwen3-4B-Instruct Q4_K_M 2.32 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; docs/sandrune/M3-GEOMETRIC-KV-PHASE1-REPORT.md 3.1 shows q4_0/iq4_nl KV exceed the Qwen3-4B KLD gate, so KV stays lossless f16"),
            "coopmat": _st("receipted", "0x6f pp512 390.37 vs scalar 217.26 t/s (2.42x); tg64 +1.3%"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained (-np 1, -b 512 AC / 256 battery, -ub 128)"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the budget"),
        },
        summary="Qwen3-4B-Instruct Q4_K_M with 0x6f coopmat prefill and lossless f16 KV on 16 GiB UMA.",
    ),
    ServeRecipe(
        id="m1pro-minicpm5-15b-iq4xs-0x6f-f16", version=1, device="m1pro_hk_0x6f", label="lossless",
        models=("minicpm5_15b_a2p5b_iq4_xs",),
        match=(("minicpm5", "minicpm-5"), ("iq4_xs", "iq4xs")),
        exclude=(),
        quant="IQ4_XS", kv_type="f16", coopmat=True, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m1pro-0x6f-minicpm5-iq4xs", f"{_BENCH_V080} s1 (0x6f coopmat, 08f1c76)", "m1pro_hk_0x6f",
                "MiniCPM5-15B-A2.5B IQ4_XS", "f16", True, 0, 414.81, 32.67),
            _tp("bench-v080-m1pro-scalar-minicpm5-iq4xs", f"{_BENCH_V080} s1 (stock Mesa scalar, 08f1c76)", "m1pro_hk_0x6f",
                "MiniCPM5-15B-A2.5B IQ4_XS", "f16", False, 0, 205.21, 31.61),
        ),
        receipt_status={
            "quant": _st("receipted", "MiniCPM5-15B-A2.5B IQ4_XS 8.03 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; 16k f16 KV is 0.44 GiB so quantized KV is not needed"),
            "coopmat": _st("receipted", "0x6f pp512 414.81 vs scalar 205.21 t/s (2.17x)"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "8.03 GiB fits fully resident; no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained; --moe-k width escalation has no ABBA receipt and is not applied"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="MiniCPM5-15B-A2.5B IQ4_XS with 0x6f coopmat prefill and lossless f16 KV on 16 GiB UMA.",
    ),
    ServeRecipe(
        id="m1pro-qwen4-35b-a3b-iq2xxs-0x6f-f16", version=1, device="m1pro_hk_0x6f", label="lossless",
        models=("qwen4_35b_a3b_iq2_xxs",),
        match=(("qwen4-35b-a3b",), ("iq2xxs", "iq2_xxs")),
        exclude=(),
        quant="IQ2_XXS", kv_type="f16", coopmat=True, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m1pro-0x6f-qwen4-35b-iq2xxs", f"{_BENCH_V080} s1 (0x6f coopmat, 08f1c76)", "m1pro_hk_0x6f",
                "Qwen4-35B-A3B IQ2_XXS-192E", "f16", True, 0, 231.49, 20.15),
            _tp("bench-v080-m1pro-scalar-qwen4-35b-iq2xxs", f"{_BENCH_V080} s1 (stock Mesa scalar, 08f1c76)", "m1pro_hk_0x6f",
                "Qwen4-35B-A3B IQ2_XXS-192E", "f16", False, 0, 128.73, 19.58),
        ),
        receipt_status={
            "quant": _st("receipted", "Qwen4-35B-A3B IQ2_XXS-192E 10.26 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; 16k f16 KV is 0.31 GiB (tiny-KV lossless rule)"),
            "coopmat": _st("receipted", "0x6f pp512 231.49 vs scalar 128.73 t/s (2.03x)"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "10.27 GiB fits fully resident; no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained; --moe-k width escalation has no ABBA receipt and is not applied"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="Qwen4-35B-A3B IQ2_XXS-192E fully on GPU with 0x6f coopmat prefill and lossless f16 KV on 16 GiB UMA.",
    ),
    ServeRecipe(
        id="m1pro-bonsai-27b-q1-0-0x6f-f16", version=1, device="m1pro_hk_0x6f", label="lossless",
        models=("bonsai_27b_q1_0",),
        match=(("bonsai",), ("q1_0",)),
        exclude=(),
        quant="Q1_0", kv_type="f16", coopmat=True, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m1pro-0x6f-bonsai-q1-0", f"{_BENCH_V080} s1 (0x6f coopmat, 08f1c76)", "m1pro_hk_0x6f",
                "Bonsai-27B Q1_0", "f16", True, 0, 61.99, 16.77),
            _tp("bench-v080-m1pro-stock-bonsai-q1-0", f"{_BENCH_V080} s1 (stock Mesa, 08f1c76)", "m1pro_hk_0x6f",
                "Bonsai-27B Q1_0", "f16", False, 0, 46.69, 15.75),
        ),
        receipt_status={
            "quant": _st("receipted", "Bonsai-27B Q1_0 3.53 GiB row (1-bit popcount weights are the model file, not a recipe lever)"),
            "kv": _st("receipted", "f16 KV at bench depth 0; no KLD receipt for q8_0 KV on Bonsai, so KV stays lossless f16"),
            "coopmat": _st("receipted", "0x6f pp512 61.99 vs stock 46.69 t/s (+32.8%); tg64 16.77 vs 15.75"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the budget"),
        },
        summary="Bonsai-27B Q1_0 with 0x6f coopmat prefill and lossless f16 KV on 16 GiB UMA.",
    ),
    ServeRecipe(
        id="m1pro-lfm3-1p7b-q4km-0x6f-f16", version=1, device="m1pro_hk_0x6f", label="lossless",
        models=("lfm3_1p7b_q4_k_m",),
        match=(("lfm3",), ("1.7b",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="f16", coopmat=True, ctx=65536, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-mid-m1pro-0x6f-lfm3-1p7b", f"{_BENCH_MID} (e3b5c8f, 0x6f)", "m1pro_hk_0x6f",
                "LFM3-1.7B Q4_K_M", "f16", True, 0, 957.39, 58.61),
            _tp("bench-mid-m1pro-stock-lfm3-1p7b", f"{_BENCH_MID} (e3b5c8f, stock Mesa)", "m1pro_hk_0x6f",
                "LFM3-1.7B Q4_K_M", "f16", False, 0, 417.42, 60.76),
        ),
        receipt_status={
            "quant": _st("receipted", "LFM3-1.7B Q4_K_M 1.02 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; 64k f16 KV is 0.50 GiB so quantized KV is not needed"),
            "coopmat": _st("receipted", "0x6f pp512 957.39 vs stock 417.42 t/s (2.29x)"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 65536 whose worst-case ctx x slots fits the budget"),
        },
        summary="LFM3-1.7B Q4_K_M with 0x6f coopmat prefill and lossless f16 KV at 64k context on 16 GiB UMA.",
    ),
    ServeRecipe(
        id="m1pro-lfm3-1p7b-q4km-0x6f-iq4nl-kld", version=1, device="m1pro_hk_0x6f", label="kld_gated",
        models=("lfm3_1p7b_q4_k_m",),
        match=(("lfm3",), ("1.7b",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="iq4_nl", coopmat=True, ctx=65536, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None,
        quality=QualityReceipt(
            track="default", kld=0.014328, ppl_delta_pct=1.0301, niah=None,
            source=f"{_PHASE2} 2.2 Gate 3 (AGX 0x6f, held-out -c 2048): iq4_nl Mean KLD 0.014328, PPL 8.396724 vs f16 8.311152 (+1.03%); NIAH not measured",
        ),
        throughput=(
            _tp("phase2-gate4-agx-lfm3-iq4nl-d0-coopmat", f"{_PHASE2} 2.3 Gate 4 (-d 0 Coopmat, iq4_nl baseline)", "m1pro_hk_0x6f",
                "LFM3-1.7B Q4_K_M", "iq4_nl", True, 0, 755.94, 54.65),
            _tp("phase2-gate4-agx-lfm3-iq4nl-d4096-coopmat", f"{_PHASE2} 2.3 Gate 4 (-d 4096 Coopmat, iq4_nl baseline)", "m1pro_hk_0x6f",
                "LFM3-1.7B Q4_K_M", "iq4_nl", True, 4096, 532.47, 47.56),
        ),
        receipt_status={
            "quant": _st("receipted", "LFM3-1.7B Q4_K_M 1.02 GiB row"),
            "kv": _st("receipted", "iq4_nl (4.50 bpb) KLD/PPL receipt on AGX; NIAH not recorded, so the quality gate fails closed"),
            "coopmat": _st("receipted", "Gate 4 -d 0 Coopmat pp512 755.94 t/s"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 65536 whose worst-case ctx x slots fits the budget"),
        },
        summary="KLD-gated candidate: uniform iq4_nl KV on LFM3-1.7B Q4_K_M with 0x6f coopmat (not promotable until NIAH is recorded).",
        note="Gate 3 records KLD and PPL only; ppl_delta_pct +1.03% is also above the 1.0% default threshold. Not promotable.",
    ),
    # --- Apple M4 (Metal / MoltenVK) ---------------------------------------------------------
    ServeRecipe(
        id="m4-minicpm5-15b-iq4xs-f16", version=1, device="m4_metal", label="lossless",
        models=("minicpm5_15b_a2p5b_iq4_xs",),
        match=(("minicpm5", "minicpm-5"), ("iq4_xs", "iq4xs")),
        exclude=(),
        quant="IQ4_XS", kv_type="f16", coopmat=False, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-m4-air-minicpm5-iq4xs-f16", "M4 Air 24G 2-rep Metal receipt (pp694 / tg127, d=0)", "m4_metal",
                "MiniCPM5-15B-A2.5B IQ4_XS (Q8_0 spine)", "f16", False, 0, 479.85, 43.83),
        ),
        receipt_status={
            "quant": _st("receipted", "MiniCPM5-15B-A2.5B IQ4_XS 8.03 GiB row (Q8_0 spine, 2-rep M4 Metal)"),
            "kv": _st("receipted", "lossless f16 KV (0.88 GiB at 32k ctx, 0.44 GiB at 16k ctx)"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path; Metal uses simdgroup_matrix"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "8.03 GiB fits fully resident in 16-24 GiB UMA"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 single-slot default retained (-np 1 avoids MoE active-expert amplification)"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the host budget"),
        },
        summary="MiniCPM5-15B-A2.5B IQ4_XS fully resident on M4 Metal with lossless f16 KV (32k on 24 GiB, 16k on 16 GiB).",
    ),
    ServeRecipe(
        id="m4-qwen4-35b-a3b-iq3xxs-f16", version=1, device="m4_metal", label="lossless",
        models=("qwen4_35b_a3b_iq2_xxs",),
        match=(("qwen4-35b-a3b",), ("iq3xxs", "iq3_xxs")),
        exclude=(),
        quant="IQ3_XXS", kv_type="f16", coopmat=False, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-mid-m4-metal-qwen4-35b-iq3xxs-f16", f"{_BENCH_MID} (e3b5c8f, Metal, f16 d=0; high thermal/paging variance +/-89.56 pp512)", "m4_metal",
                "Qwen4-35B-A3B-GSQ-RCO IQ3_XXS", "f16", False, 0, 185.06, 14.98),
        ),
        receipt_status={
            "quant": _st("receipted", "Qwen4-35B-A3B-GSQ-RCO IQ3_XXS Metal row"),
            "kv": _st("receipted", "f16 KV at depth 0 on Metal; no KLD receipt for quantized KV on this model"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path; Metal uses its own simdgroup_matrix kernels"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "weights fully resident in UMA; CPU-mmap Engram shards are outside the recipe"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="Qwen4-35B-A3B IQ3_XXS on M4 Metal with lossless f16 KV.",
        note="The receipt is for the two-shard GSQ-RCO build whose 20.27 GiB shard 2 holds CPU-resident Engram tables; the memory guard charges every shard, so such a build is refused unless it fits the budget (use --recipe off for SV-01 behaviour).",
    ),
    ServeRecipe(
        id="m4-qwen4-35b-a3b-iq3xxs-q8-0-kld", version=1, device="m4_metal", label="kld_gated",
        models=("qwen4_35b_a3b_iq2_xxs",),
        match=(("qwen4-35b-a3b",), ("iq3xxs", "iq3_xxs")),
        exclude=(),
        quant="IQ3_XXS", kv_type="q8_0", coopmat=False, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m4-air-qwen4-35b-iq3xxs-q8-0", f"{_BENCH_V080} s3 (M4 Air 24G, 08f1c76, q8_0 KV)", "m4_metal",
                "Qwen4-35B-A3B-GSQ-RCO IQ3_XXS", "q8_0", False, 0, 250.50, 22.36),
        ),
        receipt_status={
            "quant": _st("receipted", "Qwen4-35B-A3B-GSQ-RCO IQ3_XXS M4 Air 24G row"),
            "kv": _st("unreceipted", "q8_0 KV throughput receipt exists (250.50 / 22.36 t/s) but no KLD/PPL/NIAH receipt was recorded, so the quality gate fails closed"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "weights fully resident in UMA"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="KLD-gated candidate: q8_0 KV on Qwen4-35B-A3B IQ3_XXS on M4 Metal (not promotable until a quality receipt exists).",
        note="No KLD receipt recorded for this KV policy; refused until one is.",
    ),
    ServeRecipe(
        id="m4-bonsai-27b-q1-0-f16", version=1, device="m4_metal", label="lossless",
        models=("bonsai_27b_q1_0",),
        match=(("bonsai",), ("q1_0",)),
        exclude=(),
        quant="Q1_0", kv_type="f16", coopmat=False, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m4-mini-bonsai-q1-0", f"{_BENCH_V080} s3 (M4 Mac Mini 16G, 08f1c76)", "m4_metal",
                "Bonsai-27B Q1_0", "f16", False, 0, 68.95, 20.30),
        ),
        receipt_status={
            "quant": _st("receipted", "Bonsai-27B Q1_0 M4 Mac Mini 16G row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; no KLD receipt for q8_0 KV on Bonsai"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the budget"),
        },
        summary="Bonsai-27B Q1_0 on M4 Metal with lossless f16 KV.",
    ),
    ServeRecipe(
        id="m4-kg2-2547-q4km-f16", version=1, device="m4_metal", label="lossless",
        models=(),
        match=(("kg2",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="f16", coopmat=False, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-m4-air-kg2-q4km-f16", f"{_BENCH_V080} s3 (M4 Air 24G, 08f1c76, f16 KV)", "m4_metal",
                "kg2-2547 Q4_K_M", "f16", False, 0, 489.17, 54.12),
        ),
        receipt_status={
            "quant": _st("receipted", "kg2-2547 Q4_K_M M4 Air 24G row"),
            "kv": _st("receipted", "f16 KV row (489.17 / 54.12 t/s)"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "no host-resident experts in the receipt"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the budget"),
        },
        summary="kg2-2547 Q4_K_M on M4 Metal with lossless f16 KV (no catalog geometry anchor; roof estimate is n/a).",
    ),
    # --- Steam Deck (AMD Van Gogh RDNA2, RADV) -------------------------------------------------
    ServeRecipe(
        id="steamdeck-qwen4-35b-a3b-iq2xxs-f16", version=1, device="steamdeck_rdna2", label="lossless",
        models=("qwen4_35b_a3b_iq2_xxs",),
        match=(("qwen4-35b-a3b",), ("iq2xxs", "iq2_xxs")),
        exclude=(),
        quant="IQ2_XXS", kv_type="f16", coopmat=False, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-steamdeck-qwen4-35b-iq2xxs", f"{_BENCH_V080} s2 (08f1c76)", "steamdeck_rdna2",
                "Qwen4-35B-A3B IQ2_XXS-192E", "f16", False, 0, 190.82, 23.52),
            _tp("bench-mid-steamdeck-qwen4-35b-iq2xxs", f"{_BENCH_MID} (e3b5c8f, f16 d=0)", "steamdeck_rdna2",
                "Qwen4-35B-A3B IQ2_XXS-192E", "f16", False, 0, 157.68, 21.31),
        ),
        receipt_status={
            "quant": _st("receipted", "Qwen4-35B-A3B IQ2_XXS-192E 10.26 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; 16k f16 KV is 0.31 GiB (tiny-KV lossless rule)"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path; RDNA2 uses RADV integer-dot / fp16 dot2"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "35B MoE 100% on GPU in 16 GB; no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="Qwen4-35B-A3B IQ2_XXS-192E fully on GPU on the Steam Deck with lossless f16 KV.",
    ),
    ServeRecipe(
        id="steamdeck-minicpm5-15b-iq4xs-f16", version=1, device="steamdeck_rdna2", label="lossless",
        models=("minicpm5_15b_a2p5b_iq4_xs",),
        match=(("minicpm5", "minicpm-5"), ("iq4_xs", "iq4xs")),
        exclude=(),
        quant="IQ4_XS", kv_type="f16", coopmat=False, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-steamdeck-minicpm5-iq4xs", f"{_BENCH_V080} s2 (08f1c76)", "steamdeck_rdna2",
                "MiniCPM5-15B-A2.5B IQ4_XS", "f16", False, 0, 291.14, 35.57),
            _tp("bench-mid-steamdeck-minicpm5-iq4xs", f"{_BENCH_MID} (e3b5c8f, f16 d=0)", "steamdeck_rdna2",
                "MiniCPM5-15B-A2.5B IQ4_XS", "f16", False, 0, 286.27, 33.77),
        ),
        receipt_status={
            "quant": _st("receipted", "MiniCPM5-15B-A2.5B IQ4_XS 8.03 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; 16k f16 KV is 0.44 GiB"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "8.03 GiB fits fully resident; no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained; --moe-k width escalation has no ABBA receipt and is not applied"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="MiniCPM5-15B-A2.5B IQ4_XS on the Steam Deck with lossless f16 KV.",
    ),
    ServeRecipe(
        id="steamdeck-qwen4-35b-a3b-iq2xxs-iq4nl-kld", version=1, device="steamdeck_rdna2", label="kld_gated",
        models=("qwen4_35b_a3b_iq2_xxs",),
        match=(("qwen4-35b-a3b",), ("iq2xxs", "iq2_xxs")),
        exclude=(),
        quant="IQ2_XXS", kv_type="iq4_nl", coopmat=False, ctx=16384, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-mid-steamdeck-qwen4-35b-iq2xxs-iq4nl-d4096", f"{_BENCH_MID} Steam Deck 16 GB proof (e3b5c8f, 4K context, iq4_nl KV)", "steamdeck_rdna2",
                "Qwen4-35B-A3B IQ2_XXS-192E", "iq4_nl", False, 4096, 124.23, 18.78),
        ),
        receipt_status={
            "quant": _st("receipted", "Qwen4-35B-A3B IQ2_XXS-192E 10.27 GiB row"),
            "kv": _st("unreceipted", "iq4_nl 4K-context throughput receipt exists (124.23 / 18.78 t/s) but no KLD/PPL/NIAH receipt was recorded, so the quality gate fails closed"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "weights fully resident"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 16384 whose worst-case ctx x slots fits the budget"),
        },
        summary="KLD-gated candidate: iq4_nl KV on Qwen4-35B-A3B IQ2_XXS on the Steam Deck (not promotable until a quality receipt exists).",
        note="No KLD receipt recorded for this KV policy; refused until one is.",
    ),
    # --- NVIDIA RTX 2060 Max-Q 6 GB (Turing DP4A) ---------------------------------------------
    ServeRecipe(
        id="rtx2060-lfm3-1p7b-q4km-f16", version=1, device="rtx2060_maxq", label="lossless",
        models=("lfm3_1p7b_q4_k_m",),
        match=(("lfm3",), ("1.7b",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="f16", coopmat=False, ctx=65536, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(),
        receipt_status={
            "quant": _st("unreceipted", "no end-to-end model receipt on this GPU (kernel receipts only: Q5_K n=1 decode 243.92 GB/s, Q1_0 n=1 3.94x in BENCHMARKS.md); model file kept at Q4_K_M as the safe default"),
            "kv": _st("unreceipted", "lossless f16 KV retained; no KLD receipt on this GPU"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 65536 whose worst-case ctx x slots fits the 6 GB VRAM budget"),
        },
        summary="LFM3-1.7B Q4_K_M with lossless f16 KV on the 6 GB RTX 2060 Max-Q (kernel-receipted device, model t/s is a roof estimate only).",
    ),
    ServeRecipe(
        id="rtx2060-qwen3-4b-q4km-f16", version=1, device="rtx2060_maxq", label="lossless",
        models=("qwen3_4b_q4_k_m",),
        match=(("qwen3-4b",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="f16", coopmat=False, ctx=8192, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(),
        receipt_status={
            "quant": _st("unreceipted", "no end-to-end model receipt on this GPU (kernel receipts only); model file kept at Q4_K_M as the safe default"),
            "kv": _st("unreceipted", "lossless f16 KV retained; no KLD receipt on this GPU"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 8192 whose worst-case ctx x slots fits the 6 GB VRAM budget"),
        },
        summary="Qwen3-4B Q4_K_M with lossless f16 KV on the 6 GB RTX 2060 Max-Q (kernel-receipted device, model t/s is a roof estimate only).",
    ),
    # --- Intel UHD Gen9 (CML GT2, ANV non-DP4A) ------------------------------------------------
    ServeRecipe(
        id="intel-gen9-lfm3-1p7b-q4km-f16", version=1, device="intel_gen9", label="lossless",
        models=("lfm3_1p7b_q4_k_m",),
        match=(("lfm3",), ("1.7b",), ("q4_k_m",)),
        exclude=(),
        quant="Q4_K_M", kv_type="f16", coopmat=False, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-mid-intel-gen9-lfm3-1p7b", f"{_BENCH_MID} (e3b5c8f, ANV)", "intel_gen9",
                "LFM3-1.7B Q4_K_M", "f16", False, 0, 37.45, 10.79),
        ),
        receipt_status={
            "quant": _st("receipted", "LFM3-1.7B Q4_K_M 1.02 GiB row (PR #98 tg64 +11.0%)"),
            "kv": _st("receipted", "f16 KV at bench depth 0; 32k f16 KV is 0.25 GiB"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the budget"),
        },
        summary="LFM3-1.7B Q4_K_M on Intel UHD Gen9 with lossless f16 KV (best responsive edge pick on the iGPU).",
    ),
    ServeRecipe(
        id="intel-gen9-lfm2-5-1p2b-q8-0-f16", version=1, device="intel_gen9", label="lossless",
        models=(),
        match=(("lfm2.5-1.2b", "lfm2-5-1.2b"), ("q8_0",)),
        exclude=(),
        quant="Q8_0", kv_type="f16", coopmat=False, ctx=32768, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-intel-gen9-lfm2-5-1p2b-q8-0", f"{_BENCH_V080} s5 (08f1c76; PR #98 tg64 +13.1%)", "intel_gen9",
                "LFM2.5-1.2B Q8_0", "f16", False, 0, 105.92, 8.01),
        ),
        receipt_status={
            "quant": _st("receipted", "LFM2.5-1.2B Q8_0 1.16 GiB row (Q8_0 is the model file, not a recipe lever)"),
            "kv": _st("receipted", "f16 KV at bench depth 0; no KLD receipt for quantized KV on this model"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 32768 whose worst-case ctx x slots fits the budget"),
        },
        summary="LFM2.5-1.2B Q8_0 on Intel UHD Gen9 with lossless f16 KV (no catalog geometry anchor; roof estimate is n/a).",
    ),
    ServeRecipe(
        id="intel-gen9-bonsai-27b-q1-0-f16", version=1, device="intel_gen9", label="lossless",
        models=("bonsai_27b_q1_0",),
        match=(("bonsai",), ("q1_0",)),
        exclude=(),
        quant="Q1_0", kv_type="f16", coopmat=False, ctx=8192, ctx_overflow="error",
        parallel=1, batch=None, ubatch=None, draft_vocab_limit=None, moe_cache_mib=None,
        moe_cache_cpu_share=None, cache_ram=None, quality=None,
        throughput=(
            _tp("bench-v080-intel-gen9-bonsai-q1-0", f"{_BENCH_V080} s5 (08f1c76; PR #116 i915 hangcheck fix)", "intel_gen9",
                "Bonsai-27B Q1_0", "f16", False, 0, 5.66, 2.92),
        ),
        receipt_status={
            "quant": _st("receipted", "Bonsai-27B Q1_0 3.53 GiB row"),
            "kv": _st("receipted", "f16 KV at bench depth 0; no KLD receipt for q8_0 KV on Bonsai"),
            "coopmat": _st("not_applicable", "AGX 0x6f cooperative matrix is a Honeykrisp (Linux) path"),
            "draft": _st("unreceipted", "no drafter / draft-vocab-cap receipt for this model; SV-01 default retained"),
            "moe_cache": _st("not_applicable", "dense model, no host-resident experts"),
            "slots_batch_ubatch": _st("unreceipted", "SV-01 defaults retained"),
            "context": _st("unreceipted", "largest ladder step <= 8192 whose worst-case ctx x slots fits the budget (27B prefill is compute-bound on the iGPU)"),
        },
        summary="Bonsai-27B Q1_0 on Intel UHD Gen9 with lossless f16 KV (completes cleanly after the i915 hangcheck fix).",
    ),
)


def _fallback_st(text: str) -> str:
    return _st("fallback", text)


def fallback_recipe(device_id: str | None, ctx: int) -> ServeRecipe:
    """Synthetic lossless recipe: no lever is applied, every status is ``fallback``."""
    return ServeRecipe(
        id=FALLBACK_RECIPE_ID, version=RECIPE_REGISTRY_VERSION, device=device_id or "unknown", label="lossless",
        models=(), match=(), exclude=(), quant="auto", kv_type="auto", coopmat=False, ctx=ctx,
        ctx_overflow="error", parallel=1, batch=None, ubatch=None, draft_vocab_limit=None,
        moe_cache_mib=None, moe_cache_cpu_share=None, cache_ram=None, quality=None, throughput=(),
        receipt_status={name: _fallback_st("no receipt-backed recipe; SV-01 defaults retained") for name in LEVER_ORDER},
        summary="Fallback: SV-01 safe defaults with the worst-case ctx x slots memory guard applied.",
    )


# --- Registry -------------------------------------------------------------------------------

def validate_recipe(recipe: ServeRecipe, *, anchors: dict[str, rc.DeviceAnchor], catalog: dict[str, rc.ModelSpec]) -> list[str]:
    """Return schema violations for one recipe (empty list = valid)."""
    errors: list[str] = []
    if not recipe.id or not re_fullmatch_id(recipe.id):
        errors.append(f"{recipe.id!r}: id must match [a-z0-9][a-z0-9-]+")
    if recipe.version != RECIPE_REGISTRY_VERSION:
        errors.append(f"{recipe.id}: version {recipe.version} != registry version {RECIPE_REGISTRY_VERSION}")
    if recipe.device not in RECIPE_DEVICE_IDS:
        errors.append(f"{recipe.id}: unknown device {recipe.device!r}")
    elif recipe.device not in anchors:
        errors.append(f"{recipe.id}: device {recipe.device!r} has no anchor in roof_device_anchors.json")
    if recipe.label not in RECIPE_LABELS:
        errors.append(f"{recipe.id}: label {recipe.label!r} must be one of {', '.join(RECIPE_LABELS)}")
    for mid in recipe.models:
        if mid not in catalog:
            errors.append(f"{recipe.id}: model {mid!r} not in roof_model_catalog.json")
    for group in recipe.match:
        if not group or not all(tok and tok == tok.lower() for tok in group):
            errors.append(f"{recipe.id}: match groups must be non-empty lowercase token tuples")
    if recipe.kv_type not in ("auto", "f16", "q8_0", "iq4_nl", "q4_0", "sph3_kv", "sph2_kv"):
        errors.append(f"{recipe.id}: unsupported kv_type {recipe.kv_type!r}")
    if recipe.ctx_overflow not in ("error", "shift"):
        errors.append(f"{recipe.id}: ctx_overflow must be error or shift")
    if not (1 <= recipe.parallel <= rc.SERVE_MAX_PARALLEL):
        errors.append(f"{recipe.id}: parallel {recipe.parallel} out of range")
    if recipe.ctx < CTX_LADDER[0] or recipe.ctx > CTX_LADDER[-1]:
        errors.append(f"{recipe.id}: ctx {recipe.ctx} outside the ladder")
    if set(recipe.receipt_status) != set(LEVER_ORDER):
        errors.append(f"{recipe.id}: receipt_status must cover exactly {', '.join(LEVER_ORDER)}")
    for lever, status in recipe.receipt_status.items():
        if status.split(":", 1)[0].strip() not in RECEIPT_STATUSES:
            errors.append(f"{recipe.id}: lever {lever} has unknown receipt status {status!r}")
    if recipe.label == "lossless":
        if recipe.quality is not None:
            errors.append(f"{recipe.id}: lossless recipes must not carry a quality receipt")
        if recipe.kv_type not in ("auto", "f16"):
            errors.append(f"{recipe.id}: lossless recipes may only use lossless KV (got {recipe.kv_type!r})")
    else:
        if recipe.quality is not None and recipe.quality.track not in rc.QUALITY_GATE_REGISTRY:
            errors.append(f"{recipe.id}: quality track {recipe.quality.track!r} is not registered")
        if recipe.kv_type in ("auto", "f16"):
            errors.append(f"{recipe.id}: kld_gated recipes must name a lossy KV type (got {recipe.kv_type!r})")
    for tp in recipe.throughput:
        if tp.device != recipe.device:
            errors.append(f"{recipe.id}: receipt {tp.id} targets device {tp.device!r}")
        if tp.kv not in rc.KV_BYTES_PER_ELEM:
            errors.append(f"{recipe.id}: receipt {tp.id} names unknown KV type {tp.kv!r}")
        if tp.depth < 0:
            errors.append(f"{recipe.id}: receipt {tp.id} has a negative bench depth")
    if recipe.throughput and recipe.kv_type != "auto" and not any(
        tp.kv == recipe.kv_type and tp.coopmat == recipe.coopmat for tp in recipe.throughput
    ):
        errors.append(f"{recipe.id}: no receipt covers the recipe's own kv={recipe.kv_type} coopmat={recipe.coopmat} arm")
    return errors


_RECIPE_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]{2,63}")


def re_fullmatch_id(value: str) -> bool:
    return _RECIPE_ID_RE.fullmatch(value) is not None


def load_recipe_registry(
    recipes: Iterable[ServeRecipe] = SERVE_RECIPES,
    *,
    anchors: dict[str, rc.DeviceAnchor] | None = None,
    catalog: dict[str, rc.ModelSpec] | None = None,
) -> dict[str, ServeRecipe]:
    """Validate and index the recipe registry by id, failing closed on any violation."""
    anchors = anchors if anchors is not None else rc.load_device_anchors(required_ids=RECIPE_DEVICE_IDS)
    catalog = catalog if catalog is not None else rc.load_model_catalog()
    registry: dict[str, ServeRecipe] = {}
    errors: list[str] = []
    for recipe in recipes:
        if recipe.id in registry:
            errors.append(f"duplicate recipe id {recipe.id!r}")
            continue
        errors.extend(validate_recipe(recipe, anchors=anchors, catalog=catalog))
        registry[recipe.id] = recipe
    if errors:
        raise RecipeError("invalid serve recipe registry: " + "; ".join(errors))
    return registry


def detect_recipe_device(backend: str | None) -> str | None:
    """Map a model_recommender backend to the recipe device profile it belongs to."""
    for device_id, dev_backend in RECIPE_DEVICE_BACKENDS.items():
        if dev_backend == str(backend or "").strip():
            return device_id
    return None


def recipe_matches_filename(recipe: ServeRecipe, filename: str | Path) -> bool:
    """All ``match`` groups must hit (any token per group) and no ``exclude`` token may."""
    name = Path(str(filename)).name.lower()
    if any(tok in name for tok in recipe.exclude):
        return False
    return all(any(tok in name for tok in group) for group in recipe.match)


def evaluate_recipe_gate(recipe: ServeRecipe, *, registry: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Quality gate verdict for a kld_gated recipe (None for lossless); fails closed on gaps.

    A kld_gated recipe without any recorded quality metric evaluates to FAIL_MISSING_METRIC
    on the default track, so it can never be promoted or applied by name.
    """
    if recipe.label == "lossless":
        return None
    if recipe.quality is None:
        return rc.evaluate_quality_gate("default", kld=None, ppl_delta_pct=None, niah=None, registry=registry)
    return rc.evaluate_quality_gate(
        recipe.quality.track,
        kld=recipe.quality.kld,
        ppl_delta_pct=recipe.quality.ppl_delta_pct,
        niah=recipe.quality.niah,
        registry=registry,
    )


def recipe_is_promotable(recipe: ServeRecipe, *, registry: dict[str, Any] | None = None) -> bool:
    if recipe.label == "lossless":
        return True
    gate = evaluate_recipe_gate(recipe, registry=registry)
    return bool(gate and gate.get("verdict") == "PASS")


def recipe_selection_status(recipe: ServeRecipe) -> str:
    """``receipted`` only when a recorded throughput receipt backs the recipe.

    A recipe whose levers are all unreceipted device policy (kernel-receipted GPU with no
    end-to-end model run) is labelled ``policy`` so a plan never claims a receipt it does
    not have. ``fallback`` stays reserved for "no recipe matched; SV-01 defaults retained".
    """
    return "receipted" if recipe.throughput else "policy"


def select_recipe(
    model_filename: str | Path,
    device_id: str | None,
    *,
    mode: str = "auto",
    recipe_id: str | None = None,
    registry: dict[str, ServeRecipe] | None = None,
) -> RecipeSelection:
    """Resolve ``--recipe auto|<id>`` to a selection; kld_gated recipes promote only behind a PASS gate."""
    reg = registry if registry is not None else load_recipe_registry()
    fname = Path(str(model_filename)).name
    if mode not in ("auto", "explicit"):
        raise RecipeError(f"unknown recipe mode {mode!r}")
    if mode == "explicit":
        if not recipe_id:
            raise RecipeError("explicit recipe selection requires a recipe id")
        recipe = reg.get(recipe_id)
        if recipe is None:
            raise RecipeError(
                f"unknown recipe {recipe_id!r} (known: {', '.join(sorted(reg))}; use `sandrune recipes` to list)"
            )
        if device_id is not None and recipe.device != device_id:
            raise RecipeError(
                f"recipe {recipe.id} targets device {recipe.device}; this host is {device_id} "
                "(use --recipe auto or a recipe for this device)"
            )
        gate = evaluate_recipe_gate(recipe)
        if gate is not None and gate.get("verdict") != "PASS":
            raise RecipeError(
                f"recipe {recipe.id} is kld_gated but its quality gate verdict is {gate['verdict']} "
                f"(missing={','.join(gate.get('missing', []))} failures={','.join(gate.get('failures', []))}); "
                "refusing to apply a lossy KV recipe without a passing gate"
            )
        matched = recipe_matches_filename(recipe, fname)
        reason = "explicit selection" if matched else (
            f"explicit selection; {fname} is not covered by this recipe's receipts (device-level policy only)"
        )
        return RecipeSelection(recipe, recipe_selection_status(recipe), reason, device_id, gate, matched)

    if device_id is None:
        return RecipeSelection(None, "fallback", f"no recipe device profile for this host; {fname} keeps SV-01 defaults", device_id)
    matches = [r for r in reg.values() if r.device == device_id and recipe_matches_filename(r, fname)]
    if not matches:
        return RecipeSelection(None, "fallback", f"no receipt-backed recipe for {fname} on {device_id}; SV-01 defaults retained", device_id)
    lossless = [r for r in matches if r.label == "lossless"]
    if lossless:
        return RecipeSelection(lossless[0], recipe_selection_status(lossless[0]), "matched lossless recipe", device_id)
    gated = matches[0]
    gate = evaluate_recipe_gate(gated)
    if gate is not None and gate.get("verdict") == "PASS":
        return RecipeSelection(gated, recipe_selection_status(gated), "promoted kld_gated recipe (quality gate PASS)", device_id, gate)
    return RecipeSelection(
        None, "fallback",
        f"kld_gated recipe {gated.id} not promoted: quality gate {gate['verdict'] if gate else 'n/a'}; SV-01 defaults retained",
        device_id, gate,
    )


# --- Memory guard ---------------------------------------------------------------------------

def plan_recipe_memory(
    meta: dict[str, Any],
    model_gib: float,
    *,
    ctx: int,
    parallel: int,
    kv_type: str,
    budget_gib: float,
    ubatch: int = DEFAULT_UBATCH,
    draft_gib: float = 0.0,
    moe_cache_mib: int = 0,
) -> dict[str, Any]:
    """Worst-case ``ctx x slots`` footprint (every slot holding the full context) vs the budget."""
    ctx_i = max(1, int(ctx))
    par = max(1, int(parallel))
    kv_slot = rc.estimate_gguf_kv_gib(meta, ctx_i, kv_type, ubatch=ubatch, n_seq=par)
    worst_ctx = ctx_i * par
    kv_worst = rc.estimate_gguf_kv_gib(meta, worst_ctx, kv_type, ubatch=ubatch, n_seq=par)
    weights = float(model_gib) + float(draft_gib)
    overhead = rc.serve_overhead_gib(weights)
    moe = max(0, int(moe_cache_mib)) / 1024.0
    need_worst = weights + kv_worst + overhead + moe
    return {
        "ctx": ctx_i,
        "parallel": par,
        "worst_ctx": worst_ctx,
        "weights_gib": round(weights, 4),
        "kv_slot_shared_gib": round(kv_slot, 4),
        "kv_worst_gib": round(kv_worst, 4),
        "overhead_gib": round(overhead, 4),
        "moe_cache_gib": round(moe, 4),
        "need_worst_gib": round(need_worst, 4),
        "budget_gib": round(float(budget_gib), 4),
        "headroom_gib": round(float(budget_gib) - need_worst, 4),
        "fits": bool(need_worst <= float(budget_gib)),
    }


def resolve_recipe_ctx(
    meta: dict[str, Any],
    model_gib: float,
    *,
    ctx_target: int,
    ctx_fixed: bool,
    parallel: int,
    kv_type: str,
    budget_gib: float,
    ubatch: int = DEFAULT_UBATCH,
    draft_gib: float = 0.0,
    moe_cache_mib: int = 0,
) -> tuple[int, str, dict[str, Any]]:
    """Step ctx down the ladder until the worst-case footprint fits; fail closed otherwise.

    ``ctx_fixed`` (user passed --ctx, or no recipe applies) keeps ctx unchanged and only guards.
    """
    resolved_ctx = ctx_target
    reason = "fixed"
    if not ctx_fixed:
        candidates = [c for c in CTX_LADDER if c <= ctx_target] or [CTX_LADDER[0]]
        for ctx in reversed(candidates):
            mem = plan_recipe_memory(meta, model_gib, ctx=ctx, parallel=parallel, kv_type=kv_type, budget_gib=budget_gib,
                                     ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib)
            if mem["fits"]:
                return ctx, ("target" if ctx == ctx_target else f"stepped_down_from_{ctx_target}"), mem
        resolved_ctx = candidates[0]
        reason = f"refused_at_{ctx_target}"
    mem = plan_recipe_memory(meta, model_gib, ctx=resolved_ctx, parallel=parallel, kv_type=kv_type, budget_gib=budget_gib,
                             ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib)
    return resolved_ctx, reason, mem


def _format_refusal(mem: dict[str, Any], recipe: ServeRecipe, kv_type: str) -> str:
    return (
        f"recipe {recipe.id}: worst-case ctx x slots ({mem['worst_ctx']} = {mem['ctx']} x {mem['parallel']}) needs "
        f"~{mem['need_worst_gib']:.2f} GiB (weights {mem['weights_gib']:.2f} + KV {mem['kv_worst_gib']:.2f} [{kv_type}] + "
        f"overhead {mem['overhead_gib']:.2f} + moe-cache {mem['moe_cache_gib']:.2f}) > safe budget {mem['budget_gib']:.2f} GiB; "
        "lower --ctx/--parallel, use a smaller --kv-type, or pass --recipe off for SV-01 behaviour"
    )


# --- Plan -----------------------------------------------------------------------------------

def _legacy_auto_kv(meta: dict[str, Any], model_gib: float, ctx: int, budget_gib: float, kv_type: str, ubatch: int, parallel: int) -> tuple[str, float, str]:
    return rc.recommend_serve_kv_type(
        meta, model_gib, ctx, budget_gib, requested_kv=kv_type, ubatch=ubatch, n_seq=parallel,
    )


def _roof_estimate(device_anchor: rc.DeviceAnchor | None, model_spec: rc.ModelSpec | None, ctx: int, kv_type: str) -> tuple[float | None, str]:
    if device_anchor is None or model_spec is None:
        return None, "n/a (no device anchor or catalog geometry for this model)"
    try:
        res = rc.evaluate_roof(device_anchor, model_spec, {"ctx": int(ctx), "kv_type": kv_type})
    except rc.RoofModelError:
        return None, "n/a (roof model rejected this KV type)"
    return float(res["coupled_roof_tps"]), f"coupled W/K/A roof on anchor {device_anchor.id} at ctx {ctx}"


def _matching_receipts(recipe: ServeRecipe, kv_type: str, coopmat: bool) -> list[ThroughputReceipt]:
    return [tp for tp in recipe.throughput if tp.kv == kv_type and tp.coopmat == bool(coopmat)]


def plan_serve_recipe(
    selection: RecipeSelection,
    meta: dict[str, Any],
    model_gib: float,
    *,
    ctx: int,
    parallel: int,
    kv_type: str,
    budget_gib: float,
    ubatch: int = DEFAULT_UBATCH,
    draft_gib: float = 0.0,
    moe_cache_mib: int = 0,
    coopmat: bool = False,
    vendor: str = rc.KV_VENDOR_VULKAN,
    is_metal: bool = False,
    ctx_fixed: bool,
    kv_fixed: bool = False,
    batch: int | None = None,
    device_anchor: rc.DeviceAnchor | None = None,
    model_spec: rc.ModelSpec | None = None,
    model_filename: str = "",
) -> dict[str, Any]:
    """Build the deterministic recipe plan: KV policy (PR #155 planner), worst-case memory,
    predicted t/s (receipt + roof) and per-lever receipt statuses."""
    recipe = selection.recipe if selection.recipe is not None else fallback_recipe(selection.device_id, ctx)
    fallback = selection.recipe is None
    # The caller's kv_type is authoritative: on the fallback path it is the SV-01 value
    # ("auto" unless the user passed --kv-type), so an explicit flag is never re-routed.
    kv_requested = str(kv_type or "auto")
    quality_metrics = None
    quality_track = "default"
    if recipe.quality is not None and kv_requested == recipe.kv_type:
        # The recorded quality budget only covers the recipe's own KV arm.
        quality_metrics = {"kld": recipe.quality.kld, "ppl_delta_pct": recipe.quality.ppl_delta_pct, "niah": recipe.quality.niah}
        quality_track = recipe.quality.track

    def _kv_plan_at(ctx_at: int) -> tuple[dict[str, Any] | None, str, float, str]:
        if kv_requested == "auto":
            kv_eff, kv_gib, kv_reason = _legacy_auto_kv(meta, model_gib, ctx_at, budget_gib, "auto", ubatch, parallel)
            return None, kv_eff, kv_gib, kv_reason
        try:
            plan = rc.plan_serve_kv_policy(
                meta, model_gib, ctx_at, budget_gib,
                requested_kv=kv_requested, vendor=vendor, is_metal=is_metal,
                quality=quality_metrics, quality_track=quality_track,
                ubatch=ubatch, n_seq=parallel,
            )
        except rc.RoofModelError as exc:
            if not kv_fixed:
                raise
            # An explicit --kv-type always wins: keep it and let the SV-01 path apply its own
            # guards (e.g. the Metal SPH fallback) instead of failing the serve outright.
            kv_gib = rc.estimate_gguf_kv_gib(meta, ctx_at, kv_requested, ubatch=ubatch, n_seq=parallel)
            return None, kv_requested, kv_gib, f"explicit {kv_requested} kept (policy planner: {exc})"
        if kv_fixed and str(plan["kv_type"]) != kv_requested:
            # The planner would downgrade an explicit lossy request (e.g. gate not PASS);
            # an explicit user flag is not a recipe promotion, so it is kept as requested.
            kv_gib = rc.estimate_gguf_kv_gib(meta, ctx_at, kv_requested, ubatch=ubatch, n_seq=parallel)
            return None, kv_requested, kv_gib, (
                f"explicit {kv_requested} kept (policy planner proposed {plan['kv_type']}: {plan['reason']})"
            )
        return plan, str(plan["kv_type"]), float(plan["kv_gib"]), f"{plan['reason']} ({kv_requested} requested)"

    kv_plan, kv_eff, kv_gib, kv_reason = _kv_plan_at(int(ctx))
    ctx_final, ctx_reason, mem = resolve_recipe_ctx(
        meta, model_gib, ctx_target=int(ctx), ctx_fixed=ctx_fixed or fallback, parallel=parallel, kv_type=kv_eff,
        budget_gib=budget_gib, ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib,
    )
    if ctx_final != int(ctx):
        kv_plan, kv_eff, kv_gib, kv_reason = _kv_plan_at(ctx_final)
        # Re-plan memory on the final (ctx, KV) pair: the guard must judge what actually runs.
        mem = plan_recipe_memory(
            meta, model_gib, ctx=ctx_final, parallel=parallel, kv_type=kv_eff,
            budget_gib=budget_gib, ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib,
        )
    if not mem["fits"]:
        raise RecipeError(_format_refusal(mem, recipe, kv_eff))
    roof_tps, roof_source = _roof_estimate(device_anchor, model_spec, ctx_final, kv_eff)
    receipts = [] if fallback else _matching_receipts(recipe, kv_eff, coopmat)
    gate = selection.gate if selection.gate is not None else (evaluate_recipe_gate(recipe) if recipe.label == "kld_gated" else None)
    levers = _lever_rows(recipe, fallback, kv_requested, kv_eff, kv_gib, ctx_final, parallel, ubatch, batch, coopmat, moe_cache_mib, draft_gib)
    return {
        "schema": RECIPE_SCHEMA_VERSION,
        "status": selection.status,
        "reason": selection.reason,
        "model": Path(str(model_filename)).name if model_filename else "",
        "model_gib": round(float(model_gib), 4),
        "device": recipe.device,
        "device_label": device_anchor.label if device_anchor is not None else recipe.device,
        "recipe": recipe_to_dict(recipe),
        "label": recipe.label,
        "promotable": recipe_is_promotable(recipe) if not fallback else False,
        "quality_gate": gate,
        "ctx": ctx_final,
        "ctx_reason": ctx_reason,
        "parallel": int(parallel),
        "ubatch": int(ubatch),
        "batch": batch,
        "coopmat": bool(coopmat) and not fallback,
        "kv_plan": kv_plan,
        "kv_requested": kv_requested,
        "kv_type": kv_eff,
        "kv_gib": round(kv_gib, 4),
        "kv_reason": kv_reason,
        "memory": mem,
        "fits": bool(mem["fits"]),
        "predicted": {
            "receipts": [asdict(tp) for tp in receipts],
            "receipted_pp512_tps": receipts[0].pp512_tps if receipts else None,
            "receipted_tg64_tps": receipts[0].tg64_tps if receipts else None,
            "receipt_depth": receipts[0].depth if receipts else None,
            "roof_tps": roof_tps,
            "roof_source": roof_source,
        },
        "levers": levers,
    }


def _lever_rows(
    recipe: ServeRecipe, fallback: bool, kv_requested: str, kv_eff: str, kv_gib: float, ctx: int, parallel: int,
    ubatch: int, batch: int | None, coopmat: bool, moe_cache_mib: int, draft_gib: float,
) -> list[dict[str, str]]:
    status = recipe.receipt_status
    kv_status = status["kv"]
    if not fallback and kv_requested != recipe.kv_type:
        kv_status = f"{kv_status.split(':', 1)[0]}: explicit --kv-type {kv_requested} overrides the recipe arm {recipe.kv_type}; " + kv_status.split(":", 1)[1].strip()
    rows = [
        ("quant", recipe.quant, status["quant"]),
        ("kv", f"{kv_requested} -> {kv_eff} ({kv_gib:.2f} GiB at ctx {ctx}, -np {parallel})", kv_status),
        ("coopmat", "on" if coopmat else "off", status["coopmat"]),
        ("draft", "off" if draft_gib <= 0.0 else f"drafter {draft_gib:.2f} GiB (explicit)", status["draft"]),
        ("moe_cache", "off" if moe_cache_mib <= 0 else f"{moe_cache_mib} MiB (explicit)", status["moe_cache"]),
        ("slots_batch_ubatch", f"-np {parallel} -b {batch if batch is not None else 'default'} -ub {ubatch}", status["slots_batch_ubatch"]),
        ("context", f"--ctx {ctx} --ctx-overflow {recipe.ctx_overflow}", status["context"]),
    ]
    return [{"name": name, "value": value, "status": stat} for name, value, stat in rows]


def recipe_to_dict(recipe: ServeRecipe) -> dict[str, Any]:
    out = asdict(recipe)
    out["schema"] = RECIPE_SCHEMA_VERSION
    out["match"] = [list(g) for g in recipe.match]
    out["models"] = list(recipe.models)
    out["exclude"] = list(recipe.exclude)
    out["throughput"] = [asdict(tp) for tp in recipe.throughput]
    out["quality"] = asdict(recipe.quality) if recipe.quality is not None else None
    return out


def registry_to_dict(registry: dict[str, ServeRecipe] | None = None) -> dict[str, Any]:
    reg = registry if registry is not None else load_recipe_registry()
    return {
        "schema": RECIPE_SCHEMA_VERSION,
        "registry_version": RECIPE_REGISTRY_VERSION,
        "devices": {d: {"backend": RECIPE_DEVICE_BACKENDS[d], "label": label} for d, label in _device_labels().items()},
        "labels": list(RECIPE_LABELS),
        "receipt_statuses": list(RECEIPT_STATUSES),
        "recipes": [
            {**recipe_to_dict(r), "promotable": recipe_is_promotable(r), "quality_gate": evaluate_recipe_gate(r)}
            for r in reg.values()
        ],
    }


def _device_labels() -> dict[str, str]:
    try:
        return {d: a.label for d, a in rc.load_device_anchors(required_ids=RECIPE_DEVICE_IDS).items() if d in RECIPE_DEVICE_IDS}
    except rc.RoofModelError:
        return {d: d for d in RECIPE_DEVICE_IDS}


def format_recipe_plan(plan: dict[str, Any]) -> str:
    """Deterministic ASCII recipe plan (predicted t/s, RAM budget, per-lever receipt status)."""
    recipe = plan["recipe"]
    mem = plan["memory"]
    pred = plan["predicted"]
    lines = [
        f"Recipe plan: {recipe['id']} (v{recipe['version']}, label={plan['label']}, status={plan['status']}, promotable={plan['promotable']})",
        f"  model: {plan['model']} ({plan['model_gib']:.2f} GiB) | device: {plan['device']} ({plan['device_label']})",
        f"  reason: {plan['reason']}",
    ]
    for row in plan["levers"]:
        lines.append(f"  {row['name']}: {row['value']} [{row['status']}]")
    if plan.get("kv_plan") is not None:
        for ln in rc.format_serve_kv_policy_plan(plan["kv_plan"]).splitlines():
            lines.append(f"  kv policy: {ln}")
    else:
        lines.append(f"  kv policy: {plan['kv_requested']} -> {plan['kv_type']} ({plan['kv_reason']})")
    gate = plan.get("quality_gate")
    if plan["label"] == "kld_gated":
        if gate is not None:
            missing = ",".join(gate.get("missing", [])) or "-"
            failures = ",".join(gate.get("failures", [])) or "-"
            lines.append(f"  quality gate: {gate['verdict']} (track={gate.get('track')}, missing={missing}, failures={failures})")
        else:
            lines.append("  quality gate: n/a")
    else:
        lines.append("  quality gate: none (lossless recipe)")
    if recipe.get("note"):
        lines.append(f"  note: {recipe['note']}")
    parts: list[str] = []
    if pred["receipted_tg64_tps"] is not None:
        parts.append(f"receipted tg64 {pred['receipted_tg64_tps']:.2f} t/s (pp512 {pred['receipted_pp512_tps']:.2f} t/s, depth={pred['receipt_depth']})")
    else:
        parts.append("receipted tg64: none for this kv/coopmat arm")
    if pred["roof_tps"] is not None:
        parts.append(f"roofline estimate {pred['roof_tps']:.2f} t/s at ctx {plan['ctx']} ({pred['roof_source']})")
    else:
        parts.append(f"roofline estimate {pred['roof_source']}")
    lines.append("  predicted: " + " | ".join(parts))
    lines.append(
        f"  RAM budget (worst-case ctx x slots = {mem['worst_ctx']} = {mem['ctx']} x {mem['parallel']}): "
        f"weights {mem['weights_gib']:.2f} + KV {mem['kv_worst_gib']:.2f} + overhead {mem['overhead_gib']:.2f} + "
        f"moe-cache {mem['moe_cache_gib']:.2f} = {mem['need_worst_gib']:.2f} GiB <= budget {mem['budget_gib']:.2f} GiB "
        f"(headroom {mem['headroom_gib']:.2f} GiB) [{'FITS' if mem['fits'] else 'OVER BUDGET'}]"
    )
    lines.append(f"  slot-shared KV estimate: {mem['kv_slot_shared_gib']:.2f} GiB")
    return "\n".join(lines)


def format_recipe_catalog(registry: dict[str, ServeRecipe] | None = None, *, device: str | None = None) -> str:
    """Deterministic ASCII table of the recipe registry (optionally one device)."""
    reg = registry if registry is not None else load_recipe_registry()
    lines = [f"SandRunes serve recipes ({RECIPE_SCHEMA_VERSION}, registry v{RECIPE_REGISTRY_VERSION})"]
    lines.append("recipe                                  ver device            label      quant    kv      coopmat ctx    parallel gate")
    for r in reg.values():
        if device is not None and r.device != device:
            continue
        gate = evaluate_recipe_gate(r)
        gate_txt = "-" if gate is None else gate["verdict"]
        lines.append(
            f"{r.id:<39} {r.version:<3} {r.device:<17} {r.label:<10} {r.quant:<8} {r.kv_type:<7} "
            f"{'on' if r.coopmat else 'off':<7} {r.ctx:<6} {r.parallel:<8} {gate_txt}"
        )
    lines.append("labels: lossless (no quality-affecting lever) | kld_gated (lossy KV; applied only behind a PASS quality gate)")
    return "\n".join(lines)


def _recipes_dir() -> Path:
    return Path(__file__).resolve().parent / "recipes"


def load_toml_recipe(name_or_path: str | Path) -> dict[str, Any]:
    """Parse a documented tools/sandrune/recipes/*.toml preset using stdlib tomllib."""
    import tomllib

    raw = str(name_or_path).strip()
    if not raw:
        raise RecipeError("empty recipe name or path")
    cand = Path(raw).expanduser()
    if not cand.is_file():
        rdir = _recipes_dir()
        stem = raw.removesuffix(".toml")
        cand = rdir / f"{stem}.toml"
    if not cand.is_file():
        raise RecipeError(f"TOML recipe not found: {name_or_path!r}")
    try:
        data = tomllib.loads(cand.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecipeError(f"failed to parse TOML recipe {cand.name}: {exc}") from exc
    if not isinstance(data, dict) or "recipe" not in data:
        raise RecipeError(f"invalid TOML recipe {cand.name}: missing [recipe] table")
    return {**data, "_path": str(cand)}


def list_toml_recipes(recipes_dir: Path | None = None) -> list[dict[str, Any]]:
    """List all parseable declarative TOML presets under tools/sandrune/recipes/."""
    rdir = recipes_dir if recipes_dir is not None else _recipes_dir()
    if not rdir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(rdir.glob("*.toml")):
        items.append(load_toml_recipe(p))
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="serve_recipes", description="List SandRunes serve recipes")
    ap.add_argument("--json", action="store_true", help="Emit the full registry as JSON")
    ap.add_argument("--device", default=None, help="Restrict the table to one device profile")
    args = ap.parse_args(argv)
    if args.json:
        print(json.dumps(registry_to_dict(), indent=2, sort_keys=True))
    else:
        print(format_recipe_catalog(device=args.device))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
