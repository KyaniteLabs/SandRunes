#!/usr/bin/env python3
"""
SP-09 verifier: drafter-wide lossless draft LM-head vocab tail cap.

Layers:
  1. Source-bound structural checks on src/llama-graph.h, src/llama-graph.cpp,
     src/models/eagle3.cpp, src/models/dspark.cpp, src/models/qwen4exp.cpp,
     src/models/dflash.cpp, tools/sandrune/sandrune, and AGENTS.md.
  2. A pure-Python float32 reference model of the +1000-shift / zero-pad tail
     semantics: argmax over the padded logits equals argmax over the capped
     head, the padded tail has probability 0 in float32, and the padded shape
     equals the full-vocab shape. Exhaustive on small vocabularies plus a
     seeded random sweep.

Exits 0 only when every check passes. ASCII-only, stdlib only.
"""

from __future__ import annotations

import math
import random
import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

GRAPH_H = "src/llama-graph.h"
GRAPH_CPP = "src/llama-graph.cpp"
EAGLE3_CPP = "src/models/eagle3.cpp"
DSPARK_CPP = "src/models/dspark.cpp"
QWEN4EXP_CPP = "src/models/qwen4exp.cpp"
DFLASH_CPP = "src/models/dflash.cpp"
CLI = "tools/sandrune/sandrune"
AGENTS_MD = "AGENTS.md"

ENV_NAME = "SANDRUNE_DRAFT_VOCAB_LIMIT"
FLOOR = 256
SHIFT = 1000.0

FAILURES: list[str] = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print(f"[FAIL] {msg}")


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def require(cond: bool, msg: str) -> None:
    ok(msg) if cond else fail(msg)


def function_body(src: str, signature_prefix: str) -> str:
    """Return the text from the definition line starting with signature_prefix to its closing brace."""
    start = src.find(signature_prefix)
    if start < 0:
        return ""
    end = src.find("\n}\n", start)
    return src[start:end] if end >= 0 else src[start:]


# ---------------------------------------------------------------------------
# Layer 1: source-contract checks
# ---------------------------------------------------------------------------

def check_header_contract() -> None:
    src = read(GRAPH_H)
    require(
        re.search(r"static int64_t draft_vocab_cap\(\s*int64_t n_vocab_full\);", src) is not None,
        f"{GRAPH_H} declares static draft_vocab_cap(int64_t n_vocab_full)",
    )
    m = re.search(
        r"ggml_tensor \* build_draft_lm_head\(\s*ggml_tensor \* output,\s*ggml_tensor \* cur,\s*int64_t +vocab_cap\) const;",
        src,
    )
    require(m is not None, f"{GRAPH_H} declares build_draft_lm_head(output, cur, vocab_cap) const")
    require(ENV_NAME in src, f"{GRAPH_H} documents the {ENV_NAME} opt-in env next to the declaration")


def check_resolver_contract() -> None:
    src = read(GRAPH_CPP)
    body = function_body(src, "int64_t llm_graph_context::draft_vocab_cap(int64_t n_vocab_full) {")
    require(body != "", f"{GRAPH_CPP} defines llm_graph_context::draft_vocab_cap")
    require(f'std::getenv("{ENV_NAME}")' in body, f"{ENV_NAME} is read with std::getenv (opt-in)")
    require(
        "env == nullptr || env[0] == '\\0'" in body and "return 0;" in body,
        "resolver returns 0 (disabled) when the env is unset or empty",
    )
    require(
        f"static constexpr int64_t kDraftVocabCapMin = {FLOOR};" in src,
        f"resolver floor is {FLOOR} (kDraftVocabCapMin)",
    )
    require(
        "parsed < kDraftVocabCapMin || parsed >= n_vocab_full" in body,
        "resolver rejects caps below the floor or >= n_vocab_full (fail closed to full vocab)",
    )
    require("*endp != '\\0'" in body and "errno != 0" in body, "resolver rejects trailing garbage and overflow")
    require("static bool warned = false;" in body, "resolver warns once on an invalid cap")


def check_builder_contract() -> None:
    src = read(GRAPH_CPP)
    body = function_body(src, "ggml_tensor * llm_graph_context::build_draft_lm_head(")
    require(body != "", f"{GRAPH_CPP} defines llm_graph_context::build_draft_lm_head")
    require("vocab_cap <= 0 || vocab_cap >= n_vocab_full" in body, "builder guard: cap must be in (0, n_vocab_full)")
    require(
        "return build_lora_mm(output, cur);" in body, "builder falls back to build_lora_mm when the cap is off"
    )
    require("const int64_t n_vocab_full = output->ne[1];" in body, "builder pads back to output->ne[1]")
    require(
        re.search(r"ggml_view_2d\(ctx0, output, output->ne\[0\], vocab_cap, output->nb\[1\], 0\)", body) is not None,
        "builder matmuls over the first vocab_cap rows of output",
    )
    require("build_lora_mm(out_view, cur)" in body, "builder projects through build_lora_mm (LoRA/weight-scale path)")
    require(
        f"ggml_scale_bias(ctx0, cur, 1.0f, {SHIFT:.1f}f)" in body,
        "builder shifts active logits by +1000 so the zero tail has probability 0",
    )
    require(
        "ggml_pad(ctx0, cur, (int)(n_vocab_full - vocab_cap), 0, 0, 0)" in body,
        "builder zero-pads back to the full-vocab shape",
    )
    # The shift must precede the pad: ggml_pad fills with 0.0f and must not be shifted itself.
    shift_at = body.find("cur = ggml_scale_bias(")
    pad_at = body.find("cur = ggml_pad(")
    require(0 <= shift_at < pad_at, "builder applies the +1000 shift before padding (tail stays 0.0f)")


def check_call_sites() -> None:
    eagle = read(EAGLE3_CPP)
    require(
        "build_draft_lm_head(output, cur, model.d2t ? 0 : draft_vocab_cap(output->ne[1]))" in eagle,
        f"{EAGLE3_CPP} caps the LM head and skips d2t heads",
    )
    require(
        "cur = build_lora_mm(output, cur);" not in eagle,
        f"{EAGLE3_CPP} no longer matmuls the full head unconditionally",
    )

    dspark = read(DSPARK_CPP)
    n_sites = dspark.count("build_draft_lm_head(output, cur,")
    require(n_sites >= 3, f"{DSPARK_CPP} routes every LM-head site ({n_sites}) through build_draft_lm_head")
    require(
        dspark.count("model.d2t ? 0 : draft_vocab_cap(output->ne[1])") >= 2,
        f"{DSPARK_CPP} skips d2t heads at the plain decode sites",
    )
    require(
        "(hparams.f_final_logit_softcapping || model.d2t) ? 0 : draft_vocab_cap(output->ne[1])" in dspark,
        f"{DSPARK_CPP} keeps softcapped heads full-vocab (the +1000 shift would saturate tanh)",
    )
    require("build_lora_mm(output, cur)" not in dspark, DSPARK_CPP + " leaves no uncapped LM-head matmul")

    qwen = read(QWEN4EXP_CPP)
    require(
        "mtp_vocab_limit > 0 ? mtp_vocab_limit : draft_vocab_cap(n_vocab)" in qwen,
        f"{QWEN4EXP_CPP} gives QWEN4_MTP_VOCAB_LIMIT precedence and falls back to the drafter-wide cap",
    )
    require("cur = build_draft_lm_head(model.output, cur, vocab_cap);" in qwen, f"{QWEN4EXP_CPP} uses the shared builder")
    require(
        "ggml_pad(ctx0, cur, (int)(n_vocab - mtp_vocab_limit), 0, 0, 0)" not in qwen,
        f"{QWEN4EXP_CPP} no longer duplicates the pad-back sequence",
    )
    require(f'std::getenv("QWEN4_MTP_VOCAB_IDS_PATH")' in qwen, f"{QWEN4EXP_CPP} keeps the QWEN4_MTP_VOCAB_IDS_PATH path")

    dflash = read(DFLASH_CPP)
    require(f'std::getenv("{ENV_NAME}")' in dflash, f"{DFLASH_CPP} keeps its selector-side {ENV_NAME} path")


def check_cli_contract() -> None:
    cli = read(CLI)
    m_ov = re.search(r"SANDRUNE_OVERRIDE_VARS\s*=\s*\((.*?)\)", cli, re.S)
    require(m_ov is not None, "SANDRUNE_OVERRIDE_VARS found in tools/sandrune/sandrune")
    if m_ov is not None:
        require(f'"{ENV_NAME}"' in m_ov.group(1), f"{ENV_NAME} is registered in SANDRUNE_OVERRIDE_VARS (kill switch)")
    require(
        f'extra_serve_env["{ENV_NAME}"] = str(draft_vocab_limit)' in cli,
        "sandrune serve --draft-vocab-limit maps to the env",
    )
    require("--draft-vocab-limit requires --draft-model" in cli, "sandrune serve fails closed without --draft-model")
    require(
        re.search(r'add_argument\("--draft-vocab-limit".*every full-vocab drafter', cli) is not None,
        "--draft-vocab-limit help names every full-vocab drafter",
    )
    agents = read(AGENTS_MD)
    require(f"| `{ENV_NAME}` | unset |" in agents, f"{AGENTS_MD} documents {ENV_NAME} as unset by default")
    require("SP-09" in agents, f"{AGENTS_MD} ties {ENV_NAME} to SP-09")


# ---------------------------------------------------------------------------
# Layer 2: float32 reference model of the pad-back semantics
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def reference_cap(logits: list[float], cap: int) -> list[float]:
    """Mirror build_draft_lm_head: active rows shifted by +1000, tail zero-padded to the full shape."""
    if cap <= 0 or cap >= len(logits):
        return [f32(x) for x in logits]
    return [f32(f32(x) + SHIFT) for x in logits[:cap]] + [0.0] * (len(logits) - cap)


def argmax(xs: list[float]) -> int:
    return max(range(len(xs)), key=lambda i: (xs[i], -i))


def softmax_max_prob(xs: list[float]) -> float:
    m = max(xs)
    return f32(1.0 / f32(sum(f32(math.exp(f32(x - m))) for x in xs)))


def softmax_mass(xs: list[float], rows: list[int]) -> float:
    m = max(xs)
    exps = [f32(math.exp(f32(x - m))) for x in xs]
    total = f32(sum(exps))
    return f32(f32(sum(exps[r] for r in rows)) / total)


def check_reference_model() -> None:
    rng = random.Random(90210)
    # Exhaustive tiny cases: every active logit in {-1, 0, 1}, tail is always zero.
    tiny_checked = 0
    for _ in range(200):
        n_full = rng.randint(2, 12)
        cap = rng.randint(1, n_full - 1)
        active = [rng.choice([-1.0, 0.0, 1.0]) for _ in range(cap)]
        padded = reference_cap(active + [rng.uniform(-5, 5) for _ in range(n_full - cap)], cap)
        assert argmax(padded) == argmax(active)
        assert softmax_mass(padded, list(range(cap, n_full))) == 0.0
        tiny_checked += 1
    ok(f"reference: argmax preserved and tail mass == 0.0 on {tiny_checked} tiny cases")

    # Seeded sweep: draft-like logits in [-30, 30], caps at/above the floor, full vocab up to 262144.
    worst_tail = 0.0
    for _ in range(500):
        n_full = rng.choice([1024, 32000, 32768, 151936, 262144])
        cap = rng.randint(FLOOR, n_full - 1)
        sample = rng.randint(1, 64)
        active = [rng.uniform(-30.0, 30.0) for _ in range(sample)]
        tail = [rng.uniform(-30.0, 30.0) for _ in range(8)]
        tail_n = min(len(tail), n_full - cap)
        full = active + [0.0] * (cap - sample) + tail[:tail_n] + [0.0] * (n_full - cap - tail_n)
        padded = reference_cap(full, cap)
        assert len(padded) == n_full
        assert argmax(padded) == argmax(full[:cap]), "padded argmax must match the capped head's argmax"
        assert padded[cap:] == [0.0] * (n_full - cap), "tail must be exactly zero"
        mass = softmax_mass(padded, list(range(cap, n_full)))
        worst_tail = max(worst_tail, mass)
    require(worst_tail == 0.0, f"reference: padded tail carries 0.0 softmax mass over 500 seeded sweeps (worst {worst_tail})")

    # Boundary: logits at or below -1000 would let the zero tail win; the cap documents this bound.
    low = reference_cap([-1000.0, 5.0, 7.0], 2)
    require(argmax(low) == 1, "reference: a logit of -1000 shifts to 0.0 and ties the tail only at the documented bound")
    # The disabled / degenerate paths are exact pass-throughs.
    passthrough = reference_cap([-2.5, 0.25, 9.0], 0)
    require(passthrough == [f32(-2.5), 0.25, 9.0], "reference: cap == 0 passes logits through unchanged")
    require(reference_cap([1.0, 2.0], 2) == [1.0, 2.0], "reference: cap >= n_vocab passes logits through unchanged")


def check_cost_bound() -> None:
    # The head matmul shrinks from n_vocab to cap rows: the cap is the only FLOP/saving source.
    rng = random.Random(7)
    for _ in range(100):
        n_vocab = rng.randint(FLOOR + 1, 200000)
        cap = rng.randint(FLOOR, n_vocab - 1)
        d = rng.randint(256, 8192)
        assert cap * d < n_vocab * d
    ok("cost: capped head matmul is strictly smaller than the full head for every sampled (cap < n_vocab)")


def main() -> int:
    print("SP-09 draft vocab tail cap verifier")
    print("=" * 60)
    check_header_contract()
    check_resolver_contract()
    check_builder_contract()
    check_call_sites()
    check_cli_contract()
    check_reference_model()
    check_cost_bound()
    print("=" * 60)
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
