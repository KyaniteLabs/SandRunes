"""Sandrune Moonshot M3: Geometric KV Cache Phase 1 evaluation harness."""

from __future__ import annotations

HEAD_DIM = 128

# Exact ggml/src/ggml-quants.c & flash_attn_dequant.glsl IQ4_NL 16-entry codebook.
KVALUES_IQ4NL: tuple[int, ...] = (
    -127,
    -104,
    -83,
    -65,
    -49,
    -35,
    -22,
    -10,
    1,
    13,
    25,
    38,
    53,
    69,
    89,
    113,
)

# Strictly disjoint evaluation categories (required for stratified early-stop).
EVAL_STRATA: tuple[str, ...] = ("prose_long", "code_long", "retrieval_long")
