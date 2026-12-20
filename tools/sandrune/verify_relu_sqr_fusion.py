#!/usr/bin/env python3
"""Static-contract and negative-mutation verifier for the Vulkan RELU+SQR graph fusion.

The fusion collapses the LLM_FFN_RELU_SQR activation pair
    sqr(relu(x)) == max(x, 0)^2
(materialized by every nemotron_h_moe FFN/MoE layer) into a single fused
relu_sqr kernel, removing one kernel dispatch and one full VRAM round-trip per
layer. This script proves the source-level invariants that the fusion stays
opt-out-able, correctly gated, and numerically identical to the pair it
replaces:

1. The unary shader gains an `op_relu_sqr` whose body is exactly `max(x,0)` then
   `y*y`, with the pre-existing `op_relu`/`op_sqr` formulas left untouched.
2. The codegen, types, and runtime (ggml-vulkan.cpp) wire the fused pipeline and
   functions together.
3. The fusion is gated on `ggml_can_fuse_subgraph` (2 ops, single output) and on
   an exact RELU->SQR unary match, with a `GGML_VK_DISABLE_FUSE_RELU_SQR` escape
   hatch.
4. Every added line in the touched sources is verified as strictly ASCII by the
   shared preflight ASCII scan (re-checked here for the shader/generator).
"""

from __future__ import annotations

import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _check_ascii(path: pathlib.Path, text: str) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        for ch in line:
            if ord(ch) > 127:
                raise RuntimeError(f"Non-ASCII character {repr(ch)} at {path}:{lineno}")


def _extract_brace_block(src: str, header_re: str, label: str) -> str:
    m = re.search(header_re, src, flags=re.M)
    require(m is not None, f"Could not locate {label}")
    idx = src.find("{", m.end() - 1)
    require(idx >= 0, f"Could not locate opening brace for {label}")
    depth = 0
    in_str = False
    esc = False
    for pos in range(idx, len(src)):
        ch = src[pos]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise RuntimeError(f"Unbalanced braces while parsing {label}")


def verify_shader(sh: str) -> None:
    body = _extract_brace_block(sh, r"float\s+op_relu_sqr\s*\(\s*float\s+x\s*\)", "op_relu_sqr")
    flat = re.sub(r"\s+", " ", body).strip()
    require(re.search(r"max\(x, 0\.0f\)", flat) is not None,
            f"op_relu_sqr must apply relu(max(x, 0)): {flat}")
    require(re.search(r"return y \* y;", flat) is not None,
            f"op_relu_sqr must square the relu result (y * y): {flat}")
    require("x * x" not in flat,
            "op_relu_sqr must not square the raw input (that would drop the relu)")

    relu_body = re.sub(r"\s+", " ", _extract_brace_block(sh, r"float\s+op_relu\s*\(\s*float\s+x\s*\)", "op_relu")).strip()
    require(relu_body == "{ return max(x, 0.0f); }",
            f"op_relu formula changed unexpectedly: {relu_body}")
    sqr_body = re.sub(r"\s+", " ", _extract_brace_block(sh, r"float\s+op_sqr\s*\(\s*float\s+x\s*\)", "op_sqr")).strip()
    require(sqr_body == "{ return x * x; }",
            f"op_sqr formula changed unexpectedly: {sqr_body}")


def verify_codegen(gen: str) -> None:
    require('"relu_sqr"' in gen,
            "vulkan-shaders-gen.cpp must generate the relu_sqr unary shader variant")


def verify_types(types_h: str) -> None:
    require(re.search(r"vk_pipeline\s+pipeline_relu_sqr\[3\];", types_h) is not None,
            "ggml-vulkan-types.h missing pipeline_relu_sqr[3]")
    require(re.search(r"\bbool\s+fused_relu_sqr\s*\{\s*\};", types_h) is not None,
            "ggml-vulkan-types.h missing fused_relu_sqr flag")


def verify_runtime(vk: str) -> None:
    require("CREATE_UNARY(relu_sqr)" in vk,
            "ggml-vulkan.cpp must create the relu_sqr pipelines")

    env = _extract_brace_block(vk, r"static\s+bool\s+ggml_vk_disable_fuse_relu_sqr\s*\(\s*\)", "ggml_vk_disable_fuse_relu_sqr")
    require('getenv("GGML_VK_DISABLE_FUSE_RELU_SQR")' in env,
            "missing GGML_VK_DISABLE_FUSE_RELU_SQR escape hatch")

    can = _extract_brace_block(vk, r"static\s+bool\s+ggml_vk_can_fuse_relu_sqr\s*\([^)]*\)", "ggml_vk_can_fuse_relu_sqr")
    for pattern, msg in (
        (r"if\s*\(\s*ggml_vk_disable_fuse_relu_sqr\(\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "disable guard"),
        (r"\{\s*GGML_OP_UNARY\s*,\s*GGML_OP_UNARY\s*\}", "2-op UNARY,UNARY pattern"),
        (r"outputs\[\]\s*=\s*\{\s*node_idx\s*\+\s*1\s*\}", "single output = node_idx + 1"),
        (r"ggml_can_fuse_subgraph\(\s*cgraph\s*,\s*node_idx\s*,\s*2\s*,\s*ops\s*,\s*outputs\s*,\s*1\s*\)", "ggml_can_fuse_subgraph gate"),
        (r"ggml_get_unary_op\(\s*relu\s*\)\s*!=\s*GGML_UNARY_OP_RELU", "RELU unary match"),
        (r"ggml_get_unary_op\(\s*sqr\s*\)\s*!=\s*GGML_UNARY_OP_SQR", "SQR unary match"),
        (r"sqr->src\[0\]\s*!=\s*relu", "sqr input is the relu node"),
        (r"relu->type\s*!=\s*sqr->type", "matching dtype"),
        (r"ggml_are_same_shape\(\s*relu\s*,\s*sqr\s*\)", "matching shape"),
        (r"ggml_is_contiguous_rows\(\s*relu->src\[0\]\s*\)", "contiguous-rows input"),
    ):
        require(re.search(pattern, can, flags=re.S) is not None,
                f"ggml_vk_can_fuse_relu_sqr missing guard: {msg}")

    require("ctx->fused_relu_sqr = true;" in vk,
            "ggml-vulkan.cpp must set fused_relu_sqr when the fusion matches")
    require(vk.count("ctx->fused_relu_sqr = false;") >= 2,
            "fused_relu_sqr must reset in both the loop-top and need_disable reset blocks")

    bound = re.search(r"ggml_vk_can_fuse_relu_sqr\(cgraph, i\)", vk)
    require(bound is not None, "fusion chain must consult ggml_vk_can_fuse_relu_sqr")
    require("fusion_string = \"RELU_SQR\";" in vk,
            "fusion chain must label the RELU_SQR fusion")

    exec_fn = _extract_brace_block(vk, r"void\s+ggml_vk_relu_sqr\s*\([^)]*\)", "ggml_vk_relu_sqr")
    require("pipeline_relu_sqr[" in exec_fn,
            "ggml_vk_relu_sqr must select the fused relu_sqr pipeline")

    dispatch = vk.find("if (ctx->fused_relu_sqr) {")
    unary_mul_dispatch = vk.find("ggml_vk_unary_mul(ctx, compute_ctx, cgraph, node_idx)")
    require(dispatch != -1, "UNARY dispatch must handle fused_relu_sqr")
    require(dispatch < unary_mul_dispatch,
            "fused_relu_sqr dispatch must precede the generic num_additional_fused_ops path")

    # Negative check: the fused dispatch must write the sqr node, not the relu node.
    require("cgraph->nodes[node_idx + ctx->num_additional_fused_ops]" in vk[dispatch:dispatch + 400],
            "fused_relu_sqr dispatch must target node_idx + num_additional_fused_ops (the sqr output)")


def run_negative_mutation_self_tests(sources: dict[str, str]) -> int:
    mutations = [
        ("shader", "return y * y;", "return x * x;", "sqr_raw_input_drops_relu"),
        ("shader", "const float y = max(x, 0.0f);", "const float y = min(x, 0.0f);", "relu_inverted_to_min"),
        ("ggml_vulkan", "ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU", "false", "relu_op_check_removed"),
        ("ggml_vulkan", "ggml_get_unary_op(sqr)  != GGML_UNARY_OP_SQR", "false", "sqr_op_check_removed"),
        ("ggml_vulkan", "ctx->fused_relu_sqr = true;", "ctx->fused_relu_sqr = false;", "flag_never_set"),
        ("types", "bool fused_relu_sqr {};", "", "flag_field_removed"),
        ("codegen", '"relu_sqr"', '"relu_sqr_disabled"', "generator_variant_removed"),
    ]
    for key, old, new, label in mutations:
        mut = dict(sources)
        require(old in mut[key], f"Mutation anchor missing for {label} in {key}")
        mut[key] = mut[key].replace(old, new, 1)
        rejected = False
        try:
            verify_source_contracts(mut)
        except RuntimeError:
            rejected = True
        require(rejected, f"Negative mutation {label} escaped verify_source_contracts!")
    return len(mutations)


def verify_source_contracts(sources: dict[str, str]) -> None:
    verify_shader(_strip_cpp_comments(sources["shader"]))
    verify_codegen(_strip_cpp_comments(sources["codegen"]))
    verify_types(_strip_cpp_comments(sources["types"]))
    verify_runtime(_strip_cpp_comments(sources["ggml_vulkan"]))


def main() -> int:
    paths = {
        "shader":  REPO / "ggml/src/ggml-vulkan/vulkan-shaders/unary.comp",
        "codegen": REPO / "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp",
        "types":   REPO / "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
        "ggml_vulkan": REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
    }
    sources: dict[str, str] = {}
    for key, path in paths.items():
        require(path.exists(), f"Missing file {path}")
        txt = path.read_text(encoding="utf-8")
        sources[key] = txt

    for key in ("shader", "codegen"):
        _check_ascii(paths[key], sources[key])

    self_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    _check_ascii(pathlib.Path(__file__), self_txt)
    require(re.search(r"^\s*assert\b", self_txt, flags=re.M) is None,
            "Bare assert found in verify_relu_sqr_fusion.py")

    verify_source_contracts(sources)
    n_mutations = run_negative_mutation_self_tests(sources)

    print(f"verify_relu_sqr_fusion: RELU+SQR fusion contracts + {n_mutations} negative mutations PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
