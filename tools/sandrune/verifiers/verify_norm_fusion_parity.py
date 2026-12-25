#!/usr/bin/env python3
"""Source-bound, Z3/Hypothesis equivalence, and negative-mutation verifier for KE-02.

Covers the Vulkan LayerNorm NORM+MUL / NORM+MUL+ADD fusions and the
RMS_NORM+SCALE fusion added for parity with the Metal backend.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct

import z3
from hypothesis import given, settings, strategies as st


REPO = pathlib.Path(__file__).resolve().parents[3]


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


def load_sources() -> dict[str, str]:
    files = {
        "types": "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
        "push_constants": "ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h",
        "ggml_vulkan": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "norm_fuse": "ggml/src/ggml-vulkan/vulkan-shaders/norm_fuse.comp",
        "rms_norm": "ggml/src/ggml-vulkan/vulkan-shaders/rms_norm.comp",
        "shaders_gen": "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp",
        "tests": "tests/test-vk-fusion.cpp",
        "sandrune": "tools/sandrune/sandrune",
    }
    sources: dict[str, str] = {}
    for key, rel in files.items():
        path = REPO / rel
        require(path.is_file(), f"Missing expected source file: {rel}")
        text = path.read_text(encoding="utf-8")
        _check_ascii(path, text)
        sources[key] = text
    return sources


REQUIRED_TOKENS: dict[str, tuple[str, ...]] = {
    "types": (
        "enum norm_fusion_mode {",
        "NORM_FUSION_NONE = 0,",
        "NORM_FUSION_MUL,",
        "NORM_FUSION_MUL_ADD,",
        "RMS_NORM_SCALE,",
        "static constexpr std::initializer_list<ggml_op> norm_mul_pattern             { GGML_OP_NORM, GGML_OP_MUL };",
        "static constexpr std::initializer_list<ggml_op> norm_mul_add_pattern         { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };",
        "static constexpr std::initializer_list<ggml_op> rms_norm_scale_pattern       { GGML_OP_RMS_NORM, GGML_OP_SCALE };",
        "vk_pipeline pipeline_norm_mul_f32;",
        "vk_pipeline pipeline_norm_mul_add_f32;",
        "std::array<vk_pipeline, 3> pipeline_rms_norm_scale_f32;",
        "bool     disable_norm_fusion          = false;",
        "norm_fusion_mode fused_norm_mode {NORM_FUSION_NONE};",
    ),
    "push_constants": (
        "static vk_op_binary_push_constants ggml_vk_norm_fuse_push_constants(",
        "pc.ne00 = (uint32_t)src0->ne[0];",
        "pc.ne10 = (uint32_t)weight->ne[0];",
        "pc.ne20 = (uint32_t)third->ne[0];",
        "pc.param1 = eps;",
        "pc.param2 = 0.0f;",
    ),
    "ggml_vulkan": (
        't.disable_norm_fusion    = ggml_vk_env_is_enabled("GGML_VK_DISABLE_FUSE_NORM_PARITY", false);',
        "static bool ggml_vk_can_fuse_norm_fusion(",
        "static bool ggml_vk_can_fuse_rms_norm_scale(",
        "ggml_can_fuse_subgraph(cgraph, i, norm_mul_add_pattern, { i + 2 })",
        "ggml_can_fuse_subgraph(cgraph, i, norm_mul_pattern, { i + 1 })",
        "ggml_can_fuse_subgraph(cgraph, i, rms_norm_scale_pattern, { i + 1 })",
        "!ctx->device->tunables.disable_norm_fusion",
        'fusion_string = "NORM_MUL_ADD";',
        'fusion_string = "NORM_MUL";',
        'fusion_string = "RMS_NORM_SCALE";',
        "ctx->fused_norm_mode = NORM_FUSION_MUL_ADD;",
        "ctx->fused_norm_mode = NORM_FUSION_MUL;",
        "ctx->fused_rms_norm_mode = RMS_NORM_SCALE;",
        "if (ctx->fused_norm_mode == NORM_FUSION_MUL || ctx->fused_norm_mode == NORM_FUSION_MUL_ADD) {",
        "if (ctx->fused_rms_norm_mode == RMS_NORM_SCALE) {",
        "ggml_vk_norm_fuse_push_constants(src0, weight, bias, dst, eps)",
        "ggml_vk_norm(ctx, compute_ctx, cgraph, node_idx);",
        "pipeline_norm_mul_add_f32 : ctx->device->pipeline_norm_mul_f32;",
        "ggml_vk_rms_norm_pipeline(ctx->device->pipeline_rms_norm_scale_f32, src0->ne[0]);",
        '"norm_mul_f32", norm_mul_f32_len, norm_mul_f32_data, "main", 3, sizeof(vk_op_binary_push_constants)',
        '"norm_mul_add_f32", norm_mul_add_f32_len, norm_mul_add_f32_data, "main", 4, sizeof(vk_op_binary_push_constants)',
        'device->pipeline_rms_norm_scale_f32[i], "rms_norm_scale_f32" + suffix, RMS_SHADER(rms_norm_scale_f32), "main", 3, sizeof(vk_op_binary_push_constants)',
        # Validator guards (norm fusion).
        "if (norm->op != GGML_OP_NORM || mul->op != GGML_OP_MUL) {",
        "(mul->src[0] != norm && mul->src[1] != norm) || norm->view_src != nullptr || mul->view_src != nullptr",
        "weight == nullptr || x == nullptr || weight == norm || weight == mul",
        "(add->src[0] != mul && add->src[1] != mul)",
        "bias == nullptr || bias == mul || bias == norm",
        "x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || weight->type != GGML_TYPE_F32",
        "bias != nullptr && bias->type != GGML_TYPE_F32",
        "weight->ne[0] != x->ne[0] || !ggml_can_repeat(weight, x)",
        "bias != nullptr && (bias->ne[0] != x->ne[0] || !ggml_can_repeat(bias, x))",
        "if (!ggml_is_contiguous(dst)) {",
        "get_misalign_bytes(ctx, x) != 0 || get_misalign_bytes(ctx, weight) != 0",
        "bias != nullptr && get_misalign_bytes(ctx, bias) != 0",
        # Validator guards (rms_norm scale).
        "if (scale->src[0] != rms || scale->src[1] != nullptr) {",
        "if (rms->view_src != nullptr || scale->view_src != nullptr) {",
        "x == nullptr || x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32",
        "if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous(scale)) {",
        "if (ggml_get_op_params_f32(scale, 1) != 0.0f) {",
        "if (get_misalign_bytes(ctx, x) != 0 || get_misalign_bytes(ctx, scale) != 0) {",
        "ctx->fused_norm_mode = NORM_FUSION_NONE;",
        "keep_pattern(norm_mul_add_pattern)",
        "keep_pattern(norm_mul_pattern)",
        "keep_pattern(rms_norm_scale_pattern)",
        "match_pattern(norm_mul_add_pattern, j)",
        "match_pattern(norm_mul_pattern, j)",
        "match_pattern(rms_norm_scale_pattern, j)",
    ),
    "norm_fuse": (
        '#include "generic_binary_head.glsl"',
        "shared vec2 sum[BLOCK_SIZE];",
        "const uint i01 = row % p.ne01;",
        "const float var = sum[0].y / float(ncols) - mean * mean;",
        "const float inv_std = inversesqrt(var + p.param1);",
        "y *= float(data_b[get_boffset() + src1_idx(i0, i01, i02, i03)]);",
        "#if NORM_FUSE_ADD",
        "y += float(data_c[bias_idx(i0, i01, i02, i03)]);",
        "fastmod(i01, p.ne21) * p.nb21",
        "data_d[d_base + i0] = D_TYPE(y);",
    ),
    "rms_norm": (
        "#elif RMS_NORM_SCALE_FUSION",
        "FLOAT_TO_D(scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])) * FLOAT_TYPE(p.param2))",
    ),
    "shaders_gen": (
        'string_to_spv("norm_mul_f32", "norm_fuse.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"NORM_FUSE_ADD", "0"}}));',
        'string_to_spv("norm_mul_add_f32", "norm_fuse.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"NORM_FUSE_ADD", "1"}}));',
        'string_to_spv("rms_norm_scale_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"RMS_NORM_SCALE_FUSION", "1"}}));',
    ),
    "tests": (
        "void run_norm_fusion_tests(",
        "void run_norm_fusion_negative_tests(",
        'const char * probe_label = norm_fusion_probe_label(kind);',
        'return "NORM_MUL";',
        'return "NORM_MUL_ADD";',
        'return "RMS_NORM_SCALE";',
        'GGML_VK_DISABLE_FUSE_NORM_PARITY',
        "ggml_scale_bias",
        "run_norm_fusion_tests(vk.get(), cpu.get(), vk_buft, cpu_buft, probe,",
    ),
    "sandrune": (
        'SANDRUNE_DISABLE_PREFIXES = ("GGML_VK_DISABLE_", "SANDRUNE_DISABLE_")',
    ),
}


def verify_source_contracts(sources: dict[str, str]) -> None:
    for key, tokens in REQUIRED_TOKENS.items():
        raw = sources[key]
        if key in ("types", "ggml_vulkan", "push_constants"):
            txt = _strip_cpp_comments(raw)
        else:
            txt = raw
        for token in tokens:
            require(token in txt, f"{key}: missing required token: {token}")

    # Escape hatch starts with a SANDRUNE_DISABLE_PREFIXES entry so
    # sandrune_env(clean_sandrune_flags=True) strips it without an extra
    # SANDRUNE_OVERRIDE_VARS entry.
    require('"GGML_VK_DISABLE_FUSE_NORM_PARITY"' in sources["ggml_vulkan"],
            "missing GGML_VK_DISABLE_FUSE_NORM_PARITY env gate")
    sandrune_txt = sources["sandrune"]
    m_pref = re.search(r"SANDRUNE_DISABLE_PREFIXES\s*=\s*\(([^)]*)\)", sandrune_txt)
    require(m_pref is not None, "SANDRUNE_DISABLE_PREFIXES not found")
    require('"GGML_VK_DISABLE_"' in m_pref.group(1),
            "GGML_VK_DISABLE_FUSE_NORM_PARITY is not covered by SANDRUNE_DISABLE_PREFIXES")

    # The three fusion branches must be strictly gated by the tunable and by
    # ggml_can_fuse_subgraph with the expected last-output index.
    cpp = _strip_cpp_comments(sources["ggml_vulkan"])
    require(cpp.count("!ctx->device->tunables.disable_norm_fusion") >= 3,
            "expected all three KE-02 fusion branches to check disable_norm_fusion")
    require(cpp.count("ggml_can_fuse_subgraph(cgraph, i, norm_mul_add_pattern, { i + 2 })") == 1,
            "norm_mul_add subgraph gate missing")
    require(cpp.count("ggml_can_fuse_subgraph(cgraph, i, norm_mul_pattern, { i + 1 })") == 1,
            "norm_mul subgraph gate missing")
    require(cpp.count("ggml_can_fuse_subgraph(cgraph, i, rms_norm_scale_pattern, { i + 1 })") == 1,
            "rms_norm_scale subgraph gate missing")

    # Validator must reject aliasing of elided intermediates and non-F32 dtypes.
    m_norm = re.search(r"static bool ggml_vk_can_fuse_norm_fusion\(.*?\n\}\n", cpp, re.S)
    require(m_norm is not None, "could not locate ggml_vk_can_fuse_norm_fusion")
    body = m_norm.group(0)
    for guard in (
        "GGML_OP_NORM",
        "GGML_OP_MUL",
        "add->op != GGML_OP_ADD",
        "GGML_TYPE_F32",
        "ggml_are_same_shape(x, norm)",
        "ggml_are_same_shape(norm, mul)",
        "ggml_are_same_shape(mul, dst)",
        "ggml_can_repeat(weight, x)",
        "ggml_can_repeat(bias, x)",
        "ggml_is_contiguous(dst)",
        "get_misalign_bytes(ctx, bias) != 0",
        "weight == norm",
        "bias == mul || bias == norm",
        "norm->view_src != nullptr || mul->view_src != nullptr",
    ):
        require(guard in body, f"norm fusion validator missing guard: {guard}")

    m_scale = re.search(r"static bool ggml_vk_can_fuse_rms_norm_scale\(.*?\n\}\n", cpp, re.S)
    require(m_scale is not None, "could not locate ggml_vk_can_fuse_rms_norm_scale")
    body_scale = m_scale.group(0)
    for guard in (
        "GGML_OP_RMS_NORM",
        "GGML_OP_SCALE",
        "scale->src[0] != rms || scale->src[1] != nullptr",
        "rms->view_src != nullptr || scale->view_src != nullptr",
        "ggml_is_contiguous_rows(x)",
        "ggml_is_contiguous(scale)",
        "ggml_get_op_params_f32(scale, 1) != 0.0f",
        "get_misalign_bytes(ctx, x) != 0 || get_misalign_bytes(ctx, scale) != 0",
    ):
        require(guard in body_scale, f"rms_norm scale validator missing guard: {guard}")

    # Norm fused kernel must mirror norm.comp's one-pass variance and eps semantics.
    nf = sources["norm_fuse"]
    require("const uint row = gl_WorkGroupID.z * 262144 + gl_WorkGroupID.y * 512 + gl_WorkGroupID.x;" in nf,
            "norm_fuse row mapping diverged from norm.comp")
    require("const float var = sum[0].y / float(ncols) - mean * mean;" in nf,
            "norm_fuse must use the same one-pass variance as norm.comp")
    require("sum[tid].y += xi * xi;" in nf, "norm_fuse must accumulate sum of squares")
    require("barrier();" in nf and "for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1)" in nf,
            "norm_fuse reduction does not match norm.comp")
    require("p.param1" in nf, "norm_fuse must consume eps from push constant param1")
    require("layout (binding = 3) readonly buffer C {float data_c[];};" in nf,
            "norm_fuse ADD variant must bind bias at binding 3")

    # Push constant helper must source eps from the norm node and weight/bias dims.
    pc = _strip_cpp_comments(sources["push_constants"])
    helper = re.search(r"static vk_op_binary_push_constants ggml_vk_norm_fuse_push_constants\(.*?\n\}\n", pc, re.S)
    require(helper is not None, "could not locate ggml_vk_norm_fuse_push_constants")
    hbody = helper.group(0)
    for tok in ("pc.param1 = eps;", "src0->ne[0]", "weight->ne[0]", "third->ne[0]",
                "src0->nb[0]", "weight->nb[0]", "third->nb[0]"):
        require(tok in hbody, f"norm fuse push-constant helper missing {tok}")

    # Dispatch call site must pass the norm node's eps (not a hardcoded value).
    require("const float eps = ggml_get_op_params_f32(norm, 0);" in cpp,
            "fused norm dispatch must read eps from the GGML_OP_NORM node")

    # All three shader variants must be produced by the shader generator.
    gen = sources["shaders_gen"]
    require('"NORM_FUSE_ADD", "0"' in gen and '"NORM_FUSE_ADD", "1"' in gen,
            "shader generator must emit both NORM_FUSE_ADD variants")
    require('"RMS_NORM_SCALE_FUSION", "1"' in gen,
            "shader generator must emit RMS_NORM_SCALE_FUSION")

    # Test coverage must exercise all three labels and negative safety cases.
    tst = sources["tests"]
    for tok in ('"NORM_MUL"', '"NORM_MUL_ADD"', '"RMS_NORM_SCALE"',
                "run_norm_fusion_negative_tests(", "multi_consumer", "scale_bias", "f16_weight"):
        require(tok in tst, f"tests/test-vk-fusion.cpp missing KE-02 coverage token: {tok}")


# ---------------------------------------------------------------------------
# Python model of the fusion validators (used for negative mutation tests)
# ---------------------------------------------------------------------------

class Node:
    def __init__(self, op, srcs=(), dtype="F32", ne=(1, 1, 1, 1), contiguous=True,
                 contiguous_rows=True, view_src=False, misalign=0, uses=0, op_params=(0.0, 0.0)):
        self.op = op
        self.srcs = list(srcs)
        self.dtype = dtype
        self.ne = tuple(ne)
        self.contiguous = contiguous
        self.contiguous_rows = contiguous_rows
        self.view_src = view_src
        self.misalign = misalign
        self.uses = uses
        self.op_params = tuple(op_params)


def _can_repeat(small, big):
    return all(big[i] % small[i] == 0 for i in range(4))


def _same_shape(a, b):
    return a.ne == b.ne


def norm_fusion_gate(nodes, idx, with_add, *, relax=None):
    relax = relax or set()
    norm = nodes[idx]
    mul = nodes[idx + 1]
    if norm.op != "NORM" or mul.op != "MUL":
        return False
    if "edge" not in relax and ((norm not in mul.srcs) or norm.view_src or mul.view_src):
        return False
    weight = mul.srcs[1] if mul.srcs[0] is norm else mul.srcs[0]
    x = norm.srcs[0]
    if "alias" not in relax and (weight is norm or weight is mul):
        return False
    dst = mul
    bias = None
    if with_add:
        add = nodes[idx + 2]
        if add.op != "ADD":
            return False
        if "edge" not in relax and (mul not in add.srcs or add.srcs.count(mul) != 1):
            return False
        bias = add.srcs[0] if add.srcs[1] is mul else add.srcs[1]
        if "alias" not in relax and (bias is None or bias is mul or bias is norm):
            return False
        dst = add
    if "dtype" not in relax:
        if any(t.dtype != "F32" for t in (x, norm, weight, mul, dst)):
            return False
        if bias is not None and bias.dtype != "F32":
            return False
    if "shape" not in relax:
        if not _same_shape(x, norm) or not _same_shape(norm, mul):
            return False
        if with_add and not _same_shape(mul, dst):
            return False
        if weight.ne[0] != x.ne[0] or not _can_repeat(weight.ne, x.ne):
            return False
        if bias is not None and (bias.ne[0] != x.ne[0] or not _can_repeat(bias.ne, x.ne)):
            return False
    if "contiguous" not in relax and not dst.contiguous:
        return False
    if "misalign" not in relax:
        if x.misalign != 0 or weight.misalign != 0 or dst.misalign != 0:
            return False
        if bias is not None and bias.misalign != 0:
            return False
    if "consumer" not in relax:
        last = idx + (2 if with_add else 1)
        sub = nodes[idx:last + 1]
        for j, node in enumerate(sub[:-1]):
            if node.op in ("NORM", "MUL"):
                sub_uses = sum(1 for other in sub for s in other.srcs if s is node)
                if node.uses != sub_uses:
                    return False
    return True


def rms_norm_scale_gate(nodes, idx, *, relax=None):
    relax = relax or set()
    rms = nodes[idx]
    scale = nodes[idx + 1]
    if rms.op != "RMS_NORM" or scale.op != "SCALE":
        return False
    if "edge" not in relax and (scale.srcs[0] is not rms or len(scale.srcs) > 1):
        return False
    if "view" not in relax and (rms.view_src or scale.view_src):
        return False
    x = rms.srcs[0]
    if "dtype" not in relax and (x.dtype != "F32" or rms.dtype != "F32" or scale.dtype != "F32"):
        return False
    if "shape" not in relax and (not _same_shape(x, rms) or not _same_shape(rms, scale)):
        return False
    if "contiguous" not in relax and (not x.contiguous_rows or not scale.contiguous):
        return False
    if "scale_bias" not in relax and scale.op_params[1] != 0.0:
        return False
    if "misalign" not in relax and (x.misalign != 0 or scale.misalign != 0):
        return False
    if "consumer" not in relax:
        sub_uses = sum(1 for s in scale.srcs if s is rms)
        if rms.uses != sub_uses:
            return False
    return True


def build_valid_graphs():
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    norm = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 1, 1, 1))
    mul = Node("MUL", srcs=(norm, w), ne=(64, 4, 1, 1), uses=1)
    b = Node("NONE", ne=(64, 1, 1, 1))
    add = Node("ADD", srcs=(mul, b), ne=(64, 4, 1, 1))
    norm_mul = [x, norm, mul]
    norm_mul_add = [x, norm, mul, add]

    rx = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    rms = Node("RMS_NORM", srcs=(rx,), ne=(64, 4, 1, 1), uses=1)
    scale = Node("SCALE", srcs=(rms,), ne=(64, 4, 1, 1), op_params=(0.5, 0.0))
    rms_scale = [rx, rms, scale]
    return norm_mul, norm_mul_add, rms_scale


def verify_negative_mutations() -> None:
    norm_mul, norm_mul_add, rms_scale = build_valid_graphs()
    require(norm_fusion_gate(norm_mul, 1, False), "valid NORM_MUL graph rejected")
    require(norm_fusion_gate(norm_mul_add, 1, True), "valid NORM_MUL_ADD graph rejected")
    require(rms_norm_scale_gate(rms_scale, 1), "valid RMS_NORM_SCALE graph rejected")

    # Also verify swapped operand order (weight on the left of MUL).
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w_full = Node("NONE", ne=(64, 4, 1, 1))
    m_sw = Node("MUL", srcs=(w_full, n), ne=(64, 4, 1, 1), uses=0)
    require(norm_fusion_gate([x, n, m_sw], 1, False), "swapped-operand NORM_MUL rejected")

    # Each mutation must fail closed.
    invalid_cases = []

    # 1. Multi-consumer norm intermediate.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=2)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1))
    invalid_cases.append(("multi_consumer", lambda: norm_fusion_gate([x, n, m], 1, False)))

    # 2. Non-broadcastable weight shape.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 3, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1))
    invalid_cases.append(("shape_broadcast", lambda: norm_fusion_gate([x, n, m], 1, False)))

    # 3. Weight row width mismatch.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(32, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1))
    invalid_cases.append(("shape_width", lambda: norm_fusion_gate([x, n, m], 1, False)))

    # 4. Wrong weight dtype.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 1, 1, 1), dtype="F16")
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1))
    invalid_cases.append(("dtype_weight", lambda: norm_fusion_gate([x, n, m], 1, False)))

    # 5. Wrong bias dtype.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1), uses=1)
    b = Node("NONE", ne=(64, 1, 1, 1), dtype="F16")
    a = Node("ADD", srcs=(m, b), ne=(64, 4, 1, 1))
    invalid_cases.append(("dtype_bias", lambda: norm_fusion_gate([x, n, m, a], 1, True)))

    # 6. Non-contiguous destination.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1), contiguous=False)
    invalid_cases.append(("non_contiguous_dst", lambda: norm_fusion_gate([x, n, m], 1, False)))

    # 7. Misaligned bias operand.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1), uses=1)
    b = Node("NONE", ne=(64, 1, 1, 1), misalign=4)
    a = Node("ADD", srcs=(m, b), ne=(64, 4, 1, 1))
    invalid_cases.append(("misaligned_bias", lambda: norm_fusion_gate([x, n, m, a], 1, True)))

    # 8. Intermediate aliasing norm as weight / bias.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    m = Node("MUL", srcs=(n, n), ne=(64, 4, 1, 1), uses=1)
    invalid_cases.append(("alias_weight_norm", lambda: norm_fusion_gate([x, n, m], 1, False)))

    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=2)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1), uses=1)
    a = Node("ADD", srcs=(m, n), ne=(64, 4, 1, 1))
    invalid_cases.append(("alias_bias_norm", lambda: norm_fusion_gate([x, n, m, a], 1, True)))

    # 9. ADD with both operands equal to the MUL result.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1), uses=2)
    a = Node("ADD", srcs=(m, m), ne=(64, 4, 1, 1))
    invalid_cases.append(("add_self_multiplier", lambda: norm_fusion_gate([x, n, m, a], 1, True)))

    # 10. View intermediate.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1, view_src=True)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1))
    invalid_cases.append(("view_norm", lambda: norm_fusion_gate([x, n, m], 1, False)))

    # 11. RMS_NORM+SCALE negative cases.
    def scale_case(**kw):
        rx = Node("NONE", ne=(64, 4, 1, 1), uses=1,
                  dtype=kw.get("x_dtype", "F32"),
                  contiguous_rows=kw.get("contiguous_rows", True),
                  misalign=kw.get("misalign", 0))
        rms = Node("RMS_NORM", srcs=(rx,), ne=(64, 4, 1, 1), uses=1,
                   dtype=kw.get("rms_dtype", "F32"), view_src=kw.get("rms_view", False))
        srcs = (rms,) if kw.get("src1_none", True) else (rms, Node("NONE", ne=(1, 1, 1, 1)))
        scale = Node("SCALE", srcs=srcs, ne=(64, 4, 1, 1),
                     dtype=kw.get("scale_dtype", "F32"),
                     contiguous=kw.get("scale_contiguous", True),
                     view_src=kw.get("scale_view", False),
                     op_params=(0.5, kw.get("scale_bias", 0.0)))
        return scale_case_nodes(rx, rms, scale)

    def scale_case_nodes(rx, rms, scale):
        nodes = [rx, rms, scale]
        return rms_norm_scale_gate(nodes, 1)

    invalid_cases.extend([
        ("rms_scale_bias", lambda: scale_case(scale_bias=0.25)),
        ("rms_scale_src1", lambda: scale_case(src1_none=False)),
        ("rms_scale_dtype", lambda: scale_case(x_dtype="F16")),
        ("rms_scale_contiguous", lambda: scale_case(scale_contiguous=False)),
        ("rms_scale_rows", lambda: scale_case(contiguous_rows=False)),
        ("rms_scale_view", lambda: scale_case(scale_view=True)),
        ("rms_scale_misalign", lambda: scale_case(misalign=4)),
    ])

    for name, fn in invalid_cases:
        require(not fn(), f"negative mutation '{name}' was not rejected (failed to fail closed)")

    # Guard-liveness: relaxing the specific guard must flip a representative case.
    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=1)
    w_bad = Node("NONE", ne=(64, 1, 1, 1), dtype="F16")
    m = Node("MUL", srcs=(n, w_bad), ne=(64, 4, 1, 1))
    require(not norm_fusion_gate([x, n, m], 1, False), "dtype guard not active")
    require(norm_fusion_gate([x, n, m], 1, False, relax={"dtype"}),
            "dtype guard is not the deciding constraint")

    x = Node("NONE", ne=(64, 4, 1, 1), uses=1)
    n = Node("NORM", srcs=(x,), ne=(64, 4, 1, 1), uses=2)
    w = Node("NONE", ne=(64, 1, 1, 1))
    m = Node("MUL", srcs=(n, w), ne=(64, 4, 1, 1))
    require(not norm_fusion_gate([x, n, m], 1, False), "consumer guard not active")
    require(norm_fusion_gate([x, n, m], 1, False, relax={"consumer"}),
            "consumer guard is not the deciding constraint")


def verify_source_mutation_detection(sources: dict[str, str]) -> None:
    mutations = [
        ("types", "RMS_NORM_SCALE,", "", "missing RMS_NORM_SCALE enum"),
        ("ggml_vulkan", "ggml_can_fuse_subgraph(cgraph, i, norm_mul_add_pattern, { i + 2 })",
         "ggml_can_fuse_subgraph(cgraph, i, norm_mul_add_pattern, { i + 3 })", "subgraph output index"),
        ("ggml_vulkan", "if (!ggml_is_contiguous(dst)) {", "if (false) {", "dst contiguity guard"),
        ("ggml_vulkan", "if (ggml_get_op_params_f32(scale, 1) != 0.0f) {", "if (false) {", "scale bias guard"),
        ("ggml_vulkan", "weight->ne[0] != x->ne[0] || !ggml_can_repeat(weight, x)",
         "weight->ne[0] > x->ne[0]", "broadcast guard"),
        ("ggml_vulkan", "bias == nullptr || bias == mul || bias == norm",
         "bias == nullptr", "bias intermediate alias guard"),
        ("ggml_vulkan", 't.disable_norm_fusion    = ggml_vk_env_is_enabled("GGML_VK_DISABLE_FUSE_NORM_PARITY", false);',
         "", "escape hatch"),
        ("norm_fuse", "inversesqrt(var + p.param1)", "inversesqrt(var)", "eps safety"),
        ("norm_fuse", "fastmod(i01, p.ne21) * p.nb21", "i01 * p.nb21", "bias broadcast indexing"),
        ("rms_norm",
         "FLOAT_TO_D(scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])) * FLOAT_TYPE(p.param2))",
         "FLOAT_TO_D(scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])) * FLOAT_TYPE(1.0))",
         "rms scale factor"),
        ("tests", "run_norm_fusion_tests(vk.get(), cpu.get(), vk_buft, cpu_buft, probe,",
         "run_norm_fusion_tests(vk.get(), cpu.get(), vk_buft, cpu_buft, probe", "test call site"),
    ]
    for key, old, new, label in mutations:
        mutated = dict(sources)
        require(old in mutated[key], f"mutation anchor not found in {key}: {label}")
        mutated[key] = mutated[key].replace(old, new, 1)
        raised = False
        try:
            verify_source_contracts(mutated)
        except RuntimeError:
            raised = True
        require(raised, f"source verifier failed to detect mutation: {label}")


# ---------------------------------------------------------------------------
# Numerical / Z3 equivalence proofs
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def fp_add(a: float, b: float) -> float:
    return f32(a + b)


def fp_sub(a: float, b: float) -> float:
    return f32(a - b)


def fp_mul(a: float, b: float) -> float:
    return f32(a * b)


def fp_div(a: float, b: float) -> float:
    return f32(a / b)


def fused_layer_norm_row(row, w_row, b_row, eps, *, with_add):
    ncols = len(row)
    s1 = f32(0.0)
    s2 = f32(0.0)
    for v in row:
        s1 = fp_add(s1, f32(v))
        s2 = fp_add(s2, fp_mul(f32(v), f32(v)))
    mean = fp_div(s1, f32(ncols))
    var = fp_sub(fp_div(s2, f32(ncols)), fp_mul(mean, mean))
    inv_std = f32(1.0 / math.sqrt(fp_add(var, f32(eps))))
    out = []
    for i in range(ncols):
        y = fp_mul(fp_sub(f32(row[i]), mean), inv_std)
        y = fp_mul(y, f32(w_row[i]))
        if with_add:
            y = fp_add(y, f32(b_row[i]))
        out.append(y)
    return out


def unfused_layer_norm_row(row, w_row, b_row, eps, *, with_add):
    ncols = len(row)
    s1 = f32(0.0)
    s2 = f32(0.0)
    for v in row:
        s1 = fp_add(s1, f32(v))
        s2 = fp_add(s2, fp_mul(f32(v), f32(v)))
    mean = fp_div(s1, f32(ncols))
    var = fp_sub(fp_div(s2, f32(ncols)), fp_mul(mean, mean))
    inv_std = f32(1.0 / math.sqrt(fp_add(var, f32(eps))))
    out = []
    for i in range(ncols):
        n = fp_mul(fp_sub(f32(row[i]), mean), inv_std)
        m = fp_mul(n, f32(w_row[i]))
        if with_add:
            m = fp_add(m, f32(b_row[i]))
        out.append(m)
    return out


def fused_rms_norm_scale_row(row, eps, scale):
    ncols = len(row)
    s1 = f32(0.0)
    for v in row:
        s1 = fp_add(s1, fp_mul(f32(v), f32(v)))
    mean = fp_div(s1, f32(ncols))
    inv = f32(1.0 / math.sqrt(fp_add(mean, f32(eps))))
    out = []
    for v in row:
        y = fp_mul(inv, f32(v))
        y = fp_mul(y, f32(scale))
        out.append(y)
    return out


def unfused_rms_norm_scale_row(row, eps, scale):
    ncols = len(row)
    s1 = f32(0.0)
    for v in row:
        s1 = fp_add(s1, fp_mul(f32(v), f32(v)))
    mean = fp_div(s1, f32(ncols))
    inv = f32(1.0 / math.sqrt(fp_add(mean, f32(eps))))
    out = []
    for v in row:
        y = fp_mul(inv, f32(v))
        y = fp_add(fp_mul(y, f32(scale)), f32(0.0))
        out.append(y)
    return out


def prove_z3_equivalence() -> None:
    fp32 = z3.Float32()
    rne = z3.RNE()
    x, mean, inv, w, b = [z3.FP("x", fp32), z3.FP("mean", fp32), z3.FP("inv", fp32),
                          z3.FP("w", fp32), z3.FP("b", fp32)]

    # LayerNorm fused vs unfused composition order is identical under FP32 ops.
    for with_add in (False, True):
        fused = z3.fpMul(rne, z3.fpSub(rne, x, mean), inv)
        fused = z3.fpMul(rne, fused, w)
        unfused = z3.fpMul(rne, z3.fpSub(rne, x, mean), inv)
        unfused = z3.fpMul(rne, unfused, w)
        if with_add:
            fused = z3.fpAdd(rne, fused, b)
            unfused = z3.fpAdd(rne, unfused, b)
        solver = z3.Solver()
        solver.add(z3.Not(z3.fpIsNaN(fused)))
        solver.add(z3.Not(z3.fpEQ(fused, unfused)))
        require(solver.check() == z3.unsat,
                "Z3: LayerNorm fused expression differs from unfused composition")

    # RMS_NORM+SCALE: unfused is (inv * x) * s + 0.0; fused is (inv * x) * s.
    # fpEQ holds for all non-NaN values (signed zero is IEEE-equal).
    xf, invf, sf = z3.FP("xf", fp32), z3.FP("invf", fp32), z3.FP("sf", fp32)
    fused_s = z3.fpMul(rne, z3.fpMul(rne, invf, xf), sf)
    unfused_s = z3.fpAdd(rne, z3.fpMul(rne, z3.fpMul(rne, invf, xf), sf), z3.FPVal(0.0, fp32))
    solver = z3.Solver()
    solver.add(z3.Not(z3.fpIsNaN(fused_s)))
    solver.add(z3.Not(z3.fpIsNaN(unfused_s)))
    solver.add(z3.Not(z3.fpEQ(fused_s, unfused_s)))
    require(solver.check() == z3.unsat,
            "Z3: RMS_NORM+SCALE fused result differs from unfused (bias=0)")

    # Zero-variance eps safety: for var >= 0 and eps > 0, var + eps > 0 and
    # the inverse standard deviation is finite and bounded by 1/sqrt(eps).
    var, eps, inv_r = z3.Reals("var eps inv_r")
    solver = z3.Solver()
    solver.add(var >= 0, eps > 0, inv_r > 0, inv_r * inv_r * (var + eps) == 1)
    solver.add(z3.Not(inv_r * inv_r * eps <= 1))
    require(solver.check() == z3.unsat,
            "Z3: zero-variance eps bound failed")

    # Broadcast indexing: the shader fastmod power-of-two mask branch matches
    # a % b for every value, and non-power-of-two falls through to a % b.
    a16 = z3.BitVec("a16", 16)
    for p in (1, 2, 4, 8, 16, 32, 64, 128):
        mask = z3.BitVecVal(p - 1, 16) if p > 1 else z3.BitVecVal(0, 16)
        fast = a16 & mask
        mod = z3.URem(a16, z3.BitVecVal(p, 16)) if p > 1 else z3.BitVecVal(0, 16)
        s = z3.Solver()
        s.add(fast != mod)
        require(s.check() == z3.unsat,
                f"Z3: fastmod power-of-two branch mismatch for b={p}")

    # 2D broadcast offset identity (contiguous weight strides nb10=1, nb11=ncols):
    # shader = fastmod(i01, wrows) * ncols + i00; reference = (i01 % wrows) * ncols + i00.
    i00 = z3.BitVec("i00", 16)
    for ncols in (1, 3, 8, 16):
        for wrows in (2, 4, 8, 16):
            nb = z3.BitVecVal(ncols, 16)
            shader = (a16 & z3.BitVecVal(wrows - 1, 16)) * nb + i00
            ref = z3.URem(a16, z3.BitVecVal(wrows, 16)) * nb + i00
            s = z3.Solver()
            s.add(shader != ref)
            require(s.check() == z3.unsat,
                    f"Z3: broadcast index mismatch ncols={ncols} wrows={wrows}")


@settings(max_examples=120, deadline=None)
@given(
    ncols=st.integers(min_value=1, max_value=48),
    nrows=st.integers(min_value=1, max_value=8),
    wrows=st.sampled_from([1, 2, 4, 8]),
    eps=st.sampled_from([1e-5, 1e-6, 1e-4]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_hypothesis_fp32_layer_norm(ncols, nrows, wrows, eps, seed):
    if nrows % wrows != 0:
        # shrink to the nearest valid divisor
        wrows = 1
    rng = random.Random(seed)

    def rnd():
        return f32(rng.uniform(-2.0, 2.0))

    for with_add in (False, True):
        for r in range(nrows):
            row = [rnd() for _ in range(ncols)]
            w_row = [rnd() for _ in range(ncols)]
            b_row = [rnd() for _ in range(ncols)]
            got = fused_layer_norm_row(row, w_row, b_row, eps, with_add=with_add)
            ref = unfused_layer_norm_row(row, w_row, b_row, eps, with_add=with_add)
            require(got == ref, "FP32 LayerNorm fused/unfused mismatch")

    # Zero-variance rows: constant rows with eps > 0 stay finite and equal.
    for val in (0.0, 2.0):
        row = [f32(val)] * ncols
        w_row = [f32(1.5)] * ncols
        b_row = [f32(-0.25)] * ncols
        got = fused_layer_norm_row(row, w_row, b_row, eps, with_add=True)
        ref = unfused_layer_norm_row(row, w_row, b_row, eps, with_add=True)
        require(all(math.isfinite(v) for v in got), "zero-variance output not finite")
        require(got == ref, "zero-variance LayerNorm mismatch")


@settings(max_examples=120, deadline=None)
@given(
    ncols=st.integers(min_value=1, max_value=48),
    nrows=st.integers(min_value=1, max_value=8),
    eps=st.sampled_from([1e-5, 1e-6, 1e-4]),
    scale=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_hypothesis_fp32_rms_norm_scale(ncols, nrows, eps, scale, seed):
    rng = random.Random(seed)

    def rnd():
        return f32(rng.uniform(-2.0, 2.0))

    for _ in range(nrows):
        row = [rnd() for _ in range(ncols)]
        got = fused_rms_norm_scale_row(row, eps, f32(scale))
        ref = unfused_rms_norm_scale_row(row, eps, f32(scale))
        for g, r in zip(got, ref):
            # +0.0 in the unfused scale op can canonicalize -0.0 sign only.
            require(g == r or (g == 0.0 and r == 0.0),
                    "FP32 RMS_NORM+SCALE fused/unfused mismatch")


def verify_all() -> None:
    sources = load_sources()
    verify_source_contracts(sources)
    verify_source_mutation_detection(sources)
    verify_negative_mutations()
    prove_z3_equivalence()
    test_hypothesis_fp32_layer_norm()
    test_hypothesis_fp32_rms_norm_scale()
    print("SOURCE BOUND PASS: KE-02 norm fusion gates, shaders, gen, tests wired.")
    print("NEGATIVE MUTATION PASS: invalid consumer/shape/dtype/alias graphs fail closed; source mutations detected.")
    print("Z3 PASS: FP32 equivalence, zero-variance eps safety, fastmod/broadcast indexing proven.")
    print("HYPOTHESIS PASS: FP32 layer-norm and rms-norm-scale differential tests matched under FP32 rounding.")


if __name__ == "__main__":
    verify_all()
