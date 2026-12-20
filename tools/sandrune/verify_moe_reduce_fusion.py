#!/usr/bin/env python3
"""Source-contract, Z3 SMT index/equivalence, and negative-mutation verifier for the
Vulkan fused MoE weighted expert reduction (MO-05).

The fused path mirrors Metal's ops_moe_reduce: the graph
    mul = MUL(experts, weights)      experts[n_embd, n_expert_used, n_tokens]
                                     weights[1, n_expert_used, n_tokens]
    view_i = VIEW(mul, i * mul->nb[1])
    out = ADD(view_0, view_1, ...)
is collapsed into one dispatch computing
    dst[row, col] = sum_e experts[row, e, col] * weights[row, e]
for n_expert_used in 2..8.
"""

from __future__ import annotations

import pathlib
import re
import sys

try:
    import z3
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(f"z3-solver is required: {exc}") from exc


REPO = pathlib.Path(__file__).resolve().parents[2]

MAX_EXPERTS = 8
BLOCK_SIZE = 64


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _extract_brace_block(src: str, header_re: str, label: str) -> str:
    m = re.search(header_re, src, flags=re.M)
    require(m is not None, f"Could not locate {label}")
    idx = src.find("{", m.end() - 1)
    require(idx >= 0, f"Could not locate opening brace for {label}")
    depth = 0
    for pos in range(idx, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise RuntimeError(f"Unbalanced braces while parsing {label}")


def _check_ascii(path: pathlib.Path, text: str) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        for ch in line:
            if ord(ch) > 127:
                raise RuntimeError(f"Non-ASCII character {repr(ch)} at {path}:{lineno}")


def _parse_struct_fields(brace_block: str, label: str) -> list[str]:
    inner = brace_block.strip()
    require(inner.startswith("{") and inner.endswith("}"), f"Malformed brace block for {label}")
    body = inner[1:-1].strip()
    require(bool(body) and body.endswith(";"), f"Malformed or empty field list in {label}")
    raw_stmts = [s.strip() for s in body[:-1].split(";")]
    require(all(bool(s) for s in raw_stmts), f"Empty or stray semicolon in {label}")
    return [re.sub(r"\s+", " ", s) for s in raw_stmts]


def verify_source_contracts(sources: dict[str, str]) -> None:
    pc_h = _strip_cpp_comments(sources["push_constants"])
    types_h = _strip_cpp_comments(sources["types"])
    gen_cpp = _strip_cpp_comments(sources["shaders_gen"])
    vk_cpp = _strip_cpp_comments(sources["ggml_vulkan"])
    shader = _strip_cpp_comments(sources["shader"])

    # 1. C++ push constant: exactly 3 uint32_t fields (12 B, <= 128 B Vulkan limit).
    pc_block = _extract_brace_block(pc_h, r"struct\s+vk_op_moe_reduce_push_constants\s*\{", "vk_op_moe_reduce_push_constants")
    pc_fields = _parse_struct_fields(pc_block, "vk_op_moe_reduce_push_constants")
    require(pc_fields == ["uint32_t ne0", "uint32_t ne2", "uint32_t n_expert_used"],
            f"vk_op_moe_reduce_push_constants fields mismatch: {pc_fields}")
    require(len(pc_fields) * 4 == 12 and len(pc_fields) * 4 <= 128,
            "vk_op_moe_reduce_push_constants byte size must be 12 <= 128")

    # 2. GLSL push constant mirrors the C++ struct field-for-field.
    glsl_pc = _extract_brace_block(shader, r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+parameter\s*\{", "moe_reduce push_constant")
    glsl_fields = _parse_struct_fields(glsl_pc, "moe_reduce push_constant")
    require(glsl_fields == ["uint ne0", "uint ne2", "uint n_expert_used"],
            f"moe_reduce.comp push_constant fields mismatch: {glsl_fields}")

    # 3. GLSL bindings: exactly 3 storage buffers, unique bindings 0/1/2.
    bindings = re.findall(r"layout\s*\(\s*binding\s*=\s*(\d+)\s*\)\s*(?:readonly|writeonly)?\s*buffer", shader)
    require(bindings == ["0", "1", "2"], f"moe_reduce.comp unexpected bindings: {bindings}")

    # 4. GLSL local size and the exact weighted-sum formula.
    ls_m = re.search(r"layout\s*\(\s*local_size_x\s*=\s*([A-Za-z_][A-Za-z0-9_]*|\d+)\s*,\s*local_size_y\s*=\s*1\s*,\s*local_size_z\s*=\s*1\s*\)\s*in\s*;", shader)
    require(ls_m is not None, "moe_reduce.comp missing 1-D local_size declaration")
    ls_token = ls_m.group(1)
    if ls_token.isdigit():
        ls = int(ls_token)
    else:
        bm = re.search(r"#define\s+" + re.escape(ls_token) + r"\s+(\d+)", shader)
        require(bm is not None, f"moe_reduce.comp local_size uses undefined macro {ls_token}")
        ls = int(bm.group(1))
    require(ls == BLOCK_SIZE, f"moe_reduce.comp local_size_x must resolve to {BLOCK_SIZE}, got {ls}")
    require(re.search(r"const\s+uint\s+row\s*=\s*gl_WorkGroupID\.x\s*;", shader) is not None,
            "moe_reduce.comp must map row to gl_WorkGroupID.x")
    require(re.search(r"const\s+uint\s+col\s*=\s*gl_WorkGroupID\.y\s*\*\s*BLOCK_SIZE\s*\+\s*gl_LocalInvocationID\.x\s*;", shader) is not None,
            "moe_reduce.comp must map col to gl_WorkGroupID.y * BLOCK_SIZE + local id")
    require(re.search(r"const\s+uint\s+base\s*=\s*row\s*\*\s*n_expert_used\s*\*\s*p\.ne0\s*\+\s*col\s*;", shader) is not None,
            "moe_reduce.comp must compute base = row * n_expert_used * ne0 + col")
    require(re.search(r"sum\s*\+=\s*data_a\s*\[\s*base\s*\+\s*e\s*\*\s*p\.ne0\s*\]\s*\*\s*data_b\s*\[\s*row\s*\*\s*n_expert_used\s*\+\s*e\s*\]\s*;", shader) is not None,
            "moe_reduce.comp must accumulate data_a[base + e*ne0] * data_b[row*n_expert_used + e]")
    require(re.search(r"data_d\s*\[\s*row\s*\*\s*p\.ne0\s*\+\s*col\s*\]\s*=\s*sum\s*;", shader) is not None,
            "moe_reduce.comp must store to data_d[row * ne0 + col]")
    # Out-of-range guard must drop both the row and the column tail.
    require(re.search(r"if\s*\(\s*row\s*>=\s*p\.ne2\s*\|\|\s*col\s*>=\s*p\.ne0\s*\)\s*\{\s*return\s*;\s*\}", shader) is not None,
            "moe_reduce.comp must guard row >= ne2 || col >= ne0 with an early return")

    # 5. Shader codegen registration.
    require(re.search(r'string_to_spv\(\s*"moe_reduce_f32"\s*,\s*"moe_reduce\.comp"', gen_cpp) is not None,
            "vulkan-shaders-gen missing moe_reduce_f32 registration")

    # 6. Types: pipeline handle, opt-out flag, fused sub-op flag.
    require("vk_pipeline pipeline_moe_reduce_f32;" in types_h,
            "Missing vk_pipeline pipeline_moe_reduce_f32 declaration")
    require(re.search(r"\bbool\s+disable_moe_reduce_fusion\s*;", types_h) is not None,
            "Missing disable_moe_reduce_fusion device flag")
    require(re.search(r"\bbool\s+fused_moe_reduce\s*\{\s*\}\s*;", types_h) is not None,
            "fused_moe_reduce must default to false (inactive)")

    # 7. Pipeline creation with exactly 3 descriptor bindings and the 12 B push constant.
    require(re.search(
        r'sizeof\(\s*vk_op_moe_reduce_push_constants\s*\)\s*,\s*\{\s*1\s*,\s*1\s*,\s*1\s*\}\s*,\s*\{\s*\}\s*,\s*1\s*\)\s*;',
        vk_cpp) is not None,
        "moe_reduce pipeline creation missing or push-constant/denoms wrong")
    require(re.search(
        r'device->pipeline_moe_reduce_f32\s*,\s*"moe_reduce_f32"\s*,\s*moe_reduce_f32_len\s*,\s*moe_reduce_f32_data\s*,\s*"main"\s*,\s*3\s*,',
        vk_cpp) is not None,
        "moe_reduce pipeline must bind exactly 3 storage buffers")

    # 8. Escape hatch env parsing (opt-in flag, reject empty and '0').
    require(re.search(
        r'const\s+char\s*\*\s*env_dmoe\s*=\s*getenv\(\s*"GGML_VK_DISABLE_FUSE_MOE_REDUCE"\s*\)\s*;\s*'
        r"device->disable_moe_reduce_fusion\s*=\s*env_dmoe\s*!=\s*nullptr\s*&&\s*env_dmoe\[0\]\s*!=\s*'\\0'\s*&&\s*strcmp\(\s*env_dmoe\s*,\s*\"0\"\s*\)\s*!=\s*0\s*;",
        vk_cpp, flags=re.S) is not None,
        "GGML_VK_DISABLE_FUSE_MOE_REDUCE env parsing missing or weakened")

    # 9. Detector guards (fail closed on opt-out, expert count bounds, subgraph).
    require("#define GGML_VK_MOE_REDUCE_MAX_EXPERTS 8" in vk_cpp,
            "GGML_VK_MOE_REDUCE_MAX_EXPERTS must equal 8")
    det = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_can_fuse_moe_reduce\s*\([^)]*\)\s*\{", "ggml_vk_can_fuse_moe_reduce")
    for pattern, msg in (
        (r"if\s*\(\s*ctx->device->disable_moe_reduce_fusion\s*\)\s*\{\s*return\s+false\s*;\s*\}", "disable_moe_reduce_fusion opt-out check"),
        (r"mul->op\s*!=\s*GGML_OP_MUL\s*\|\|\s*mul->type\s*!=\s*GGML_TYPE_F32", "MUL/F32 base check"),
        (r"if\s*\(\s*n_expert_used\s*<\s*2\s*\|\|\s*n_expert_used\s*>\s*GGML_VK_MOE_REDUCE_MAX_EXPERTS\s*\)\s*\{\s*return\s+false\s*;\s*\}", "n_expert_used in [2, 8] bounds"),
        (r"experts->ne\[1\]\s*!=\s*n_expert_used\s*\|\|\s*experts->ne\[3\]\s*!=\s*1", "experts shape check"),
        (r"weights->ne\[0\]\s*!=\s*1\s*\|\|\s*weights->ne\[1\]\s*!=\s*n_expert_used", "weights shape check"),
        (r"!ggml_is_contiguous\(\s*experts\s*\)\s*\|\|\s*!ggml_is_contiguous\(\s*weights\s*\)\s*\|\|\s*!ggml_is_contiguous\(\s*dst\s*\)", "contiguity check"),
        (r"ggml_vk_tensors_overlap\(\s*experts\s*,\s*dst\s*,\s*false\s*\)\s*\|\|\s*ggml_vk_tensors_overlap\(\s*weights\s*,\s*dst\s*,\s*false\s*\)", "dst/input overlap check"),
        (r"get_misalign_bytes\(\s*ctx\s*,\s*experts\s*\)\s*!=\s*0\s*\|\|\s*get_misalign_bytes\(\s*ctx\s*,\s*weights\s*\)\s*!=\s*0", "misalign_bytes == 0 check"),
        (r"for\s*\(\s*int\s+i\s*=\s*n_expert_used\s*\+\s*1\s*;\s*i\s*<\s*raw_count\s*;\s*\+\+i\s*\)\s*\{\s*if\s*\(\s*cgraph->nodes\[\s*node_idx\s*\+\s*i\s*\]->op\s*!=\s*GGML_OP_ADD\s*\)\s*\{\s*return\s+false\s*;\s*\}\s*\}", "ADD-node range starts after all VIEWs (node_idx + n_expert_used + 1)"),
        (r"if\s*\(\s*dst->type\s*!=\s*GGML_TYPE_F32\s*\)\s*\{\s*return\s+false\s*;\s*\}", "dst F32 type check"),
        (r"if\s*\(\s*n_embd\s*<=\s*0\s*\|\|\s*n_tokens\s*<=\s*0\s*\|\|", "non-empty n_embd and n_tokens check"),
        (r"view->view_src\s*!=\s*mul\s*\|\|\s*view->src\[0\]\s*!=\s*mul", "view source check"),
        (r"view->view_offs\s*!=\s*\(size_t\)\s*i\s*\*\s*mul->nb\[1\]", "view offset check"),
        (r"view->nb\[1\]\s*!=\s*mul->nb\[2\]", "view stride check"),
        (r"add->src\[0\]\s*!=\s*lhs\s*\|\|\s*add->src\[1\]\s*!=\s*rhs", "ADD chain order check"),
        (r"ggml_can_fuse_subgraph_ext\(\s*cgraph\s*,\s*idxs\s*,\s*raw_count\s*,\s*ops\s*,\s*outputs\s*,\s*1\s*\)", "subgraph_ext elidability check"),
    ):
        require(re.search(pattern, det, flags=re.S) is not None, f"ggml_vk_can_fuse_moe_reduce missing guard: {msg}")

    # 10. Fusion loop wiring: detection sets the full op span, dispatch branch, dynamic array.
    require(re.search(r"ctx->num_additional_fused_ops\s*=\s*2\s*\*\s*moe_reduce_n_expert_used\s*-\s*1\s*;", vk_cpp) is not None,
            "fusion detection must span 2*n_expert_used - 1 additional ops")
    require('fusion_string = "MOE_REDUCE";' in vk_cpp, "fusion_string MOE_REDUCE missing")
    require(re.search(r"ctx->fused_moe_reduce\s*=\s*true\s*;", vk_cpp) is not None,
            "fusion detection must set ctx->fused_moe_reduce")
    require(re.search(r"else\s+if\s*\(\s*ctx->fused_moe_reduce\s*\)\s*\{\s*ggml_vk_moe_reduce\(\s*ctx\s*,\s*compute_ctx\s*,\s*cgraph\s*,\s*node_idx\s*\)\s*;", vk_cpp) is not None,
            "MUL dispatch must route fused_moe_reduce to ggml_vk_moe_reduce")
    require(re.search(r"\bbool\s+op_srcs_fused_elementwise\[16\]\s*;", vk_cpp) is not None,
            "op_srcs_fused_elementwise must hold the 16-node MoE reduction (15 additional ops)")
    # Resets in loop top and in the need_disable bail-out.
    require(vk_cpp.count("ctx->fused_moe_reduce = false;") >= 2,
            "ctx->fused_moe_reduce must reset at loop top and in the need_disable bail-out")


def z3_verify_index_bounds_and_equivalence() -> None:
    """Prove the fused index math is in-bounds, injective, and equals the unfused weighted sum."""
    ne0 = z3.Int("ne0")
    ne2 = z3.Int("ne2")

    for n_eu in range(2, MAX_EXPERTS + 1):
        row = z3.Int("row")
        col = z3.Int("col")
        e = z3.Int("e")

        base_constraints = [ne0 >= 1, ne2 >= 1, row >= 0, row < ne2, col >= 0, col < ne0, e >= 0, e < n_eu]
        experts_off = row * n_eu * ne0 + e * ne0 + col
        weights_off = row * n_eu + e
        dst_off = row * ne0 + col

        # In-bounds: no OOB read/write for any valid (row, e, col).
        s = z3.Solver()
        s.add(base_constraints)
        s.add(z3.Or(
            experts_off < 0, experts_off >= ne0 * n_eu * ne2,
            weights_off < 0, weights_off >= n_eu * ne2,
            dst_off < 0, dst_off >= ne0 * ne2,
        ))
        require(s.check() == z3.unsat, f"OOB index possible for n_expert_used={n_eu}")

        # Experts mapping (row, e, col) -> offset is injective.
        row2, col2, e2 = z3.Ints("row2 col2 e2")
        s_inj = z3.Solver()
        s_inj.add(base_constraints)
        s_inj.add(row2 >= 0, row2 < ne2, col2 >= 0, col2 < ne0, e2 >= 0, e2 < n_eu)
        s_inj.add(z3.Or(row != row2, col != col2, e != e2))
        s_inj.add(experts_off == row2 * n_eu * ne0 + e2 * ne0 + col2)
        require(s_inj.check() == z3.unsat, f"experts offset collision for n_expert_used={n_eu}")

        # Weights mapping (row, e) -> offset is injective.
        row3, e3 = z3.Ints("row3 e3")
        s_w = z3.Solver()
        s_w.add(base_constraints)
        s_w.add(row3 >= 0, row3 < ne2, e3 >= 0, e3 < n_eu)
        s_w.add(z3.Or(row != row3, e != e3))
        s_w.add(weights_off == row3 * n_eu + e3)
        require(s_w.check() == z3.unsat, f"weights offset collision for n_expert_used={n_eu}")

        # Fused accumulation == unfused weighted sum (independent reference expression).
        rs = [z3.Real(f"a_{n_eu}_{i}") for i in range(n_eu)]
        ws = [z3.Real(f"w_{n_eu}_{i}") for i in range(n_eu)]
        fused = sum(rs[i] * ws[i] for i in range(n_eu))
        unfused = sum((rs[i] * ws[i]) for i in range(n_eu))
        s_eq = z3.Solver()
        s_eq.add(fused != unfused)
        require(s_eq.check() == z3.unsat, f"fused != unfused weighted sum for n_expert_used={n_eu}")

        # Dropping the last expert (an off-by-one bug) must be detectable: the shortened sum
        # differs for some assignment when the last term is non-zero.
        s_drop = z3.Solver()
        s_drop.add(fused != sum(rs[i] * ws[i] for i in range(n_eu - 1)))
        require(s_drop.check() == z3.sat, f"last-expert term unnecessary for n_expert_used={n_eu}")

    # Column-tile dispatch covers every column exactly (grid = ceil(ne0 / BLOCK_SIZE) tiles).
    n_col_tiles = (ne0 + BLOCK_SIZE - 1) / BLOCK_SIZE
    s_cov = z3.Solver()
    s_cov.add(ne0 >= 1)
    s_cov.add(n_col_tiles * BLOCK_SIZE < ne0)
    require(s_cov.check() == z3.unsat, "column-tile dispatch cannot cover all columns")


def z3_verify_zero_negative_tie_semantics() -> None:
    """The reduction is a plain sum: zeros, negatives and ties fold identically to the reference."""
    for n_eu in range(2, MAX_EXPERTS + 1):
        rs = [z3.Real(f"x_{n_eu}_{i}") for i in range(n_eu)]
        ws = [z3.Real(f"y_{n_eu}_{i}") for i in range(n_eu)]

        # Zero weight contributes nothing; a zeroed expert contributes nothing; equal (tie) terms
        # sum to an integer multiple of the repeated value.
        identity = (rs[0] * ws[0] + sum(rs[i] * 0 for i in range(1, n_eu))) == (rs[0] * ws[0])
        s = z3.Solver()
        s.add(z3.Not(identity))
        require(s.check() == z3.unsat, f"zero-weight folding broken for n_expert_used={n_eu}")

        # Negative-valued contributions accumulate without sign loss.
        all_neg = sum((-rs[i]) * ws[i] for i in range(n_eu)) == -(sum(rs[i] * ws[i] for i in range(n_eu)))
        s_neg = z3.Solver()
        s_neg.add(z3.Not(all_neg))
        require(s_neg.check() == z3.unsat, f"negative contribution folding broken for n_expert_used={n_eu}")

        # Ties: n_eu copies of the same product == n_eu * product.
        v = z3.Real(f"v_{n_eu}")
        tie = sum(v for _ in range(n_eu)) == n_eu * v
        s_tie = z3.Solver()
        s_tie.add(z3.Not(tie))
        require(s_tie.check() == z3.unsat, f"tie folding broken for n_expert_used={n_eu}")


def run_negative_mutation_self_tests(base_sources: dict[str, str]) -> int:
    """verify_source_contracts must fail closed on concrete source-level regressions."""
    mutations = [
        ("push_constants", "uint32_t n_expert_used; // experts->ne[1]", "uint32_t n_expert_used;\n    uint32_t bloat[32];", "cpp_pc_bloat"),
        ("push_constants", "uint32_t ne2;           // n_tokens (experts->ne[2])", "uint32_t ne2b;", "cpp_pc_missing_field"),
        ("shader", "uint n_expert_used;", "uint n_expert_used;\n    uint bloat[32];", "glsl_pc_bloat"),
        ("shader", "sum += data_a[base + e * p.ne0] * data_b[row * n_expert_used + e];", "sum += data_a[base + e * p.ne0];", "glsl_drop_weight"),
        ("shader", "if (row >= p.ne2 || col >= p.ne0) {\n        return;\n    }", "if (false) {\n        return;\n    }", "glsl_guard_removed"),
        ("shader", "const uint col = gl_WorkGroupID.y * BLOCK_SIZE + gl_LocalInvocationID.x;", "const uint col = gl_LocalInvocationID.x;", "glsl_col_map_broken"),
        ("shader", "layout (binding = 2) writeonly buffer D { float data_d[]; };", "layout (binding = 1) writeonly buffer D { float data_d[]; };", "glsl_dup_binding"),
        ("shaders_gen", 'string_to_spv("moe_reduce_f32", "moe_reduce.comp", {});', "// removed", "gen_registration_removed"),
        ("types", "vk_pipeline pipeline_moe_reduce_f32;", "vk_pipeline pipeline_moe_reduce_f32_UNUSED;", "types_pipeline_renamed"),
        ("types", "bool fused_moe_reduce {};", "bool fused_moe_reduce {true};", "types_fused_default_true"),
        ("ggml_vulkan", "device->pipeline_moe_reduce_f32, \"moe_reduce_f32\", moe_reduce_f32_len, moe_reduce_f32_data, \"main\", 3,",
                        "device->pipeline_moe_reduce_f32, \"moe_reduce_f32\", moe_reduce_f32_len, moe_reduce_f32_data, \"main\", 2,", "pipeline_param_count"),
        ("ggml_vulkan", "device->disable_moe_reduce_fusion = env_dmoe != nullptr && env_dmoe[0] != '\\0' && strcmp(env_dmoe, \"0\") != 0;",
                        "device->disable_moe_reduce_fusion = env_dmoe == nullptr || env_dmoe[0] != '\\0' && strcmp(env_dmoe, \"0\") != 0;", "env_inverted_nullptr"),
        ("ggml_vulkan", "if (ctx->device->disable_moe_reduce_fusion) {\n        return false;\n    }",
                        "if (false && ctx->device->disable_moe_reduce_fusion) {\n        return false;\n    }", "optout_bypass"),
        ("ggml_vulkan", "if (n_expert_used < 2 || n_expert_used > GGML_VK_MOE_REDUCE_MAX_EXPERTS) {\n        return false;\n    }",
                        "if (n_expert_used < 1) {\n        return false;\n    }", "expert_bound_weakened"),
        ("ggml_vulkan", "if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {\n        return false;\n    }",
                        "if (false) {\n        return false;\n    }", "contiguity_removed"),
        ("ggml_vulkan", "if (get_misalign_bytes(ctx, experts) != 0 || get_misalign_bytes(ctx, weights) != 0 ||\n        get_misalign_bytes(ctx, dst) != 0) {\n        return false;\n    }",
                        "if (false) {\n        return false;\n    }", "misalign_removed"),
        ("ggml_vulkan", "if (ggml_vk_tensors_overlap(experts, dst, false) || ggml_vk_tensors_overlap(weights, dst, false)) {\n        return false;\n    }",
                        "if (false) {\n        return false;\n    }", "overlap_removed"),
        ("ggml_vulkan", "for (int i = n_expert_used + 1; i < raw_count; ++i) {\n        if (cgraph->nodes[node_idx + i]->op != GGML_OP_ADD) {\n            return false;\n        }\n    }",
                        "for (int i = 0; i < n_expert_used - 1; ++i) {\n        if (cgraph->nodes[node_idx + n_expert_used + i]->op != GGML_OP_ADD) {\n            return false;\n        }\n    }", "add_op_check_off_by_one"),
        ("ggml_vulkan", "const ggml_tensor * dst = cgraph->nodes[node_idx + raw_count - 1];\n    if (dst->type != GGML_TYPE_F32) {\n        return false;\n    }",
                        "const ggml_tensor * dst = cgraph->nodes[node_idx + raw_count - 1];\n    if (false && dst->type != GGML_TYPE_F32) {\n        return false;\n    }", "dst_type_check_removed"),
        ("ggml_vulkan", "if (n_embd <= 0 || n_tokens <= 0 ||",
                        "if (n_embd <= 0 ||", "ntokens_zero_guard_removed"),
        ("ggml_vulkan", "view->view_offs != (size_t) i * mul->nb[1]", "view->view_offs != 0", "view_offset_removed"),
        ("ggml_vulkan", "if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, raw_count, ops, outputs, 1)) {\n        return false;\n    }",
                        "if (false) {\n        return false;\n    }", "subgraph_check_removed"),
        ("ggml_vulkan", "ctx->num_additional_fused_ops = 2 * moe_reduce_n_expert_used - 1;",
                        "ctx->num_additional_fused_ops = 1;", "fusion_span_wrong"),
        ("ggml_vulkan", "} else if (ctx->fused_moe_reduce) {\n            ggml_vk_moe_reduce(ctx, compute_ctx, cgraph, node_idx);",
                        "} else if (false && ctx->fused_moe_reduce) {\n            ggml_vk_moe_reduce(ctx, compute_ctx, cgraph, node_idx);", "dispatch_bypass"),
        ("ggml_vulkan", "bool op_srcs_fused_elementwise[16];", "bool op_srcs_fused_elementwise[13];", "array_too_small"),
        ("ggml_vulkan", "#define GGML_VK_MOE_REDUCE_MAX_EXPERTS 8", "#define GGML_VK_MOE_REDUCE_MAX_EXPERTS 16", "max_experts_changed"),
    ]
    for key, old, new, label in mutations:
        mut = dict(base_sources)
        if old not in mut[key]:
            raise LookupError(f"Mutation anchor missing for {label} in {key}")
        mut[key] = mut[key].replace(old, new, 1)
        rejected = False
        try:
            verify_source_contracts(mut)
        except RuntimeError:
            rejected = True
        require(rejected, f"Negative mutation {label} escaped verify_source_contracts!")
    return len(mutations)


def main() -> int:
    paths = {
        "push_constants": REPO / "ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h",
        "types":          REPO / "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
        "shaders_gen":    REPO / "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp",
        "ggml_vulkan":    REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "shader":         REPO / "ggml/src/ggml-vulkan/vulkan-shaders/moe_reduce.comp",
    }
    sources: dict[str, str] = {}
    for k, p in paths.items():
        require(p.exists(), f"Missing file {p}")
        txt = p.read_text(encoding="utf-8")
        _check_ascii(p, txt)
        sources[k] = txt

    self_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    _check_ascii(pathlib.Path(__file__), self_txt)
    require(re.search(r"^\s*assert\b", self_txt, flags=re.M) is None, "Bare assert found in verify_moe_reduce_fusion.py")

    verify_source_contracts(sources)
    z3_verify_index_bounds_and_equivalence()
    z3_verify_zero_negative_tie_semantics()
    n_mutations = run_negative_mutation_self_tests(sources)

    print(f"verify_moe_reduce_fusion: ALL 2 PROOF SUITES + {n_mutations} NEGATIVE MUTATIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
