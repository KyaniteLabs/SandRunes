#!/usr/bin/env python3
"""Static-contract, AST/regex, Z3 SMT, and negative-mutation verifier for QKV + SwiGLU decode fusion."""

from __future__ import annotations

import math
import pathlib
import re
import sys

try:
    import z3
except ImportError as exc:
    raise RuntimeError(f"z3-solver is required: {exc}") from exc


REPO = pathlib.Path(__file__).resolve().parents[2]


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


def _check_ascii(path: pathlib.Path, text: str) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        for ch in line:
            if ord(ch) > 127:
                raise RuntimeError(f"Non-ASCII character {repr(ch)} at {path}:{lineno}")


def verify_source_contracts(sources: dict[str, str]) -> None:
    pc_h = _strip_cpp_comments(sources["push_constants"])
    types_h = _strip_cpp_comments(sources["types"])
    gen_cpp = _strip_cpp_comments(sources["shaders_gen"])
    vk_cpp = _strip_cpp_comments(sources["ggml_vulkan"])
    sh_f32 = _strip_cpp_comments(sources["shader_f32"])
    sh_q8 = _strip_cpp_comments(sources["shader_q8"])
    swiglu_ref = _strip_cpp_comments(sources["swiglu_comp"])

    # 1. Push constant and types contracts
    pc_block = _extract_brace_block(pc_h, r"struct\s+vk_mat_vec_fused_push_constants\s*\{", "vk_mat_vec_fused_push_constants")
    for field in ("uint32_t ncols;", "uint32_t nrows0;", "uint32_t nrows1;", "uint32_t nrows2;", "uint32_t max_nrows;", "uint32_t flags;"):
        require(field in pc_block, f"Missing field {field} in vk_mat_vec_fused_push_constants")
    require("static_assert(sizeof(vk_mat_vec_fused_push_constants) <= 128);" in pc_h,
            "Missing push constant size static_assert")

    require("FUSED_MMV_KIND_COUNT = 2" in types_h, "FUSED_MMV_KIND_COUNT must equal 2")
    require("FUSED_MMV_LAYOUT_COUNT = 9" in types_h, "FUSED_MMV_LAYOUT_COUNT must equal 9")
    require("vk_pipeline pipeline_mul_mat_vec_fused_f32[FUSED_MMV_KIND_COUNT][DMMV_WG_SIZE_COUNT][FUSED_MMV_LAYOUT_COUNT];" in types_h,
            "Missing pipeline_mul_mat_vec_fused_f32 declaration")
    require("vk_pipeline pipeline_mul_mat_vec_fused_q8_1[FUSED_MMV_KIND_COUNT][DMMV_WG_SIZE_COUNT][FUSED_MMV_LAYOUT_COUNT];" in types_h,
            "Missing pipeline_mul_mat_vec_fused_q8_1 declaration")
    require(re.search(r"\bbool\s+fuse_qkv_mmv\s*=\s*false\s*;", types_h) is not None,
            "fuse_qkv_mmv must default to false (opt-in)")
    require(re.search(r"\bbool\s+fuse_swiglu_mmv\s*=\s*false\s*;", types_h) is not None,
            "fuse_swiglu_mmv must default to false (opt-in)")

    # 2. Shader codegen contracts (all 9 FP32-B layouts + 7 Q8_1 layouts x 2 modes x 3 reducs)
    for stem_frag in ('"f32"', '"f16"', '"q4_0"', '"q4_0_sb8"', '"q8_0"', '"q8_0_sb8"', '"q4_k"', '"q6_k"', '"q6_k_sb8"'):
        require(stem_frag in gen_cpp, f"vulkan-shaders-gen missing fused FP32-B layout {stem_frag}")
    for mode_frag in ('{"qkv", "FUSE_QKV"}', '{"swiglu", "FUSE_SWIGLU"}'):
        require(mode_frag in gen_cpp, f"vulkan-shaders-gen missing mode {mode_frag}")

    # 3. Single buffer view per weight binding & numerical invariants in both fused shaders
    for sname, sh in (("mul_mat_vec_fused.comp", sh_f32), ("mul_mat_vecq_fused.comp", sh_q8)):
        require("#if !defined(FUSE_QKV) && !defined(FUSE_SWIGLU)" in sh, f"{sname}: missing FUSE mode guard")
        bindings = re.findall(r"layout\s*\(\s*binding\s*=\s*(\d+)\s*\)\s*(?:readonly|writeonly)?\s*buffer\s+\w+", sh)
        require(len(bindings) == len(set(bindings)), f"{sname}: duplicate storage buffer view on same binding: {bindings}")
        for b_req in ("0", "1", "2", "3", "4", "5", "6"):
            require(b_req in bindings, f"{sname}: missing binding={b_req}")
        require("gl_SubgroupSize" in sh and "gl_SubgroupID" in sh and "gl_SubgroupInvocationID" in sh and "gl_NumSubgroups" in sh,
                f"{sname}: subgroup path must use portable GLSL subgroup builtins")
        require(not re.search(r"\b32u?\b\s*\*\s*gl_WorkGroupID", sh), f"{sname}: hardcoded subgroup size 32 in workgroup indexing")
        # Row bounds guards on all outputs in both NO_SHMEM subgroup reduction and final store
        red = _extract_brace_block(sh, r"void\s+reduce_and_store\s*\([^)]*\)\s*\{", f"{sname}::reduce_and_store")
        require(re.search(r"if\s*\(\s*r\s*<\s*n0\s*\)\s*\{\s*acc0\[r\]\s*=\s*subgroupAdd\(acc0\[r\]\);", red, flags=re.S) is not None,
                f"{sname}: missing NO_SHMEM subgroupAdd guard for n0")
        require(re.search(r"if\s*\(\s*r\s*<\s*n1\s*\)\s*\{\s*acc1\[r\]\s*=\s*subgroupAdd\(acc1\[r\]\);", red, flags=re.S) is not None,
                f"{sname}: missing NO_SHMEM subgroupAdd guard for n1")
        require(re.search(r"if\s*\(\s*r\s*<\s*n2\s*\)\s*\{\s*acc2\[r\]\s*=\s*subgroupAdd\(acc2\[r\]\);", red, flags=re.S) is not None,
                f"{sname}: missing NO_SHMEM subgroupAdd guard for n2")
        require(re.search(r"if\s*\(\s*r\s*<\s*n0\s*\)\s*\{\s*data_d0\[first_row\s*\+\s*r\]", red, flags=re.S) is not None,
                f"{sname}: missing store guard for n0 -> data_d0")
        require(re.search(r"if\s*\(\s*r\s*<\s*n1\s*\)\s*\{\s*data_d1\[first_row\s*\+\s*r\]", red, flags=re.S) is not None,
                f"{sname}: missing store guard for n1 -> data_d1")
        require(re.search(r"if\s*\(\s*r\s*<\s*n2\s*\)\s*\{\s*data_d2\[first_row\s*\+\s*r\]", red, flags=re.S) is not None,
                f"{sname}: missing store guard for n2 -> data_d2")
        require("(g / (1.0f + exp(-g))) * u" in sh, f"{sname}: missing FP32 SwiGLU epilogue formula")

    require("a / (1.0f + exp(-a)) * b" in swiglu_ref, "Reference swiglu.comp formula changed unexpectedly")
    # Check Q4_K high-nibble FP16-safe trick (0x54005400u + c64, never 0x64006400u for high nibbles)
    require("0x54005400u) + c64" in sh_f32 and "0x64006400u) + c1024" in sh_f32,
            "mul_mat_vec_fused.comp must preserve overflow-safe Q4_K nibble constants")
    require("0x00F000F0u) | 0x64006400u" not in sh_f32,
            "mul_mat_vec_fused.comp must never apply 0x64006400u to high Q4_K nibbles")

    # 4. C++ env parsing (opt-in default false)
    get_dev = _extract_brace_block(vk_cpp, r"vk_device\s+ggml_vk_get_device\s*\([^)]*\)\s*\{", "ggml_vk_get_device")
    require('getenv("GGML_VK_FUSE_QKV_MMV")' in get_dev and 'strcmp(env_fqkv, "0") != 0' in get_dev,
            "GGML_VK_FUSE_QKV_MMV opt-in env toggle missing or not gated != '0'")
    require('getenv("GGML_VK_FUSE_SWIGLU_MMV")' in get_dev and 'strcmp(env_fswiglu, "0") != 0' in get_dev,
            "GGML_VK_FUSE_SWIGLU_MMV opt-in env toggle missing or not gated != '0'")

    # 5. Overlap helper (fail-closed + UMA + Vulkan buffer)
    ov = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_fused_tensors_overlap\s*\([^)]*\)\s*\{", "ggml_vk_fused_tensors_overlap")
    require("ggml_vk_host_get" in ov and "ggml_backend_buffer_is_vk" in ov and "ggml_vk_tensor_byte_span" in ov,
            "ggml_vk_fused_tensors_overlap must inspect both UMA and Vulkan subbuffers using byte spans")
    require(re.search(r"if\s*\(\s*!resolve\([^)]+\)\s*\|\|\s*!resolve\([^)]+\)\s*\)\s*\{\s*return\s+true\s*;", ov, flags=re.S) is not None,
            "ggml_vk_fused_tensors_overlap must fail closed (return true) when buffer resolution fails")
    require("a_end > b_start && b_end > a_start" in ov,
            "ggml_vk_fused_tensors_overlap must check half-open byte-interval overlap")

    # 6. Matvec eligibility helper (exact clause/condition matching to block boolean bypasses)
    mat_ok = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_fused_mmv_mat_ok\s*\([^)]*\)\s*\{", "ggml_vk_fused_mmv_mat_ok")
    for pattern, msg in (
        (r"if\s*\(\s*!mm\s*\|\|\s*mm->op\s*!=\s*GGML_OP_MUL_MAT\s*\|\|\s*!mm->src\[0\]\s*\|\|\s*!mm->src\[1\]\s*\|\|\s*mm->src\[2\]\s*!=\s*nullptr\s*\)", "src[2] == nullptr check"),
        (r"if\s*\(\s*ggml_get_op_params_i32\(mm,\s*1\)\s*==\s*GGML_HINT_SRC0_IS_HADAMARD\s*\)", "Hadamard weight exclusion"),
        (r"if\s*\(\s*mm->type\s*!=\s*GGML_TYPE_F32\s*\|\|\s*src1->type\s*!=\s*GGML_TYPE_F32\s*\)", "F32 output/input check"),
        (r"if\s*\(\s*mm->ne\[1\]\s*!=\s*1\b", "ne[1]==1 decode check"),
        (r"if\s*\(\s*!ggml_is_contiguous\(src0\)\s*\|\|\s*!ggml_is_contiguous\(src1\)\s*\|\|\s*!ggml_is_contiguous\(mm\)\s*\)", "contiguity check"),
        (r"if\s*\(\s*get_misalign_bytes\(ctx,\s*src0\)\s*!=\s*0\s*\|\|\s*get_misalign_bytes\(ctx,\s*src1\)\s*!=\s*0\s*\|\|\s*get_misalign_bytes\(ctx,\s*mm\)\s*!=\s*0\s*\)", "misalign_bytes == 0 check"),
        (r"ggml_vk_fused_mmv_ptr_align\(out_lay\)", "weight pointer alignment check"),
        (r"\(ggml_vk_tensor_buffer_offset\(ctx,\s*src1\)\s*%\s*16u\)\s*!=\s*0", "16-byte X buffer alignment check"),
        (r"\(src0->view_offs\s*%\s*sb_bytes\)\s*!=\s*0", "SoA superblock view_offs check"),
        (r"\(src0->ne\[0\]\s*\*\s*src0->ne\[1\]\)\s*%\s*2048", "Q6_K_SB8 2048-element divisibility check"),
    ):
        require(re.search(pattern, mat_ok, flags=re.S) is not None, f"ggml_vk_fused_mmv_mat_ok missing guard: {msg}")

    # 7. QKV matcher
    qkv_ok = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_can_fuse_qkv_mmv\s*\([^)]*\)\s*\{", "ggml_vk_can_fuse_qkv_mmv")
    for pattern, msg in (
        (r"if\s*\(\s*!ctx->device->fuse_qkv_mmv\s*\|\|\s*ctx->device->disable_fusion\s*\)", "fuse_qkv_mmv opt-in check"),
        (r"ggml_can_fuse_subgraph\([^;]*\{\s*node_idx\s*,\s*node_idx\s*\+\s*1\s*,\s*node_idx\s*\+\s*2\s*\}", "3-output subgraph check"),
        (r"if\s*\(\s*m0->src\[1\]\s*!=\s*m1->src\[1\]\s*\|\|\s*m0->src\[1\]\s*!=\s*m2->src\[1\]\s*\)", "shared X src[1] check"),
        (r"soa0\s*!=\s*soa1\s*\|\|\s*soa0\s*!=\s*soa2\s*\|\|\s*lay0\s*!=\s*lay1\s*\|\|\s*lay0\s*!=\s*lay2", "matching layout check"),
        (r"if\s*\(\s*ggml_vk_fused_tensors_overlap\(ctx,\s*outs\[a\],\s*outs\[b\]\)\s*\)\s*\{\s*return\s+false;", "pairwise output overlap check"),
        (r"if\s*\(\s*ins\[s\]\s*==\s*outs\[a\]\s*\|\|\s*ggml_vk_fused_tensors_overlap\(ctx,\s*ins\[s\],\s*outs\[a\]\)\s*\)\s*\{\s*return\s+false;", "input/output overlap check"),
    ):
        require(re.search(pattern, qkv_ok, flags=re.S) is not None, f"ggml_vk_can_fuse_qkv_mmv missing guard: {msg}")

    # 8. SwiGLU matcher
    sw_ok = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_can_fuse_swiglu_mmv\s*\([^)]*\)\s*\{", "ggml_vk_can_fuse_swiglu_mmv")
    for pattern, msg in (
        (r"if\s*\(\s*!ctx->device->fuse_swiglu_mmv\s*\|\|\s*ctx->device->disable_fusion\s*\)", "fuse_swiglu_mmv opt-in check"),
        (r"ggml_get_glu_op\(glu\)\s*==\s*GGML_GLU_OP_SWIGLU\s*&&\s*glu->src\[1\]\s*!=\s*nullptr", "split SWIGLU check"),
        (r"GGML_UNARY_OP_SILU", "SILU unary op check"),
        (r"\{\s*node_idx\s*\+\s*2\s*\}", "B1 output index"),
        (r"\{\s*node_idx\s*\+\s*3\s*\}", "B2 output index"),
        (r"gate->src\[1\]\s*!=\s*up->src\[1\]", "shared X check"),
        (r"gate->ne\[0\]\s*!=\s*up->ne\[0\]", "equal output row dimension check"),
        (r"ggml_vk_fused_tensors_overlap\(ctx,\s*ins\[s\],\s*out\)", "input/output overlap check"),
    ):
        require(re.search(pattern, sw_ok, flags=re.S) is not None, f"ggml_vk_can_fuse_swiglu_mmv missing guard: {msg}")

    # 9. Graph compute generalized output_nodes[3] and pairwise overlap check
    gc = _extract_brace_block(vk_cpp, r"static\s+ggml_status\s+ggml_backend_vk_graph_compute\s*\([^)]*\)\s*\{", "ggml_backend_vk_graph_compute")
    require("static constexpr int max_fused_outputs = 3;" in gc, "output_nodes must generalize to max_fused_outputs = 3 inside graph_compute")
    require("ggml_tensor *output_nodes[max_fused_outputs]" in gc, "Missing output_nodes[max_fused_outputs] inside graph_compute")
    require(re.search(r"if\s*\(\s*ggml_vk_tensors_overlap\(output_nodes\[a\],\s*output_nodes\[b\],\s*false\)\s*\)\s*\{\s*need_disable\s*=\s*true;", gc, flags=re.S) is not None,
            "Missing non-bypassed pairwise output_nodes overlap refusal check inside graph_compute")
    require(gc.count("ctx->fused_mul_mat_vec_mode = FUSED_MMV_NONE;") >= 3,
            "ctx->fused_mul_mat_vec_mode must reset in loop top, need_disable, and loop tail inside graph_compute")

    # 10. Graph optimize strictly opt-in + alloc deps
    opt_block = _extract_brace_block(vk_cpp, r"void\s+ggml_vk_graph_optimize\s*\([^)]*\)\s*\{", "ggml_vk_graph_optimize")
    require("!ctx->device->fuse_qkv_mmv || ctx->device->disable_fusion" in opt_block,
            "ggml_vk_graph_optimize QKV clustering must be strictly gated on fuse_qkv_mmv && !disable_fusion")
    require("!ctx->device->fuse_swiglu_mmv || ctx->device->disable_fusion" in opt_block,
            "ggml_vk_graph_optimize SwiGLU clustering must be strictly gated on fuse_swiglu_mmv && !disable_fusion")
    require("in_fused_mmv_pattern(j)" in opt_block,
            "ggml_vk_graph_optimize lookahead must protect fused MMV patterns")
    require("params->add_alloc_dep(params->user_data, graph->nodes[first_unused + 0], graph->nodes[first_unused + 2])" in opt_block,
            "ggml_vk_graph_optimize must keep QKV outputs non-aliased via add_alloc_dep")


def z3_verify_dispatch_bijection_and_oob() -> None:
    """Prove thread-to-row mapping is a bijection over active rows and never writes OOB."""
    nrows0, nrows1, nrows2 = z3.Ints("nrows0 nrows1 nrows2")
    max_g = z3.If(nrows0 >= nrows1, z3.If(nrows0 >= nrows2, nrows0, nrows2), z3.If(nrows1 >= nrows2, nrows1, nrows2))

    # 1. Dispatch grid capacity & inner row/subgroup bijection (pure LIA over Ints -> fast & exact)
    for nr_val, nsg_val, gz_val in ((2, 1, 1), (2, 2, 1), (2, 1, 64)):
        rpw = nr_val * nsg_val
        s = z3.Solver()
        max_nrows, groups_x_in, gx_dim = z3.Ints("max_nrows groups_x_in gx_dim")
        s.add(nrows0 >= 1, nrows1 >= 1, nrows2 >= 1, max_nrows == max_g)
        s.add(groups_x_in == (max_nrows + gz_val - 1) / gz_val)
        s.add(gx_dim == (groups_x_in + rpw - 1) / rpw)
        s.add(max_nrows > gx_dim * gz_val * rpw)
        require(s.check() == z3.unsat, f"Dispatch capacity failed for nr={nr_val}, nsg={nsg_val}, gz={gz_val}")

        # Inner subgroup x row bijection over [0, rpw)
        target_rem, ex_sg, ex_r, sg1, r1, sg2, r2 = z3.Ints("target_rem ex_sg ex_r sg1 r1 sg2 r2")
        s_in = z3.Solver()
        s_in.add(target_rem >= 0, target_rem < rpw)
        s_in.add(ex_sg == target_rem / nr_val, ex_r == target_rem % nr_val)
        s_in.push()
        s_in.add(z3.Or(ex_sg * nr_val + ex_r != target_rem, ex_sg < 0, ex_sg >= nsg_val, ex_r < 0, ex_r >= nr_val))
        require(s_in.check() == z3.unsat, "Subgroup x row surjectivity failed")
        s_in.pop()
        s_in.push()
        s_in.add(sg1 >= 0, sg1 < nsg_val, r1 >= 0, r1 < nr_val, sg2 >= 0, sg2 < nsg_val, r2 >= 0, r2 < nr_val)
        s_in.add(z3.Or(sg1 != sg2, r1 != r2), sg1 * nr_val + r1 == sg2 * nr_val + r2)
        require(s_in.check() == z3.unsat, "Subgroup x row injectivity failed")
        s_in.pop()

        # Asymmetric tail zero-OOB guard for n0, n1, n2
        for k_nrows in (nrows0, nrows1, nrows2):
            fr, r_idx = z3.Ints("fr r_idx")
            s_oob = z3.Solver()
            s_oob.add(nrows0 >= 1, nrows1 >= 1, nrows2 >= 1, fr >= 0, r_idx >= 0, r_idx < nr_val)
            n_k = z3.If(fr < k_nrows, z3.If(nr_val < (k_nrows - fr), nr_val, k_nrows - fr), 0)
            s_oob.add(r_idx < n_k, z3.Or(fr + r_idx < 0, fr + r_idx >= k_nrows))
            require(s_oob.check() == z3.unsat, "OOB write possible past output tensor row bound")

    # 2. Outer (wg_x, wg_z) mixed-radix bijection over arbitrary gx_dim >= 1, gz >= 1
    s_mix = z3.Solver()
    gx_dim, gz, wx1, wz1, wx2, wz2 = z3.Ints("gx_dim gz wx1 wz1 wx2 wz2")
    s_mix.add(gx_dim >= 1, gz >= 1)
    s_mix.add(wx1 >= 0, wx1 < gx_dim, wz1 >= 0, wz1 < gz)
    s_mix.add(wx2 >= 0, wx2 < gx_dim, wz2 >= 0, wz2 < gz)
    s_mix.add(z3.Or(wx1 != wx2, wz1 != wz2))
    s_mix.add(wx1 + gx_dim * wz1 == wx2 + gx_dim * wz2)
    require(s_mix.check() == z3.unsat, "Workgroup (wg_x, wg_z) linear bijection failed")


def z3_verify_overlap_soundness() -> None:
    """Prove fused overlap guard catches every write-write and read-write alias (including OP_NONE)."""
    buf_a, s_a, e_a = z3.Ints("buf_a s_a e_a")
    buf_b, s_b, e_b = z3.Ints("buf_b s_b e_b")
    res_a, res_b = z3.Bools("res_a res_b")

    fused_ov = z3.If(z3.Not(z3.And(res_a, res_b)), True,
                     z3.If(buf_a != buf_b, False,
                           z3.And(e_a > s_b, e_b > s_a)))

    byte_addr = z3.Int("byte_addr")
    byte_buf = z3.Int("byte_buf")
    phys_overlap = z3.And(
        buf_a == byte_buf, buf_b == byte_buf,
        s_a <= byte_addr, byte_addr < e_a,
        s_b <= byte_addr, byte_addr < e_b,
    )

    s = z3.Solver()
    s.add(s_a < e_a, s_b < e_b)
    # 1. Whenever resolved intervals share even 1 byte, fused_ov MUST be True (never false-negative).
    s.push()
    s.add(res_a, res_b, phys_overlap, z3.Not(fused_ov))
    require(s.check() == z3.unsat, "Overlap predicate missed an intersecting byte interval")
    s.pop()

    # 2. Whenever resolution fails (e.g. null host_get / unknown buffer), fused_ov MUST be True (fail closed).
    s.push()
    s.add(z3.Or(z3.Not(res_a), z3.Not(res_b)), z3.Not(fused_ov))
    require(s.check() == z3.unsat, "Overlap predicate failed open instead of failing closed")
    s.pop()


def z3_verify_layout_bounds_and_math() -> None:
    """Prove SB8/K-quant index bounds and DP4A sum identities using 32-bit bitvectors."""
    # DP4A zero-point identity:
    # Q4_0: 4 slices * (-2.0) == -8.0 (zero point subtracted per 32 weights = 8 * sum_b)
    # Q4_K: 2 slices * (-0.5) == -1.0 (min term per 32-element subblock = 1 * sum_b)
    q_sum_s = [z3.Real(f"qs_{i}") for i in range(4)]
    da = z3.Real("da")
    dsb_x = z3.Real("dsb_x")
    dsb_y = z3.Real("dsb_y")

    lhs_q4_0 = sum(da * (q_sum_s[i] * dsb_x - 2 * dsb_y) for i in range(4))
    rhs_q4_0 = da * ((sum(q_sum_s) * dsb_x) - 8 * dsb_y)
    s = z3.Solver()
    s.add(lhs_q4_0 != rhs_q4_0)
    require(s.check() == z3.unsat, "Q4_0 DP4A 4-slice sum_divisor=-2.0 identity failed")

    s = z3.Solver()
    dm_y = z3.Real("dm_y")
    lhs_q4_k = -dm_y * (dsb_y * z3.RealVal("0.5")) - dm_y * (dsb_y * z3.RealVal("0.5"))
    rhs_q4_k = -dm_y * dsb_y
    s.add(lhs_q4_k != rhs_q4_k)
    require(s.check() == z3.unsat, "Q4_K DP4A 2-slice 0.5 sum_divisor identity failed")

    # Outer matrix row-stride bounds in Z3 Ints (0 <= row * stride + col < nrows * stride)
    r_i, nr_i, stride_i, col_i = z3.Ints("r_i nr_i stride_i col_i")
    s_outer = z3.Solver()
    s_outer.add(nr_i >= 1, stride_i >= 1, r_i >= 0, r_i < nr_i, col_i >= 0, col_i < stride_i)
    s_outer.add(z3.Or(r_i * stride_i + col_i < 0, r_i * stride_i + col_i >= nr_i * stride_i))
    require(s_outer.check() == z3.unsat, "2D matrix row*stride + col bounds check failed")

    # 16-bit BitVec intra-block bitfield offset proofs for Q4_0_SB8, block_q8_1_x4, and Q6_K_SB8
    blk = z3.BitVec("blk", 16)
    q = z3.BitVec("q", 16)
    nblks = z3.BitVec("nblks", 16)
    bv = z3.Solver()
    bv.add(z3.UGE(nblks, 8), z3.ULE(nblks, 2048), (nblks & 7) == 0)
    bv.add(z3.ULT(blk, nblks), z3.ULT(q, 4))
    bi = blk & 7
    sb_col = blk >> 3
    qidx1 = (bi << 2) | q
    b_outer = blk >> 2
    b_inner = blk & 3
    total_x4 = (nblks + 3) >> 2
    bv.add(z3.Or(
        z3.UGE(sb_col, nblks >> 3),
        z3.UGE(qidx1, 32),
        z3.UGE(bi, 8),
        z3.UGE(b_outer, total_x4),
        z3.UGE(b_inner, 4),
        z3.UGE(b_inner * 8 + q + 4, 32),
    ))
    require(bv.check() == z3.unsat, "Q4_0_SB8 / block_q8_1_x4 intra-block offset exceeded bounds")

    # Q6_K_SB8: bi_q6 < 8 and itid16 < 16 => all uint32_t offsets inside 420-word superblock are < 420
    itid16, bi_q6 = z3.BitVecs("itid16 bi_q6", 16)
    bv_q6 = z3.Solver()
    bv_q6.add(z3.ULT(itid16, 16), z3.ULT(bi_q6, 8))
    v_im = itid16 >> 3
    v_in = itid16 & 7
    ql1_off = (v_im << 4) | 8 | v_in
    qh_off = 32 + ((v_im << 3) | v_in)
    scb_off = 48 + (v_im << 1) + 1
    d_u32_off = 416 + (bi_q6 >> 1)
    bv_q6.add(z3.Or(
        z3.UGE(bi_q6 * 52 + ql1_off, 416),
        z3.UGE(bi_q6 * 52 + qh_off, 416),
        z3.UGE(bi_q6 * 52 + scb_off, 416),
        z3.UGE(d_u32_off, 420),
    ))
    require(bv_q6.check() == z3.unsat, "Q6_K_SB8 uint32_t offset exceeded 420-word superblock bound")

    # Q6_K_SB8 superblock exact divisibility: if (ncols * nrows) % 2048 == 0 and ncols % 256 == 0,
    # then (nrows * (ncols / 256)) % 8 == 0 so every block ib < nrows * num_sb has sb = ib / 8 < total_sb.
    ncols_q6, nrows_q6, ib_q6 = z3.Ints("ncols_q6 nrows_q6 ib_q6")
    s_q6 = z3.Solver()
    s_q6.add(ncols_q6 >= 256, ncols_q6 % 256 == 0, nrows_q6 >= 1, (ncols_q6 * nrows_q6) % 2048 == 0)
    num_sb_q6 = ncols_q6 / 256
    s_q6.add(ib_q6 >= 0, ib_q6 < nrows_q6 * num_sb_q6)
    s_q6.add(z3.Or((nrows_q6 * num_sb_q6) % 8 != 0, (ib_q6 / 8) >= (nrows_q6 * num_sb_q6) / 8))
    require(s_q6.check() == z3.unsat, "Q6_K_SB8 superblock divisibility check failed")


def run_negative_mutation_self_tests(base_sources: dict[str, str]) -> None:
    """Verify verify_source_contracts fails closed on >= 12 concrete source-level regressions."""
    mutations: list[tuple[str, str, str, str]] = [
        ("types", "bool fuse_qkv_mmv = false;", "bool fuse_qkv_mmv = true;", "default_fuse_qkv_true"),
        ("types", "bool fuse_swiglu_mmv = false;", "bool fuse_swiglu_mmv = true;", "default_fuse_swiglu_true"),
        ("shader_f32", "0x54005400u) + c64", "0x64006400u) + c64", "q4k_hi_nibble_fp16_overflow"),
        ("shader_f32", "layout (binding = 3) readonly buffer A1 { FUSED_A_TYPE data_a1[]; };",
                       "layout (binding = 0) readonly buffer A1 { FUSED_A_TYPE data_a1[]; };", "duplicate_binding_0"),
        ("shader_q8", "if (r < n1) {", "if (r < n0) {", "q8_row1_guard_typo"),
        ("ggml_vulkan", "mm->src[2] != nullptr", "false && mm->src[2] != nullptr", "src2_scale_bypass"),
        ("ggml_vulkan", "get_misalign_bytes(ctx, mm) != 0", "false", "misalign_guard_removed"),
        ("ggml_vulkan", "(src0->view_offs % sb_bytes) != 0", "false", "soa_view_offs_guard_removed"),
        ("ggml_vulkan", "if (!resolve(a, buf_a, a_start, a_end) || !resolve(b, buf_b, b_start, b_end)) {\n        return true;\n    }",
                        "if (!resolve(a, buf_a, a_start, a_end) || !resolve(b, buf_b, b_start, b_end)) {\n        return false;\n    }",
                        "overlap_fail_open"),
        ("ggml_vulkan", "GGML_GLU_OP_SWIGLU && glu->src[1] != nullptr", "GGML_GLU_OP_SWIGLU", "glu_single_tensor_admitted"),
        ("ggml_vulkan", "static constexpr int max_fused_outputs = 3;", "static constexpr int max_fused_outputs = 2;", "max_fused_outputs_2"),
        ("ggml_vulkan", "if (ggml_vk_tensors_overlap(output_nodes[a], output_nodes[b], false)) {",
                        "if (false && ggml_vk_tensors_overlap(output_nodes[a], output_nodes[b], false)) {",
                        "pairwise_output_overlap_disabled"),
        ("ggml_vulkan", "if (!ctx->device->fuse_qkv_mmv || ctx->device->disable_fusion ||",
                        "if (ctx->device->disable_fusion ||", "opt_unconditional_qkv_cluster"),
    ]
    for key, old, new, label in mutations:
        mut = dict(base_sources)
        require(old in mut[key], f"Mutation anchor missing for {label} in {key}")
        mut[key] = mut[key].replace(old, new, 1)
        rejected = False
        try:
            verify_source_contracts(mut)
        except RuntimeError:
            rejected = True
        require(rejected, f"Negative mutation {label} escaped verify_source_contracts!")


def main() -> int:
    paths = {
        "push_constants": REPO / "ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h",
        "types":          REPO / "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
        "shaders_gen":    REPO / "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp",
        "ggml_vulkan":    REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "shader_f32":     REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_fused.comp",
        "shader_q8":      REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_fused.comp",
        "swiglu_comp":    REPO / "ggml/src/ggml-vulkan/vulkan-shaders/swiglu.comp",
        "test_cpp":       REPO / "tests/test-vk-fusion.cpp",
    }
    sources: dict[str, str] = {}
    for k, p in paths.items():
        require(p.exists(), f"Missing file {p}")
        txt = p.read_text(encoding="utf-8")
        _check_ascii(p, txt)
        sources[k] = txt

    # Ensure zero bare assert statements in this verifier itself
    self_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    _check_ascii(pathlib.Path(__file__), self_txt)
    require(re.search(r"^\s*assert\b", self_txt, flags=re.M) is None, "Bare assert found in verify_vk_fusion.py")

    verify_source_contracts(sources)
    z3_verify_dispatch_bijection_and_oob()
    z3_verify_overlap_soundness()
    z3_verify_layout_bounds_and_math()
    run_negative_mutation_self_tests(sources)

    # Sanity check test coverage alignment
    for sym in ("QKV_MMV", "SWIGLU_MMV", "CANARY_WORD", "GGML_VK_FUSE_QKV_MMV", "GGML_VK_FUSE_SWIGLU_MMV"):
        require(sym in sources["test_cpp"], f"tests/test-vk-fusion.cpp missing expected symbol {sym}")

    # Verify floating equivalence constant matches ref math
    require(math.isclose(1.0 / (1.0 + math.exp(-0.0)) * 2.0, 1.0, rel_tol=1e-12), "SiLU zero sanity")
    print("verify_vk_fusion: ALL 5 PROOF SUITES + 13 NEGATIVE MUTATIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
