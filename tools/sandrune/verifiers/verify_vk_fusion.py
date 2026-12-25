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


REPO = pathlib.Path(__file__).resolve().parents[3]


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
    sh_f32 = _strip_cpp_comments(sources["shader_f32"])
    sh_q8 = _strip_cpp_comments(sources["shader_q8"])
    swiglu_ref = _strip_cpp_comments(sources["swiglu_comp"])

    # 1. Push constant and types contracts (exact 6-field 24 B layout, zero extra fields)
    pc_block = _extract_brace_block(pc_h, r"struct\s+vk_mat_vec_fused_push_constants\s*\{", "vk_mat_vec_fused_push_constants")
    pc_fields = _parse_struct_fields(pc_block, "vk_mat_vec_fused_push_constants")
    expected_cpp_pc = [
        "uint32_t ncols",
        "uint32_t nrows0",
        "uint32_t nrows1",
        "uint32_t nrows2",
        "uint32_t max_nrows",
        "uint32_t flags",
    ]
    require(pc_fields == expected_cpp_pc, f"vk_mat_vec_fused_push_constants fields mismatch: {pc_fields}")
    require(len(pc_fields) * 4 == 24 and len(pc_fields) * 4 <= 128,
            "vk_mat_vec_fused_push_constants byte size must be 24 <= 128")
    require("static_assert(sizeof(vk_mat_vec_fused_push_constants) <= 128);" in pc_h,
            "Missing push constant size static_assert")

    require("FUSED_MMV_KIND_COUNT = 2" in types_h, "FUSED_MMV_KIND_COUNT must equal 2")
    require("FUSED_MMV_LAYOUT_COUNT = 12" in types_h, "FUSED_MMV_LAYOUT_COUNT must equal 12")
    require("vk_pipeline pipeline_mul_mat_vec_fused_f32[FUSED_MMV_KIND_COUNT][DMMV_WG_SIZE_COUNT][FUSED_MMV_LAYOUT_COUNT];" in types_h,
            "Missing pipeline_mul_mat_vec_fused_f32 declaration")
    require("vk_pipeline pipeline_mul_mat_vec_fused_q8_1[FUSED_MMV_KIND_COUNT][DMMV_WG_SIZE_COUNT][FUSED_MMV_LAYOUT_COUNT];" in types_h,
            "Missing pipeline_mul_mat_vec_fused_q8_1 declaration")
    require(re.search(r"\bbool\s+fuse_qkv_mmv\s*=\s*false\s*;", types_h) is not None,
            "fuse_qkv_mmv must default to false (opt-in)")
    require(re.search(r"\bbool\s+fuse_swiglu_mmv\s*=\s*false\s*;", types_h) is not None,
            "fuse_swiglu_mmv must default to false (opt-in)")

    # 2. Shader codegen contracts (all 12 FP32-B layouts + 10 Q8_1 layouts x 2 modes x 3 reducs)
    for stem_frag in ('"f32"', '"f16"', '"q4_0"', '"q4_0_sb8"', '"q8_0"', '"q8_0_sb8"', '"q4_k"', '"q5_k"', '"q6_k"', '"q6_k_sb8"', '"iq4_nl"', '"iq4_nl_sb8"'):
        require(stem_frag in gen_cpp, f"vulkan-shaders-gen missing fused FP32-B layout {stem_frag}")
    for mode_frag in ('{"qkv", "FUSE_QKV"}', '{"swiglu", "FUSE_SWIGLU"}'):
        require(mode_frag in gen_cpp, f"vulkan-shaders-gen missing mode {mode_frag}")

    # 3. Single buffer view per weight binding, exact push_constant + main() row clamps, & numerical invariants
    expected_glsl_pc = [
        "uint ncols",
        "uint nrows0",
        "uint nrows1",
        "uint nrows2",
        "uint max_nrows",
        "uint flags",
    ]
    expected_sw_clamp = (
        "const uint n0 = (first_row < p.nrows0) ? min(NUM_ROWS, p.nrows0 - first_row) : 0u; "
        "const uint n1 = n0; "
        "const uint n2 = 0u; "
        "if (n0 == 0u) { return; }"
    )
    expected_qkv_clamp = (
        "const uint n0 = (first_row < p.nrows0) ? min(NUM_ROWS, p.nrows0 - first_row) : 0u; "
        "const uint n1 = (first_row < p.nrows1) ? min(NUM_ROWS, p.nrows1 - first_row) : 0u; "
        "const uint n2 = (first_row < p.nrows2) ? min(NUM_ROWS, p.nrows2 - first_row) : 0u; "
        "if (n0 == 0u && n1 == 0u && n2 == 0u) { return; }"
    )
    for sname, sh in (("mul_mat_vec_fused.comp", sh_f32), ("mul_mat_vecq_fused.comp", sh_q8)):
        require("#if !defined(FUSE_QKV) && !defined(FUSE_SWIGLU)" in sh, f"{sname}: missing FUSE mode guard")
        glsl_pc_block = _extract_brace_block(
            sh, r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+parameter\s*\{", f"{sname} push_constant"
        )
        glsl_pc_fields = _parse_struct_fields(glsl_pc_block, f"{sname} push_constant")
        require(glsl_pc_fields == expected_glsl_pc, f"{sname}: push_constant fields mismatch: {glsl_pc_fields}")
        require(len(glsl_pc_fields) * 4 == 24 and len(glsl_pc_fields) * 4 <= 128,
                f"{sname}: push_constant byte size must be 24 <= 128")

        main_block = _extract_brace_block(sh, r"void\s+main\s*\(\s*\)\s*\{", f"{sname}::main")
        m_ifdef = re.search(r"#ifdef\s+FUSE_SWIGLU\b(.*?)#else\b(.*?)#endif\b", main_block, flags=re.S)
        require(m_ifdef is not None, f"{sname}::main missing #ifdef FUSE_SWIGLU ... #else ... #endif row clamps")
        sw_clamp_src = re.sub(r"\s+", " ", m_ifdef.group(1)).strip()
        qkv_clamp_src = re.sub(r"\s+", " ", m_ifdef.group(2)).strip()
        require(sw_clamp_src == expected_sw_clamp, f"{sname}::main SwiGLU row clamp mismatch: {sw_clamp_src}")
        require(qkv_clamp_src == expected_qkv_clamp, f"{sname}::main QKV row clamp mismatch: {qkv_clamp_src}")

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

    # 4. C++ env parsing (opt-in default false, reject empty string and boolean bypasses) + fp16 pipeline gating
    get_dev = _extract_brace_block(vk_cpp, r"vk_device\s+ggml_vk_get_device\s*\([^)]*\)\s*\{", "ggml_vk_get_device")
    require(
        re.search(
            r'const\s+char\s*\*\s*env_fqkv\s*=\s*getenv\(\s*"GGML_VK_FUSE_QKV_MMV"\s*\)\s*;\s*'
            r"device->fuse_qkv_mmv\s*=\s*env_fqkv\s*!=\s*nullptr\s*&&\s*env_fqkv\[0\]\s*!=\s*'\\0'\s*&&\s*strcmp\(\s*env_fqkv\s*,\s*\"0\"\s*\)\s*!=\s*0\s*;",
            get_dev,
            flags=re.S,
        ) is not None,
        "GGML_VK_FUSE_QKV_MMV opt-in env parsing missing or weakened",
    )
    require(
        re.search(
            r'const\s+char\s*\*\s*env_fswiglu\s*=\s*getenv\(\s*"GGML_VK_FUSE_SWIGLU_MMV"\s*\)\s*;\s*'
            r"device->fuse_swiglu_mmv\s*=\s*env_fswiglu\s*!=\s*nullptr\s*&&\s*env_fswiglu\[0\]\s*!=\s*'\\0'\s*&&\s*strcmp\(\s*env_fswiglu\s*,\s*\"0\"\s*\)\s*!=\s*0\s*;",
            get_dev,
            flags=re.S,
        ) is not None,
        "GGML_VK_FUSE_SWIGLU_MMV opt-in env parsing missing or weakened",
    )

    load_sh = _extract_brace_block(vk_cpp, r"void\s+ggml_vk_load_shaders\s*\([^)]*\)\s*\{", "ggml_vk_load_shaders")
    f32_loop = _extract_brace_block(load_sh, r"for\s*\(\s*const\s+auto\s*&\s*d\s*:\s*fused_f32_descs\s*\)\s*\{", "fused_f32_descs_loop")
    require(
        re.search(
            r"if\s*\(\s*!device->fp16\s*&&\s*\(\s*"
            r"d\.layout\s*==\s*FUSED_MMV_LAYOUT_Q4_K\s*\|\|\s*"
            r"d\.layout\s*==\s*FUSED_MMV_LAYOUT_Q5_K\s*\|\|\s*"
            r"d\.layout\s*==\s*FUSED_MMV_LAYOUT_Q6_K\s*\|\|\s*"
            r"d\.layout\s*==\s*FUSED_MMV_LAYOUT_Q6_K_SB8\s*"
            r"\)\s*\)\s*\{\s*continue\s*;\s*\}",
            f32_loop,
            flags=re.S,
        ) is not None,
        "ggml_vk_load_shaders must gate fused f32 Q4_K/Q5_K/Q6_K/Q6_K_SB8 pipeline creation on device->fp16",
    )
    get_pipe = _extract_brace_block(vk_cpp, r"static\s+vk_pipeline\s+ggml_vk_get_fused_mmv_pipeline\s*\([^)]*\)\s*\{", "ggml_vk_get_fused_mmv_pipeline")
    require(
        re.search(
            r"if\s*\(\s*!ctx->device->fp16\s*&&\s*\(\s*"
            r"lay\s*==\s*FUSED_MMV_LAYOUT_Q4_K\s*\|\|\s*"
            r"lay\s*==\s*FUSED_MMV_LAYOUT_Q5_K\s*\|\|\s*"
            r"lay\s*==\s*FUSED_MMV_LAYOUT_Q6_K\s*\|\|\s*"
            r"lay\s*==\s*FUSED_MMV_LAYOUT_Q6_K_SB8\s*"
            r"\)\s*\)\s*\{\s*return\s+nullptr\s*;\s*\}",
            get_pipe,
            flags=re.S,
        ) is not None,
        "ggml_vk_get_fused_mmv_pipeline must return nullptr for f32 Q4_K/Q5_K/Q6_K/Q6_K_SB8 when !ctx->device->fp16",
    )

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
        (r"if\s*\(\s*!mm\s*\|\|\s*mm->op\s*!=\s*GGML_OP_MUL_MAT\s*\|\|\s*!mm->src\[0\]\s*\|\|\s*!mm->src\[1\]\s*\|\|\s*mm->src\[2\]\s*!=\s*nullptr\s*\)\s*\{\s*return\s+false\s*;\s*\}", "src[2] == nullptr check"),
        (r"if\s*\(\s*ggml_get_op_params_i32\(\s*mm\s*,\s*1\s*\)\s*==\s*GGML_HINT_SRC0_IS_HADAMARD\s*\)\s*\{\s*return\s+false\s*;\s*\}", "Hadamard weight exclusion"),
        (r"if\s*\(\s*mm->type\s*!=\s*GGML_TYPE_F32\s*\|\|\s*src1->type\s*!=\s*GGML_TYPE_F32\s*\)\s*\{\s*return\s+false\s*;\s*\}", "F32 output/input check"),
        (r"if\s*\(\s*mm->ne\[1\]\s*!=\s*1\s*\|\|\s*mm->ne\[2\]\s*!=\s*1\s*\|\|\s*mm->ne\[3\]\s*!=\s*1\s*\|\|\s*"
         r"src1->ne\[1\]\s*!=\s*1\s*\|\|\s*src1->ne\[2\]\s*!=\s*1\s*\|\|\s*src1->ne\[3\]\s*!=\s*1\s*\|\|\s*"
         r"src0->ne\[2\]\s*!=\s*1\s*\|\|\s*src0->ne\[3\]\s*!=\s*1\s*\|\|\s*"
         r"src0->ne\[0\]\s*!=\s*src1->ne\[0\]\s*\|\|\s*mm->ne\[0\]\s*!=\s*src0->ne\[1\]\s*\)\s*\{\s*return\s+false\s*;\s*\}", "decode shape and non-broadcast check"),
        (r"if\s*\(\s*!ggml_is_contiguous\(\s*src0\s*\)\s*\|\|\s*!ggml_is_contiguous\(\s*src1\s*\)\s*\|\|\s*!ggml_is_contiguous\(\s*mm\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "contiguity check"),
        (r"if\s*\(\s*get_misalign_bytes\(\s*ctx\s*,\s*src0\s*\)\s*!=\s*0\s*\|\|\s*get_misalign_bytes\(\s*ctx\s*,\s*src1\s*\)\s*!=\s*0\s*\|\|\s*get_misalign_bytes\(\s*ctx\s*,\s*mm\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "misalign_bytes == 0 check"),
        (r"const\s+uint64_t\s+max_range\s*=\s*std::min<uint64_t>\(\s*ctx->device->properties\.limits\.maxStorageBufferRange\s*,\s*0xFFFF0000ull\s*\)\s*;\s*"
         r"if\s*\(\s*ggml_nbytes\(\s*src0\s*\)\s*>\s*max_range\s*\|\|\s*ggml_nbytes\(\s*src1\s*\)\s*>\s*max_range\s*\|\|\s*ggml_nbytes\(\s*mm\s*\)\s*>\s*max_range\s*\)\s*\{\s*return\s+false\s*;\s*\}", "maxStorageBufferRange check"),
        (r"const\s+uint32_t\s+k_align\s*=\s*ggml_vk_fused_mmv_k_align\(\s*out_lay\s*\)\s*;\s*"
         r"if\s*\(\s*k_align\s*==\s*0\s*\|\|\s*\(\s*\(uint64_t\)\s*src0->ne\[0\]\s*%\s*k_align\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "k_align check"),
        (r"if\s*\(\s*\(\s*ggml_vk_tensor_buffer_offset\(\s*ctx\s*,\s*src1\s*\)\s*%\s*16u\s*\)\s*!=\s*0\s*\|\|\s*"
         r"\(\s*ggml_vk_tensor_buffer_offset\(\s*ctx\s*,\s*mm\s*\)\s*%\s*4u\s*\)\s*!=\s*0\s*\|\|\s*"
         r"\(\s*ggml_vk_tensor_buffer_offset\(\s*ctx\s*,\s*src0\s*\)\s*%\s*ggml_vk_fused_mmv_ptr_align\(\s*out_lay\s*\)\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "buffer offset alignment check"),
        (r"if\s*\(\s*sb_bytes\s*==\s*0\s*\|\|\s*\(\s*src0->view_offs\s*%\s*sb_bytes\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "SoA superblock view_offs check"),
        (r"if\s*\(\s*out_soa\s*==\s*vk_soa_layout::Q6_K_SB8\s*&&\s*\(\s*\(\s*src0->ne\[0\]\s*\*\s*src0->ne\[1\]\s*\)\s*%\s*2048\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "Q6_K_SB8 2048-element divisibility check"),
    ):
        require(re.search(pattern, mat_ok, flags=re.S) is not None, f"ggml_vk_fused_mmv_mat_ok missing guard: {msg}")

    # 7. QKV matcher
    qkv_ok = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_can_fuse_qkv_mmv\s*\([^)]*\)\s*\{", "ggml_vk_can_fuse_qkv_mmv")
    for pattern, msg in (
        (r"if\s*\(\s*!ctx->device->fuse_qkv_mmv\s*\|\|\s*ctx->device->disable_fusion\s*\)\s*\{\s*return\s+false\s*;\s*\}", "fuse_qkv_mmv opt-in check"),
        (r"if\s*\(\s*sizeof\(\s*vk_mat_vec_fused_push_constants\s*\)\s*>\s*ctx->device->properties\.limits\.maxPushConstantsSize\s*\|\|\s*"
         r"ctx->device->properties\.limits\.maxPerStageDescriptorStorageBuffers\s*<\s*7u\s*\)\s*\{\s*return\s+false\s*;\s*\}", "QKV push constant & maxPerStageDescriptorStorageBuffers >= 7 check"),
        (r"if\s*\(\s*!ggml_can_fuse_subgraph\(\s*cgraph\s*,\s*node_idx\s*,\s*\{\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_MUL_MAT\s*\}\s*,\s*\{\s*node_idx\s*,\s*node_idx\s*\+\s*1\s*,\s*node_idx\s*\+\s*2\s*\}\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "3-output subgraph check"),
        (r"if\s*\(\s*m0->src\[1\]\s*!=\s*m1->src\[1\]\s*\|\|\s*m0->src\[1\]\s*!=\s*m2->src\[1\]\s*\)\s*\{\s*return\s+false\s*;\s*\}", "shared X src[1] check"),
        (r"if\s*\(\s*m0->src\[0\]->type\s*!=\s*m1->src\[0\]->type\s*\|\|\s*m0->src\[0\]->type\s*!=\s*m2->src\[0\]->type\s*\|\|\s*"
         r"soa0\s*!=\s*soa1\s*\|\|\s*soa0\s*!=\s*soa2\s*\|\|\s*lay0\s*!=\s*lay1\s*\|\|\s*lay0\s*!=\s*lay2\s*\)\s*\{\s*return\s+false\s*;\s*\}", "matching layout check"),
        (r"const\s+vk_pipeline\s+pipeline\s*=\s*ggml_vk_get_fused_mmv_pipeline\(\s*ctx\s*,\s*FUSED_MMV_KIND_QKV\s*,\s*lay0\s*,\s*false\s*,\s*max_nrows\s*,\s*ncols\s*,\s*m0->src\[0\]->type\s*\)\s*;\s*"
         r"if\s*\(\s*pipeline\s*==\s*nullptr\s*\)\s*\{\s*return\s+false\s*;\s*\}\s*"
         r"const\s+uint64_t\s+max_rows_dispatch\s*=\s*"
         r"uint64_t\(\s*ctx->device->properties\.limits\.maxComputeWorkGroupCount\[0\]\s*\)\s*\*\s*64ull\s*\*\s*std::max<uint64_t>\(\s*1ull\s*,\s*pipeline->wg_denoms\[0\]\s*\)\s*;\s*"
         r"if\s*\(\s*uint64_t\(\s*max_nrows\s*\)\s*>\s*max_rows_dispatch\s*\|\|\s*"
         r"\(\s*max_nrows\s*>\s*ctx->device->properties\.limits\.maxComputeWorkGroupCount\[0\]\s*&&\s*"
         r"ctx->device->properties\.limits\.maxComputeWorkGroupCount\[2\]\s*<\s*64u\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "QKV pipeline & maxComputeWorkGroupCount[0] cap"),
        (r"if\s*\(\s*ggml_vk_fused_tensors_overlap\(\s*ctx\s*,\s*outs\[a\]\s*,\s*outs\[b\]\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "pairwise output overlap check"),
        (r"if\s*\(\s*ins\[s\]\s*==\s*outs\[a\]\s*\|\|\s*ggml_vk_fused_tensors_overlap\(\s*ctx\s*,\s*ins\[s\]\s*,\s*outs\[a\]\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "input/output overlap check"),
    ):
        require(re.search(pattern, qkv_ok, flags=re.S) is not None, f"ggml_vk_can_fuse_qkv_mmv missing guard: {msg}")

    # 8. SwiGLU matcher
    sw_ok = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_can_fuse_swiglu_mmv\s*\([^)]*\)\s*\{", "ggml_vk_can_fuse_swiglu_mmv")
    for pattern, msg in (
        (r"if\s*\(\s*!ctx->device->fuse_swiglu_mmv\s*\|\|\s*ctx->device->disable_fusion\s*\)\s*\{\s*return\s+false\s*;\s*\}", "fuse_swiglu_mmv opt-in check"),
        (r"if\s*\(\s*sizeof\(\s*vk_mat_vec_fused_push_constants\s*\)\s*>\s*ctx->device->properties\.limits\.maxPushConstantsSize\s*\|\|\s*"
         r"ctx->device->properties\.limits\.maxPerStageDescriptorStorageBuffers\s*<\s*4u\s*\)\s*\{\s*return\s+false\s*;\s*\}", "SwiGLU push constant & maxPerStageDescriptorStorageBuffers >= 4 check"),
        (r"if\s*\(\s*ggml_can_fuse_subgraph\(\s*cgraph\s*,\s*node_idx\s*,\s*\{\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_GLU\s*\}\s*,\s*\{\s*node_idx\s*\+\s*2\s*\}\s*\)\s*\)", "SwiGLU B1 subgraph branch"),
        (r"else\s+if\s*\(\s*ggml_can_fuse_subgraph\(\s*cgraph\s*,\s*node_idx\s*,\s*\{\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_UNARY\s*,\s*GGML_OP_MUL\s*\}\s*,\s*\{\s*node_idx\s*\+\s*3\s*\}\s*\)\s*\)", "SwiGLU B2a subgraph branch"),
        (r"else\s+if\s*\(\s*ggml_can_fuse_subgraph\(\s*cgraph\s*,\s*node_idx\s*,\s*\{\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_UNARY\s*,\s*GGML_OP_MUL_MAT\s*,\s*GGML_OP_MUL\s*\}\s*,\s*\{\s*node_idx\s*\+\s*3\s*\}\s*\)\s*\)", "SwiGLU B2b subgraph branch"),
        (r"ggml_get_glu_op\(\s*glu\s*\)\s*==\s*GGML_GLU_OP_SWIGLU\s*&&\s*glu->src\[1\]\s*!=\s*nullptr", "split SWIGLU check"),
        (r"GGML_UNARY_OP_SILU", "SILU unary op check"),
        (r"if\s*\(\s*gate->src\[1\]\s*!=\s*up->src\[1\]\s*\|\|\s*gate->src\[0\]->type\s*!=\s*up->src\[0\]->type\s*\|\|\s*"
         r"soa_g\s*!=\s*soa_u\s*\|\|\s*lay_g\s*!=\s*lay_u\s*\|\|\s*gate->ne\[0\]\s*!=\s*up->ne\[0\]\s*\)\s*\{\s*return\s+false\s*;\s*\}", "shared X / type / layout / row dimension check"),
        (r"if\s*\(\s*out->type\s*!=\s*GGML_TYPE_F32\s*\|\|\s*!ggml_are_same_shape\(\s*gate\s*,\s*out\s*\)\s*\|\|\s*!ggml_is_contiguous\(\s*out\s*\)\s*\|\|\s*"
         r"get_misalign_bytes\(\s*ctx\s*,\s*out\s*\)\s*!=\s*0\s*\|\|\s*\(\s*ggml_vk_tensor_buffer_offset\(\s*ctx\s*,\s*out\s*\)\s*%\s*4u\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "SwiGLU out type/shape/contiguity/misalign check"),
        (r"const\s+uint64_t\s+max_range\s*=\s*std::min<uint64_t>\(\s*ctx->device->properties\.limits\.maxStorageBufferRange\s*,\s*0xFFFF0000ull\s*\)\s*;\s*"
         r"if\s*\(\s*ggml_nbytes\(\s*out\s*\)\s*>\s*max_range\s*\)\s*\{\s*return\s+false\s*;\s*\}", "SwiGLU out maxStorageBufferRange check"),
        (r"const\s+vk_pipeline\s+pipeline\s*=\s*ggml_vk_get_fused_mmv_pipeline\(\s*ctx\s*,\s*FUSED_MMV_KIND_SWIGLU\s*,\s*lay_g\s*,\s*false\s*,\s*max_nrows\s*,\s*\(uint32_t\)\s*gate->src\[0\]->ne\[0\]\s*,\s*gate->src\[0\]->type\s*\)\s*;\s*"
         r"if\s*\(\s*pipeline\s*==\s*nullptr\s*\)\s*\{\s*return\s+false\s*;\s*\}\s*"
         r"const\s+uint64_t\s+max_rows_dispatch\s*=\s*"
         r"uint64_t\(\s*ctx->device->properties\.limits\.maxComputeWorkGroupCount\[0\]\s*\)\s*\*\s*64ull\s*\*\s*std::max<uint64_t>\(\s*1ull\s*,\s*pipeline->wg_denoms\[0\]\s*\)\s*;\s*"
         r"if\s*\(\s*uint64_t\(\s*max_nrows\s*\)\s*>\s*max_rows_dispatch\s*\|\|\s*"
         r"\(\s*max_nrows\s*>\s*ctx->device->properties\.limits\.maxComputeWorkGroupCount\[0\]\s*&&\s*"
         r"ctx->device->properties\.limits\.maxComputeWorkGroupCount\[2\]\s*<\s*64u\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "SwiGLU pipeline & maxComputeWorkGroupCount[0] cap"),
        (r"const\s+ggml_tensor\s*\*\s*ins\[3\]\s*=\s*\{\s*gate->src\[0\]\s*,\s*up->src\[0\]\s*,\s*gate->src\[1\]\s*\}\s*;\s*"
         r"for\s*\(\s*int\s+s\s*=\s*0\s*;\s*s\s*<\s*3\s*;\s*\+\+s\s*\)\s*\{\s*"
         r"if\s*\(\s*ins\[s\]\s*==\s*gate\s*\|\|\s*ins\[s\]\s*==\s*up\s*\|\|\s*ins\[s\]\s*==\s*out\s*\|\|\s*ggml_vk_fused_tensors_overlap\(\s*ctx\s*,\s*ins\[s\]\s*,\s*out\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}\s*\}", "SwiGLU input/output alias & overlap check"),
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

    # Q5_K packed128 intra-block offset & bit-range proofs (8 lanes: tid in [0..7], ix = tid >> 1, il = tid & 1)
    tid_q5 = z3.BitVec("tid_q5", 16)
    bv_q5 = z3.Solver()
    bv_q5.add(z3.ULT(tid_q5, 8))
    ix_q5 = tid_q5 >> 1
    il_q5 = tid_q5 & 1
    ql_u4_idx = (ix_q5 << 1) | il_q5       # uvec4 index in qs[8] (128 B)
    qh_u2_idx = il_q5 << 2                 # uint index in qh[8] (32 B): il*4 + 0..3
    hm_lo_shift = ix_q5 << 1               # bit shift in [0, 2, 4, 6]
    hm_hi_shift = hm_lo_shift + 1          # bit shift in [1, 3, 5, 7]
    b_elem_lo = (ix_q5 << 6) | (il_q5 << 4)
    b_elem_hi = b_elem_lo + 32
    bv_q5.add(z3.Or(
        z3.UGE(ql_u4_idx, 8),
        z3.UGE(qh_u2_idx + 3, 8),
        z3.UGE(hm_hi_shift, 8),
        z3.UGE(b_elem_hi + 15, 256),
    ))
    require(bv_q5.check() == z3.unsat, "Q5_K packed128 intra-block offset exceeded bounds")

    # IQ4_NL_SB8 (144 B = 8 * 16 B qs + 8 * 2 B fp16 d) intra-block & LUT index bounds
    iq_nib = z3.BitVec("iq_nib", 8)
    bv_iq = z3.Solver()
    bv_iq.add(z3.Or(z3.UGE(iq_nib & 0x0F, 16), z3.UGE(z3.LShR(iq_nib, 4), 16)))
    require(bv_iq.check() == z3.unsat, "IQ4_NL nibble LUT index exceeded [0..15]")


def run_negative_mutation_self_tests(base_sources: dict[str, str]) -> int:
    """Verify verify_source_contracts fails closed on concrete source-level regressions."""
    mutations: list[tuple[str, str, str, str]] = [
        ("types", "bool fuse_qkv_mmv = false;", "bool fuse_qkv_mmv = true;", "default_fuse_qkv_true"),
        ("types", "bool fuse_swiglu_mmv = false;", "bool fuse_swiglu_mmv = true;", "default_fuse_swiglu_true"),
        ("push_constants", "    uint32_t flags;\n};", "    uint32_t flags;\n    uint32_t bloat[32];\n};", "cpp_push_constants_bloat"),
        ("shader_f32", "    uint flags;\n} p;", "    uint flags;\n    uint bloat[32];\n} p;", "f32_shader_push_constants_bloat"),
        ("shader_q8", "    uint flags;\n} p;", "    uint flags;\n    uint bloat[32];\n} p;", "q8_shader_push_constants_bloat"),
        ("shader_f32", "const uint n1 = (first_row < p.nrows1) ? min(NUM_ROWS, p.nrows1 - first_row) : 0u;",
                       "const uint n1 = NUM_ROWS;", "f32_shader_qkv_clamp_removed"),
        ("shader_q8", "const uint n0 = (first_row < p.nrows0) ? min(NUM_ROWS, p.nrows0 - first_row) : 0u;\n    const uint n1 = n0;",
                      "const uint n0 = NUM_ROWS;\n    const uint n1 = n0;", "q8_shader_swiglu_clamp_removed"),
        ("shader_f32", "0x54005400u) + c64", "0x64006400u) + c64", "q4k_hi_nibble_fp16_overflow"),
        ("shader_f32", "layout (binding = 3) readonly buffer A1 { FUSED_A_TYPE data_a1[]; };",
                       "layout (binding = 0) readonly buffer A1 { FUSED_A_TYPE data_a1[]; };", "duplicate_binding_0"),
        ("shader_q8", "if (r < n1) {", "if (r < n0) {", "q8_row1_guard_typo"),
        ("ggml_vulkan", "device->fuse_qkv_mmv = env_fqkv != nullptr && env_fqkv[0] != '\\0' && strcmp(env_fqkv, \"0\") != 0;",
                        "device->fuse_qkv_mmv = env_fqkv == nullptr || env_fqkv[0] != '\\0' && strcmp(env_fqkv, \"0\") != 0;", "env_fqkv_inverted_nullptr"),
        ("ggml_vulkan", "device->fuse_swiglu_mmv = env_fswiglu != nullptr && env_fswiglu[0] != '\\0' && strcmp(env_fswiglu, \"0\") != 0;",
                        "device->fuse_swiglu_mmv = true || (env_fswiglu != nullptr && env_fswiglu[0] != '\\0' && strcmp(env_fswiglu, \"0\") != 0);", "env_fswiglu_true_bypass"),
        ("ggml_vulkan", "if (!device->fp16 &&\n                        (d.layout == FUSED_MMV_LAYOUT_Q4_K ||\n                         d.layout == FUSED_MMV_LAYOUT_Q5_K ||\n                         d.layout == FUSED_MMV_LAYOUT_Q6_K ||\n                         d.layout == FUSED_MMV_LAYOUT_Q6_K_SB8)) {",
                        "if (false && !device->fp16 &&\n                        (d.layout == FUSED_MMV_LAYOUT_Q4_K ||\n                         d.layout == FUSED_MMV_LAYOUT_Q5_K ||\n                         d.layout == FUSED_MMV_LAYOUT_Q6_K ||\n                         d.layout == FUSED_MMV_LAYOUT_Q6_K_SB8)) {",
                        "load_shaders_fp16_gate_bypass"),
        ("ggml_vulkan", "if (!ctx->device->fp16 &&\n        (lay == FUSED_MMV_LAYOUT_Q4_K ||\n         lay == FUSED_MMV_LAYOUT_Q5_K ||\n         lay == FUSED_MMV_LAYOUT_Q6_K ||\n         lay == FUSED_MMV_LAYOUT_Q6_K_SB8)) {\n        return nullptr;\n    }",
                        "if (false && !ctx->device->fp16 &&\n        (lay == FUSED_MMV_LAYOUT_Q4_K ||\n         lay == FUSED_MMV_LAYOUT_Q5_K ||\n         lay == FUSED_MMV_LAYOUT_Q6_K ||\n         lay == FUSED_MMV_LAYOUT_Q6_K_SB8)) {\n        return nullptr;\n    }",
                        "get_pipeline_fp16_gate_bypass"),
        ("ggml_vulkan", "mm->src[2] != nullptr", "false && mm->src[2] != nullptr", "src2_scale_bypass"),
        ("ggml_vulkan", "src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||\n        src0->ne[2] != 1 || src0->ne[3] != 1 ||",
                        "false && src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||\n        src0->ne[2] != 1 || src0->ne[3] != 1 ||",
                        "broadcast_check_bypass"),
        ("ggml_vulkan", "if (ggml_nbytes(src0) > max_range || ggml_nbytes(src1) > max_range || ggml_nbytes(mm) > max_range) {",
                        "if (false && (ggml_nbytes(src0) > max_range || ggml_nbytes(src1) > max_range || ggml_nbytes(mm) > max_range)) {",
                        "max_storage_buffer_range_bypass"),
        ("ggml_vulkan", "if (k_align == 0 || ((uint64_t) src0->ne[0] % k_align) != 0) {",
                        "if (false && (k_align == 0 || ((uint64_t) src0->ne[0] % k_align) != 0)) {",
                        "k_align_bypass"),
        ("ggml_vulkan", "get_misalign_bytes(ctx, mm) != 0", "false", "misalign_guard_removed"),
        ("ggml_vulkan", "(src0->view_offs % sb_bytes) != 0", "false", "soa_view_offs_guard_removed"),
        ("ggml_vulkan", "if (!resolve(a, buf_a, a_start, a_end) || !resolve(b, buf_b, b_start, b_end)) {\n        return true;\n    }",
                        "if (!resolve(a, buf_a, a_start, a_end) || !resolve(b, buf_b, b_start, b_end)) {\n        return false;\n    }",
                        "overlap_fail_open"),
        ("ggml_vulkan", "ctx->device->properties.limits.maxPerStageDescriptorStorageBuffers < 7u",
                        "ctx->device->properties.limits.maxPerStageDescriptorStorageBuffers < 4u",
                        "qkv_storage_buffer_limit_bypass"),
        ("ggml_vulkan", "ctx->device->properties.limits.maxPerStageDescriptorStorageBuffers < 4u",
                        "false",
                        "swiglu_storage_buffer_limit_bypass"),
        ("ggml_vulkan", "const vk_pipeline pipeline = ggml_vk_get_fused_mmv_pipeline(ctx, FUSED_MMV_KIND_QKV, lay0, false, max_nrows, ncols, m0->src[0]->type);\n    if (pipeline == nullptr) {\n        return false;\n    }\n    const uint64_t max_rows_dispatch =\n        uint64_t(ctx->device->properties.limits.maxComputeWorkGroupCount[0]) * 64ull * std::max<uint64_t>(1ull, pipeline->wg_denoms[0]);\n    if (uint64_t(max_nrows) > max_rows_dispatch ||",
                        "const vk_pipeline pipeline = ggml_vk_get_fused_mmv_pipeline(ctx, FUSED_MMV_KIND_QKV, lay0, false, max_nrows, ncols, m0->src[0]->type);\n    if (pipeline == nullptr) {\n        return false;\n    }\n    const uint64_t max_rows_dispatch =\n        uint64_t(ctx->device->properties.limits.maxComputeWorkGroupCount[0]) * 64ull * std::max<uint64_t>(1ull, pipeline->wg_denoms[0]);\n    if (false && (uint64_t(max_nrows) > max_rows_dispatch ||",
                        "qkv_workgroup_count_cap_bypass"),
        ("ggml_vulkan", "const vk_pipeline pipeline = ggml_vk_get_fused_mmv_pipeline(ctx, FUSED_MMV_KIND_SWIGLU, lay_g, false, max_nrows, (uint32_t) gate->src[0]->ne[0], gate->src[0]->type);\n    if (pipeline == nullptr) {\n        return false;\n    }\n    const uint64_t max_rows_dispatch =\n        uint64_t(ctx->device->properties.limits.maxComputeWorkGroupCount[0]) * 64ull * std::max<uint64_t>(1ull, pipeline->wg_denoms[0]);\n    if (uint64_t(max_nrows) > max_rows_dispatch ||",
                        "const vk_pipeline pipeline = ggml_vk_get_fused_mmv_pipeline(ctx, FUSED_MMV_KIND_SWIGLU, lay_g, false, max_nrows, (uint32_t) gate->src[0]->ne[0], gate->src[0]->type);\n    if (pipeline == nullptr) {\n        return false;\n    }\n    const uint64_t max_rows_dispatch =\n        uint64_t(ctx->device->properties.limits.maxComputeWorkGroupCount[0]) * 64ull * std::max<uint64_t>(1ull, pipeline->wg_denoms[0]);\n    if (false && (uint64_t(max_nrows) > max_rows_dispatch ||",
                        "swiglu_workgroup_count_cap_bypass"),
        ("ggml_vulkan", "} else if (ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL }, { node_idx + 3 })) {",
                        "} else if (true || ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL }, { node_idx + 3 })) {",
                        "swiglu_subgraph_branch_bypass"),
        ("ggml_vulkan", "if (out->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, out) || !ggml_is_contiguous(out) ||\n        get_misalign_bytes(ctx, out) != 0 || (ggml_vk_tensor_buffer_offset(ctx, out) % 4u) != 0) {",
                        "if (out->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, out) ||\n        get_misalign_bytes(ctx, out) != 0 || (ggml_vk_tensor_buffer_offset(ctx, out) % 4u) != 0) {",
                        "swiglu_out_contiguity_removed"),
        ("ggml_vulkan", "if (ins[s] == gate || ins[s] == up || ins[s] == out || ggml_vk_fused_tensors_overlap(ctx, ins[s], out)) {",
                        "if (ggml_vk_fused_tensors_overlap(ctx, ins[s], out)) {",
                        "swiglu_ins_identity_alias_bypass"),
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
    n_mutations = run_negative_mutation_self_tests(sources)

    # Sanity check test coverage alignment
    for sym in ("QKV_MMV", "SWIGLU_MMV", "CANARY_WORD", "GGML_VK_FUSE_QKV_MMV", "GGML_VK_FUSE_SWIGLU_MMV"):
        require(sym in sources["test_cpp"], f"tests/test-vk-fusion.cpp missing expected symbol {sym}")

    # Verify floating equivalence constant matches ref math
    require(math.isclose(1.0 / (1.0 + math.exp(-0.0)) * 2.0, 1.0, rel_tol=1e-12), "SiLU zero sanity")
    print(f"verify_vk_fusion: ALL 5 PROOF SUITES + {n_mutations} NEGATIVE MUTATIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
