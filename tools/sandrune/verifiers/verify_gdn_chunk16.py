#!/usr/bin/env python3
"""Formal verification for Sandrune v0.7 Beat 4 Chunk-16 GATED_DELTA_NET prefill:
1. C++ AST-parsed -> Z3 equivalence proofs & >= 10 negative mutation self-tests for
   ggml_vk_gated_delta_net_cm_f16_shmem_size(8) == 47360, ggml_vk_load_shaders capability/
   subgroup/shmem/env guards, and ggml_vk_gated_delta_net dispatch & Turing SM-fill guard.
2. Z3 shared-memory bounds, disjointness, replay scratch isolation, and state store bijections.
3. Z3 C=16 tail safety, exact token coverage, and prefix-difference decay non-overflow proof.
4. Z3 Real equivalence of two-8x8 + 8x8 off-diag forward substitution vs 16x16 unit-lower solve.
5. Z3 IEEE-754 Float32/Float16 BitVec proof of SPLIT16 bitmask decomposition (|x| <= 65504).
6. Static shader hygiene & Vulkan binding-count verification + negative mutation self-tests.
7. Independent zero-Z3 barrier-uniformity & SMEM-reuse dual-path phase-ledger verifier
   grounded in facebookresearch/lean_kernel_verify (MIT) + 7 negative mutation self-tests.
"""

from __future__ import annotations

import ast as py_ast
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_batch3 import (  # noqa: E402
    _as_arith,
    _as_bool,
    _as_bool_any,
    clean_has_else_after,
    expect_runtime_error,
    extract_delimited,
    extract_stmt_until_semicolon,
    lower_cpp_ast_to_z3,
    parse_cpp_expr,
    require,
    skip_ws,
    strip_c_comments,
)

REPO = Path(__file__).resolve().parents[3]
SH_PATH = REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm_f16.comp"
VK_CPP_PATH = REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
GEN_CPP_PATH = REPO / "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp"


def _extract_defines(shader_src: str) -> dict[str, int]:
    """Evaluate integer #define constants from gated_delta_net_cm_f16.comp in order."""
    env: dict[str, int] = {}
    for line in shader_src.splitlines():
        m = re.match(r"^\s*#define\s+([A-Z0-9_]+)\s+(.+?)\s*$", line)
        if not m:
            continue
        name, raw = m.group(1), m.group(2).split("//")[0].strip()
        if not re.fullmatch(r"[A-Za-z0-9_+\-*/()\s]+", raw):
            continue
        idents = re.findall(r"\b[A-Za-z_]\w*\b", raw)
        if not any(ch.isdigit() for ch in raw) and not all(ident in env for ident in idents):
            continue
        if not all(ident in env for ident in idents):
            continue
        try:
            ast = parse_cpp_expr(raw)
        except RuntimeError:
            continue
        def eval_ast(node: tuple) -> int:
            tag = node[0]
            if tag == "int":
                return int(node[1])
            if tag == "var":
                v = node[1]
                require(v in env, f"Unknown constant {v} in #define {name}")
                return env[v]
            a = eval_ast(node[1])
            b = eval_ast(node[2])
            if tag == "+":
                return a + b
            if tag == "-":
                return a - b
            if tag == "*":
                return a * b
            if tag == "/":
                return a // b
            raise RuntimeError(f"Unsupported op {tag} in #define {name}")
        env[name] = eval_ast(ast)
    return env


def _ast_has_uint64_mul_cast(node: object) -> bool:
    """Verify explicit uint64_t(...) cast on factor 4 inside multiplication subtree."""
    if not isinstance(node, tuple):
        return False
    if node[0] == "*":
        lhs, rhs = node[1], node[2]
        if isinstance(lhs, tuple) and lhs[0] == "call" and lhs[1] == "uint64_t":
            return True
        if _ast_has_uint64_mul_cast(lhs) or _ast_has_uint64_mul_cast(rhs):
            return True
    return any(_ast_has_uint64_mul_cast(child) for child in node[1:])


def verify_cpp_guards(vk_cpp: str) -> None:
    """AST-parse C++ shmem formula, load guards, and dispatch predicates and check via Z3."""
    clean = strip_c_comments(vk_cpp)

    # 1a) Parse ggml_vk_gated_delta_net_cm_f16_shmem_size
    m_shm = re.search(
        r"static\s+uint32_t\s+ggml_vk_gated_delta_net_cm_f16_shmem_size\s*\(\s*uint32_t\s+nsub\s*\)\s*\{",
        clean,
    )
    require(m_shm is not None, "Missing ggml_vk_gated_delta_net_cm_f16_shmem_size")
    shm_body, _ = extract_delimited(clean, m_shm.end() - 1, "{", "}")
    shm_env_int: dict[str, object] = {
        "nsub": z3.Int("nsub"),
        "sizeof(ggml_fp16_t)": z3.IntVal(2),
        "sizeof(float)": z3.IntVal(4),
    }
    shm_body_norm = shm_body.replace("sizeof(ggml_fp16_t)", "SIZEOF_F16").replace("sizeof(float)", "SIZEOF_F32")
    shm_env_int["SIZEOF_F16"] = z3.IntVal(2)
    shm_env_int["SIZEOF_F32"] = z3.IntVal(4)

    ret_expr = None
    for stmt in [s.strip() for s in shm_body_norm.split(";") if s.strip()]:
        m_decl = re.match(r"const\s+uint32_t\s+([A-Za-z_]\w*)\s*=\s*(.+)$", stmt, re.S)
        if m_decl:
            vname, rhs = m_decl.group(1), m_decl.group(2)
            shm_env_int[vname] = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(rhs), shm_env_int, {}, use_int=True), True)
            continue
        m_ret = re.match(r"return\s+(.+)$", stmt, re.S)
        require(m_ret is not None, f"Unexpected statement in cm_f16_shmem_size: {stmt!r}")
        ret_expr = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(m_ret.group(1)), shm_env_int, {}, use_int=True), True)
    require(ret_expr is not None, "Missing return in ggml_vk_gated_delta_net_cm_f16_shmem_size")

    s_shm = z3.Solver()
    s_shm.add(shm_env_int["nsub"] == 8)
    s_shm.push()
    s_shm.add(z3.Or(ret_expr != 47360, ret_expr > 49152))
    require(s_shm.check() == z3.unsat, "Parsed cm_f16_shmem_size(8) != 47360 or exceeds 49152 B")
    s_shm.pop()

    # Cross-check exact formula symbolically for any nsub >= 1
    s_shm_gen = z3.Solver()
    nsub_i = shm_env_int["nsub"]
    s_shm_gen.add(nsub_i >= 1, nsub_i <= 16)
    expected_formula = (
        4 * 16 * 136 * 2
        + 2 * 32 * 136 * 2
        + nsub_i * 256 * 4
        + 16 * 32 * 4
        + 16 * 16 * 4
        + 2 * 16 * 16 * 2
        + 4 * 16 * 4
    )
    s_shm_gen.add(ret_expr != expected_formula)
    require(s_shm_gen.check() == z3.unsat, "Parsed cm_f16_shmem_size formula does not match shader allocations")

    # 1b) Parse ggml_vk_load_shaders cm_f16 gating block
    m_c16_env = re.search(r"const\s+char\s*\*\s*chunk16_env\s*=\s*getenv\s*\(\s*\"GGML_VK_DISABLE_GDN_CHUNK16\"\s*\)\s*;", clean)
    require(m_c16_env is not None, "Missing GGML_VK_DISABLE_GDN_CHUNK16 env lookup")
    after_env = clean[m_c16_env.end():]
    m_if_load = re.search(r"\bif\s*\(", after_env)
    require(m_if_load is not None, "Missing cm_f16 pipeline creation `if` in ggml_vk_load_shaders")
    outer_cond_str, outer_end = extract_delimited(after_env, m_if_load.end() - 1, "(", ")")
    outer_body, outer_body_end = extract_delimited(after_env, skip_ws(after_env, outer_end), "{", "}")
    require(not clean_has_else_after(after_env, outer_body_end), "Unexpected else on cm_f16 load block")

    # Parse nsub, sg, sg32_ok, inner if
    m_sg = re.search(r"\bconst\s+uint32_t\s+cm_f16_sg\s*=\s*([^;]+);", outer_body)
    m_sg_ok = re.search(r"\bconst\s+bool\s+sg32_ok\s*=\s*", outer_body)
    m_nsub = re.search(r"\bconst\s+uint32_t\s+cm_f16_nsub\s*=\s*([^;]+);", outer_body)
    m_inner_if = re.search(r"\bif\s*\(", outer_body)
    if m_sg is None or m_sg_ok is None or m_nsub is None or m_inner_if is None:
        raise RuntimeError("Missing cm_f16_sg / sg32_ok / cm_f16_nsub / inner if in ggml_vk_load_shaders")
    sg_ast = parse_cpp_expr(m_sg.group(1))
    require(sg_ast == ("int", 32), f"Expected cm_f16_sg = 32u, got {m_sg.group(1)!r}")
    nsub_ast = parse_cpp_expr(m_nsub.group(1))
    require(nsub_ast == ("int", 8), f"Expected cm_f16_nsub = 8u, got {m_nsub.group(1)!r}")
    sg32_rhs_str, _ = extract_stmt_until_semicolon(outer_body, m_sg_ok.end())
    sg32_ast = parse_cpp_expr(sg32_rhs_str)
    inner_cond_str, inner_end = extract_delimited(outer_body, m_inner_if.end() - 1, "(", ")")
    inner_body, _ = extract_delimited(outer_body, skip_ws(outer_body, inner_end), "{", "}")
    require("pipeline_gated_delta_net_cm_f16[0]" in inner_body and "pipeline_gated_delta_net_cm_f16[1]" in inner_body,
            "Inner cm_f16 load block missing pipeline creation for [0] and [1]")

    gdn_chunked = z3.Bool("gdn_chunked")
    gdn_chunk16 = z3.Bool("gdn_chunk16")
    has_bf16_cm = z3.Bool("has_bf16_cm")
    coopmat = z3.Bool("coopmat")
    coopmat_16_f32 = z3.Bool("coopmat_16_f32")
    fp16 = z3.Bool("fp16")
    sg_arith = z3.Bool("sg_arith")
    sg_shuffle = z3.Bool("sg_shuffle")
    sg_full = z3.Bool("sg_full")
    sg_ctrl = z3.Bool("sg_ctrl")
    sg_min = z3.BitVec("sg_min", 32)
    sg_max = z3.BitVec("sg_max", 32)
    sg_cur = z3.BitVec("sg_cur", 32)
    max_invoc = z3.BitVec("max_invoc", 32)
    gdn_shmem = z3.BitVec("gdn_shmem", 32)

    load_env: dict[str, object] = {
        "gdn_chunked": gdn_chunked,
        "gdn_chunk16": gdn_chunk16,
        "device->pipeline_gated_delta_net_cm[0]": has_bf16_cm,
        "device->coopmat_support": coopmat,
        "device->coopmat_support_16x16x16_f32acc": coopmat_16_f32,
        "device->fp16": fp16,
        "device->subgroup_arithmetic": sg_arith,
        "device->subgroup_shuffle": sg_shuffle,
        "device->subgroup_require_full_support": sg_full,
        "device->subgroup_size_control": sg_ctrl,
        "device->subgroup_min_size": sg_min,
        "device->subgroup_max_size": sg_max,
        "device->subgroup_size": sg_cur,
        "cm_f16_sg": z3.BitVecVal(32, 32),
        "cm_f16_nsub": z3.BitVecVal(8, 32),
        "chunk16_max_invoc": max_invoc,
        "gdn_shmem": gdn_shmem,
    }
    outer_norm = outer_cond_str.replace("device->pipeline_gated_delta_net_cm[0]", "HAS_BF16_CM")
    load_env["HAS_BF16_CM"] = has_bf16_cm
    load_funcs = {
        "ggml_vk_gated_delta_net_cm_f16_shmem_size": lambda n: z3.BitVecVal(39168, 32) + n * z3.BitVecVal(1024, 32),
    }

    s_load = z3.Solver()
    s_load.add(z3.Or(sg_min == 8, sg_min == 16, sg_min == 32), z3.Or(sg_max == 16, sg_max == 32, sg_max == 64))
    s_load.add(z3.Or(sg_cur == 16, sg_cur == 32, sg_cur == 64))
    s_load.add(z3.ULE(max_invoc, 2048), z3.ULE(gdn_shmem, 131072))

    p_outer = _as_bool(lower_cpp_ast_to_z3(parse_cpp_expr(outer_norm), load_env, load_funcs))
    p_sg32 = _as_bool(lower_cpp_ast_to_z3(sg32_ast, load_env, load_funcs))
    load_env["sg32_ok"] = p_sg32
    p_inner = _as_bool(lower_cpp_ast_to_z3(parse_cpp_expr(inner_cond_str), load_env, load_funcs))

    exp_outer = z3.And(
        gdn_chunked, gdn_chunk16, z3.Not(has_bf16_cm),
        coopmat, coopmat_16_f32, fp16, sg_arith, sg_shuffle, sg_full,
    )
    exp_sg32 = z3.If(sg_ctrl, z3.And(z3.ULE(sg_min, 32), z3.ULE(32, sg_max)), sg_cur == 32)
    exp_inner = z3.And(exp_sg32, z3.UGE(max_invoc, 256), z3.UGE(gdn_shmem, 47360))

    s_load.add(z3.Or(p_outer != exp_outer, p_sg32 != exp_sg32, p_inner != exp_inner))
    require(s_load.check() == z3.unsat, "Parsed ggml_vk_load_shaders cm_f16 guards differ from spec")

    # 1c) Parse ggml_vk_gated_delta_net dispatch & NVIDIA_TURING guard
    m_disp = re.search(r"void\s+ggml_vk_gated_delta_net\s*\([^)]*\)\s*\{", clean)
    require(m_disp is not None, "Missing ggml_vk_gated_delta_net function")
    disp_body, _ = extract_delimited(clean, m_disp.end() - 1, "{", "}")

    m_tur = re.search(r"\bconst\s+bool\s+turing_ok\s*=\s*", disp_body)
    m_uf16 = re.search(r"\bconst\s+bool\s+use_cm_f16\s*=\s*", disp_body)
    m_cmv = re.search(r"\bconst\s+uint32_t\s+cm_V\s*=\s*", disp_body)
    if m_tur is None or m_uf16 is None or m_cmv is None:
        raise RuntimeError("Missing turing_ok / use_cm_f16 / cm_V in ggml_vk_gated_delta_net")
    tur_rhs, _ = extract_stmt_until_semicolon(disp_body, m_tur.end())
    uf16_rhs, _ = extract_stmt_until_semicolon(disp_body, m_uf16.end())
    cmv_rhs, _ = extract_stmt_until_semicolon(disp_body, m_cmv.end())

    tur_ast = parse_cpp_expr(tur_rhs)
    require(_ast_has_uint64_mul_cast(tur_ast), "turing_ok must cast 4u to uint64_t before H * n_seqs multiply")

    # Verify declaration ordering: nsm precedes turing_ok which precedes use_cm_f16
    m_nsm_decl = re.search(r"\bconst\s+uint32_t\s+nsm\s*=", disp_body)
    require(m_nsm_decl is not None and m_nsm_decl.start() < m_tur.start() < m_uf16.start(),
            "nsm / turing_ok / use_cm_f16 declaration order invalid")

    arch = z3.Int("arch")
    ARCH_TURING = 75
    nsm_i, H_i, n_seqs_i = z3.Ints("nsm_i H_i n_seqs_i")
    ne_g0, S_k_i, S_v_i, ne_q0, K_i, n_tok_i, cm_min_i = z3.Ints("ne_g0 S_k_i S_v_i ne_q0 K_i n_tok_i cm_min_i")
    use_cm_b, cm_f16_b, keep_b, use_cm2_b, use_v128_b, use_v32_b = z3.Bools(
        "use_cm_b cm_f16_b keep_b use_cm2_b use_v128_b use_v32_b"
    )

    disp_norm_tur = tur_rhs
    disp_norm_uf16 = uf16_rhs.replace("src_g->ne[0]", "SRC_G_NE0").replace("dst->src[0]->ne[0]", "SRC_Q_NE0")
    disp_env: dict[str, object] = {
        "ctx->device->architecture": arch,
        "vk_device_architecture::NVIDIA_TURING": z3.IntVal(ARCH_TURING),
        "nsm": nsm_i,
        "H": H_i,
        "n_seqs": n_seqs_i,
        "use_cm": use_cm_b,
        "cm_f16": cm_f16_b,
        "SRC_G_NE0": ne_g0,
        "S_k": S_k_i,
        "S_v": S_v_i,
        "SRC_Q_NE0": ne_q0,
        "K": K_i,
        "n_tokens": n_tok_i,
        "cm_min_tokens": cm_min_i,
        "keep": keep_b,
        "use_cm2": use_cm2_b,
        "use_v128": use_v128_b,
        "use_v32": use_v32_b,
        "GGML_VK_GDN_CM2_V": z3.IntVal(64),
        "GGML_VK_GDN_CM_V": z3.IntVal(64),
    }
    disp_funcs = {"uint64_t": lambda x: x}

    p_tur = _as_bool_any(lower_cpp_ast_to_z3(parse_cpp_expr(disp_norm_tur), disp_env, disp_funcs, use_int=True))
    disp_env["turing_ok"] = p_tur
    p_uf16 = _as_bool_any(lower_cpp_ast_to_z3(parse_cpp_expr(disp_norm_uf16), disp_env, disp_funcs, use_int=True))
    disp_env["use_cm_f16"] = p_uf16
    p_cmv = _as_arith(lower_cpp_ast_to_z3(parse_cpp_expr(cmv_rhs), disp_env, disp_funcs, use_int=True), True)

    m_pipe = re.search(r"\bvk_pipeline\s+pipeline\s*=\s*", disp_body)
    require(m_pipe is not None, "Missing vk_pipeline pipeline assignment in ggml_vk_gated_delta_net")
    pipe_rhs, _ = extract_stmt_until_semicolon(disp_body, m_pipe.end())
    pipe_env = {
        **disp_env,
        "cm_v128": z3.IntVal(1),
        "cm_v32": z3.IntVal(2),
        "cm": z3.IntVal(3),
        "cm_f16": z3.IntVal(4),
    }
    pipe_ast = parse_cpp_expr(pipe_rhs.replace(
        "ggml_vk_op_get_pipeline(ctx, dst->src[0], dst->src[1], dst->src[2], dst, dst->op)",
        "SCALAR_PIPE",
    ))
    pipe_env["SCALAR_PIPE"] = z3.IntVal(5)
    p_pipe = _as_arith(lower_cpp_ast_to_z3(pipe_ast, pipe_env, disp_funcs, use_int=True), True)

    s_disp = z3.Solver()
    s_disp.add(nsm_i >= 0, H_i >= 1, n_seqs_i >= 1, n_tok_i >= 1, cm_min_i >= 64)
    s_disp.add(z3.Implies(use_cm2_b, use_cm_b), z3.Implies(use_v32_b, use_cm_b), z3.Implies(use_v128_b, use_cm_b))
    exp_tur = z3.Or(arch != ARCH_TURING, z3.And(nsm_i != 0, 4 * H_i * n_seqs_i <= nsm_i))
    exp_uf16 = z3.And(
        z3.Not(use_cm_b), cm_f16_b, exp_tur,
        ne_g0 == 1, S_k_i == 128, (S_v_i % 32) == 0, K_i == 1, n_tok_i >= cm_min_i, z3.Not(keep_b),
    )

    s_disp.push()
    s_disp.add(z3.Or(p_tur != exp_tur, p_uf16 != exp_uf16))
    require(s_disp.check() == z3.unsat, "Parsed ggml_vk_gated_delta_net turing_ok/use_cm_f16 differs from spec")
    s_disp.pop()

    s_disp.push()
    s_disp.add(p_uf16, z3.Or(use_cm2_b, use_cm_b))
    require(s_disp.check() == z3.unsat, "use_cm_f16 true when use_cm or use_cm2 active")
    s_disp.pop()

    s_disp.push()
    s_disp.add(p_uf16, z3.Not(use_cm2_b), p_cmv != 32)
    require(s_disp.check() == z3.unsat, "cm_V != 32 when use_cm_f16 active")
    s_disp.pop()

    s_disp.push()
    s_disp.add(p_uf16, z3.Not(use_v128_b), z3.Not(use_v32_b), z3.Not(use_cm_b), p_pipe != 4)
    require(s_disp.check() == z3.unsat, "pipeline did not select cm_f16 when use_cm_f16 active")
    s_disp.pop()

    # Check exact RTX 2060 Max-Q Turing behavior: H=4, n_seqs=1 on nsm=30 -> 16<=30 (enabled); H>=8/16/32 -> disabled
    s_disp.push()
    s_disp.add(arch == ARCH_TURING, nsm_i == 30, n_seqs_i == 1, H_i == 4, z3.Not(p_tur))
    require(s_disp.check() == z3.unsat, "turing_ok rejected H=4 on 30-SM Turing")
    s_disp.pop()
    s_disp.push()
    s_disp.add(arch == ARCH_TURING, nsm_i == 30, n_seqs_i == 1, H_i >= 8, p_tur)
    require(s_disp.check() == z3.unsat, "turing_ok allowed saturated H>=8 on 30-SM Turing")
    s_disp.pop()

    s_disp.push()
    s_disp.add(arch == ARCH_TURING, nsm_i == 30, n_seqs_i == 2, H_i == 16 * 3, n_tok_i == 2047)
    require(s_disp.check() == z3.sat, "2047-token regression shape has inconsistent assumptions")
    s_disp.add(z3.Or(p_uf16, p_pipe == 4))
    require(s_disp.check() == z3.unsat, "2047-token 48-head batch must not dispatch chunk-16 on 30-SM Turing")
    s_disp.pop()


def verify_shader_hygiene(sh_src: str, gen_src: str) -> None:
    """Verify shader layout constants, byte sum == 47360, SPIR-V generator entries, and portable extensions."""
    require(all(ord(ch) < 128 for ch in sh_src), "gated_delta_net_cm_f16.comp contains non-ASCII characters")
    sh_code = strip_c_comments(sh_src)
    for banned in ("GL_EXT_bfloat16", "GL_EXT_cooperative_matrix_maintenance1", "subgroupBroadcast", "LO_SCALE", "bfloat16_t"):
        require(banned not in sh_code, f"Disallowed identifier/extension present in cm_f16 shader: {banned}")

    defs = _extract_defines(sh_src)
    for key, val in (("C", 16), ("D", 128), ("TM", 16), ("TN", 16), ("KT", 16), ("V", 32), ("PAD", 8), ("LDP", 136), ("NSUB", 8), ("VT", 2), ("WGS", 256)):
        require(defs.get(key) == val, f"Expected #define {key} {val}, got {defs.get(key)}")

    # Extract SPLIT16 macro cleanly and verify IEEE-754 mask + precise arithmetic
    m_sp = re.search(r"#define\s+SPLIT16\b.*?(?=\n\s*\n|\n#define\s+PRODUCT)", sh_src, re.S)
    require(m_sp is not None, "Missing SPLIT16 macro")
    sp_txt = m_sp.group(0)
    for tok in ("0xFFFFE000u", "uintBitsToFloat", "floatBitsToUint", "precise"):
        require(tok in sp_txt, f"SPLIT16 missing required token: {tok}")

    require("layout(constant_id = 0) const uint SPEC_WGS = WGS;" in sh_src, "Missing SPEC_WGS spec constant")
    require("#ifdef GDN_REPLAY" in sh_src, "Missing GDN_REPLAY support")

    # glslang 14.0 (Ubuntu 24.04 shaderc 2023.8) drops MatrixUseB on the 2nd declarator of
    # comma-separated coopmat declarations, emitting invalid SPIR-V.
    for m_cm in re.finditer(r"(?:^|[;{}])\s*coopmat\s*<[^>]+>\s+([^;{}]+);", sh_code):
        depth = 0
        for ch in m_cm.group(1):
            if ch in "([<":
                depth += 1
            elif ch in ")]>":
                depth -= 1
            elif ch == "," and depth == 0:
                require(False, f"Multi-declarator coopmat triggers glslang 14 UseB bug: {m_cm.group(0).strip()!r}")

    # Verify shader shared declarations equal exact 47360 bytes
    sh_bytes = (
        (2 * defs["C"] * defs["LDP"] * 2)  # sh_kh, sh_kl
        + (2 * defs["C"] * defs["LDP"] * 2)  # sh_qh, sh_ql
        + (2 * defs["V"] * defs["LDP"] * 2)  # sh_sh, sh_sl
        + (defs["NSUB"] * 256 * 4)  # sh_stage_f32
        + (defs["C"] * defs["V"] * 4)  # sh_delta_f32
        + (defs["C"] * defs["C"] * 4)  # sh_lower
        + (2 * defs["C"] * defs["C"] * 2)  # sh_ph, sh_pl
        + (4 * defs["C"] * 4)  # sh_prefix, sh_ep, sh_beta, sh_carry
    )
    require(sh_bytes == 47360, f"Expected shader shmem bytes == 47360, got {sh_bytes}")

    # Verify vulkan-shaders-gen emits cm1 (and _rep) from gated_delta_net_cm_f16.comp without bf16
    require(
        re.search(
            r'string_to_spv\(\s*"gated_delta_net_f32_f16"\s*,\s*"gated_delta_net_cm_f16\.comp"\s*,\s*defines\s*,\s*true\s*,\s*true\s*,\s*false\s*,\s*false',
            gen_src,
        )
        is not None,
        "vulkan-shaders-gen missing gated_delta_net_f32_f16 coopmat1 entry without bf16",
    )
    require('defines["GDN_REPLAY"] = "1"' in gen_src and 'replay ? "_rep" : ""' in gen_src,
            "vulkan-shaders-gen missing GDN_REPLAY=1 / _rep variant for cm_f16")


def proof_1_cpp_asts_and_mutations() -> None:
    print("[1/7] C++ AST -> Z3 equivalence proofs & >= 10 negative mutation self-tests...")
    vk_cpp = VK_CPP_PATH.read_text(encoding="utf-8")
    verify_cpp_guards(vk_cpp)

    mutations: list[tuple[str, str, str]] = [
        ("changed LDP padding D + 8 -> D + 4 in shmem", "const uint32_t LDP = D + 8;", "const uint32_t LDP = D + 4;"),
        ("changed cm_f16_nsub = 8u -> 4u", "const uint32_t cm_f16_nsub = 8u;", "const uint32_t cm_f16_nsub = 4u;"),
        ("dropped coopmat_support_16x16x16_f32acc", "device->coopmat_support && device->coopmat_support_16x16x16_f32acc && device->fp16 &&",
         "device->coopmat_support && device->fp16 &&"),
        ("dropped subgroup_shuffle guard", "device->subgroup_arithmetic && device->subgroup_shuffle && device->subgroup_require_full_support",
         "device->subgroup_arithmetic && device->subgroup_require_full_support"),
        ("dropped gdn_shmem check", "gdn_shmem >= ggml_vk_gated_delta_net_cm_f16_shmem_size(cm_f16_nsub)", "true"),
        ("removed !use_cm exclusion in use_cm_f16", "const bool use_cm_f16 = !use_cm && cm_f16 && turing_ok &&",
         "const bool use_cm_f16 = cm_f16 && turing_ok &&"),
        ("dropped K == 1 check in use_cm_f16",
         "const bool use_cm_f16 = !use_cm && cm_f16 && turing_ok &&\n        src_g->ne[0] == 1 && S_k == 128 && (S_v % 32u == 0) && K == 1 && n_tokens >= cm_min_tokens",
         "const bool use_cm_f16 = !use_cm && cm_f16 && turing_ok &&\n        src_g->ne[0] == 1 && S_k == 128 && (S_v % 32u == 0) && n_tokens >= cm_min_tokens"),
        ("bypassed turing_ok via || true", "ctx->device->architecture != vk_device_architecture::NVIDIA_TURING) ||",
         "ctx->device->architecture != vk_device_architecture::NVIDIA_TURING || true) ||"),
        ("removed uint64_t cast in turing_ok", "uint64_t(4u) * H * n_seqs <= nsm", "4u * H * n_seqs <= nsm"),
        ("wrong cm_V when use_cm_f16 active", "use_cm_f16 ? 32u :", "use_cm_f16 ? 64u :"),
    ]
    for desc, old_s, new_s in mutations:
        require(vk_cpp.count(old_s) == 1, f"Expected unique match in ggml-vulkan.cpp for {desc}, found {vk_cpp.count(old_s)}")
        mut = vk_cpp.replace(old_s, new_s, 1)
        expect_runtime_error(lambda m=mut: verify_cpp_guards(m), desc)
    print(f"  [PASS] All shmem/load/dispatch AST checks & {len(mutations)}/{len(mutations)} C++ mutations caught.")


def proof_2_shmem_disjointness_and_bijections() -> None:
    print("[2/7] Z3 shared-memory bounds, disjointness & state store bijections...")
    C, D, TM, TN, V, LDP, NSUB = 16, 128, 16, 16, 32, 136, 8

    # 2a) sh_qh/sh_kh indexing bijection onto [0..15] x [0..127] with index < C * LDP
    s = z3.Solver()
    j1, j2 = z3.BitVec("j1", 32), z3.BitVec("j2", 32)
    s.add(z3.ULT(j1, C * D), z3.ULT(j2, C * D))
    tr1, d1 = z3.UDiv(j1, D), z3.URem(j1, D)
    tr2, d2 = z3.UDiv(j2, D), z3.URem(j2, D)
    pi1, pi2 = tr1 * LDP + d1, tr2 * LDP + d2
    s.push()
    s.add(z3.UGE(pi1, C * LDP))
    require(s.check() == z3.unsat, "sh_qh/sh_kh out-of-bounds")
    s.pop()
    s.push()
    s.add(pi1 == pi2, j1 != j2)
    require(s.check() == z3.unsat, "sh_qh/sh_kh aliasing collision")
    s.pop()

    # 2b) sh_sh/sh_sl mirror [D x V] COL-major bijection in Phases 1-2
    sg1, c1, i1 = z3.BitVec("sg1", 32), z3.BitVec("c1", 32), z3.BitVec("i1", 32)
    sg2, c2, i2 = z3.BitVec("sg2", 32), z3.BitVec("c2", 32), z3.BitVec("i2", 32)
    s.add(z3.ULT(sg1, NSUB), z3.ULT(c1, 2), z3.ULT(i1, 256))
    s.add(z3.ULT(sg2, NSUB), z3.ULT(c2, 2), z3.ULT(i2, 256))
    dst1 = (c1 * TN + z3.LShR(i1, 4)) * LDP + sg1 * TM + (i1 & 15)
    dst2 = (c2 * TN + z3.LShR(i2, 4)) * LDP + sg2 * TM + (i2 & 15)
    s.push()
    s.add(z3.UGE(dst1, V * LDP))
    require(s.check() == z3.unsat, "sh_sh mirror out-of-bounds")
    s.pop()
    s.push()
    s.add(dst1 == dst2, z3.Or(sg1 != sg2, c1 != c2, i1 != i2))
    require(s.check() == z3.unsat, "sh_sh mirror aliasing collision")
    s.pop()

    # 2c) Phase 4-5 sh_sh/sh_sl reuse: vc bijective on [0..31], U[0..511] disjoint U*carry[512..1023]
    sg, lid = z3.BitVec("sg", 32), z3.BitVec("lid", 32)
    r = z3.BitVec("r", 32)
    s.add(z3.ULT(sg, NSUB), z3.ULT(lid, 4), z3.ULT(r, C))
    vc = sg * 4 + lid
    oi = r * V + vc
    oi_c = C * V + oi
    s.push()
    s.add(z3.Or(z3.UGE(vc, V), z3.UGE(oi, 512), z3.ULT(oi_c, 512), z3.UGE(oi_c, V * LDP)))
    require(s.check() == z3.unsat, "Phase 4 sh_sh U / U*carry range invalid")
    s.pop()

    # 2d) replay() sh_lower [0..127] vs [128..159] and sh_delta_f32 [0..31] vs [256..511] disjoint
    k_tid, v_tid, dot_sg, dot_c, dot_lc = z3.BitVecs("k_tid v_tid dot_sg dot_c dot_lc", 32)
    s.add(z3.ULT(k_tid, D), z3.ULT(v_tid, V), z3.ULT(dot_sg, NSUB), z3.ULT(dot_c, 2), z3.ULT(dot_lc, TN))
    rep_dot_idx = 256 + (dot_c * 8 + dot_sg) * TN + dot_lc
    s.push()
    s.add(z3.Or(
        z3.UGE(128 + v_tid, 256),
        k_tid == 128 + v_tid,
        z3.ULT(rep_dot_idx, 256),
        z3.UGE(rep_dot_idx, C * V),
        v_tid == rep_dot_idx,
    ))
    require(s.check() == z3.unsat, "replay() sh_lower or sh_delta_f32 ranges overlap or OOB")
    s.pop()

    # 2e) Final state row/col bijection onto [0..127] x [0..31]
    hr1, m1, lc1 = z3.BitVec("hr1", 32), z3.BitVec("m1", 32), z3.BitVec("lc1", 32)
    hr2, m2, lc2 = z3.BitVec("hr2", 32), z3.BitVec("m2", 32), z3.BitVec("lc2", 32)
    s.add(z3.ULT(hr1, 2), z3.ULT(m1, 8), z3.ULT(lc1, TN), z3.ULT(hr2, 2), z3.ULT(m2, 8), z3.ULT(lc2, TN))
    row1 = sg1 * TM + hr1 * 8 + m1
    row2 = sg2 * TM + hr2 * 8 + m2
    col1 = c1 * TN + lc1
    col2 = c2 * TN + lc2
    s.push()
    s.add(z3.Or(
        z3.UGE(row1, D),
        z3.UGE(col1, V),
        z3.And(row1 == row2, col1 == col2, z3.Or(sg1 != sg2, hr1 != hr2, m1 != m2, c1 != c2, lc1 != lc2)),
    ))
    require(s.check() == z3.unsat, "Final state store is not an exact bijection onto [D x V]")
    s.pop()
    print("  [PASS] All shared-memory regions disjoint & in bounds; state store bijective.")


def proof_3_tail_and_prefix_decay() -> None:
    print("[3/7] Z3 C=16 tail safety, exact coverage & prefix-difference non-overflow proof...")
    C = 16
    s = z3.Solver()
    n_tokens, t0, t_any = z3.BitVecs("n_tokens t0 t_any", 32)
    s.add(z3.UGE(n_tokens, 1), z3.ULE(n_tokens, 65536))
    s.add(z3.ULT(t0, n_tokens), z3.URem(t0, C) == 0)
    valid = z3.If(n_tokens - t0 < C, n_tokens - t0, z3.BitVecVal(C, 32))

    s.push()
    s.add(z3.Or(z3.ULT(valid, 1), z3.UGT(valid, C), z3.UGE(valid - 1, C)))
    require(s.check() == z3.unsat, "C=16 valid bounds violated")
    s.pop()

    s.push()
    s.add(z3.ULT(t_any, n_tokens))
    t0_cov = (z3.LShR(t_any, 4)) << 4
    tr_cov = t_any & 15
    valid_cov = z3.If(n_tokens - t0_cov < C, n_tokens - t0_cov, z3.BitVecVal(C, 32))
    s.add(z3.Or(z3.UGE(t0_cov, n_tokens), z3.UGE(tr_cov, valid_cov), t0_cov + tr_cov != t_any))
    require(s.check() == z3.unsat, "C=16 token coverage hole")
    s.pop()

    # Prefix-difference G_r - G_c <= 0 for all g_t <= 0 and c <= r < valid
    sr = z3.Solver()
    g = [z3.Real(f"g_{i}") for i in range(C)]
    v_len = z3.Int("v_len")
    sr.add(v_len >= 1, v_len <= C)
    for gi in g:
        sr.add(gi <= 0)
    pref = []
    acc = z3.RealVal(0)
    for gi in g:
        acc = acc + gi
        pref.append(acc)
    bad = []
    for r in range(C):
        for c in range(r + 1):
            bad.append(z3.And(r < v_len, pref[r] - pref[c] > 0))
        for vl in range(1, C + 1):
            if r < vl:
                bad.append(z3.And(v_len == vl, pref[vl - 1] - pref[r] > 0))
    sr.add(z3.Or(*bad))
    require(sr.check() == z3.unsat, "Prefix-difference exponent can exceed 0 under g <= 0")
    print("  [PASS] C=16 tail bounds, token coverage & prefix-difference <= 0 proven.")


def proof_4_triangular_block_equivalence() -> None:
    print("[4/7] Z3 Real equivalence of two-8x8 + 8x8 off-diag forward substitution...")
    C = 16
    s = z3.Solver()
    L = [[z3.Real(f"L_{r}_{c}") if c < r else z3.RealVal(0) for c in range(C)] for r in range(C)]
    rhs = [z3.Real(f"b_{r}") for r in range(C)]

    # Standard 16x16 forward substitution
    u_ref = []
    for r in range(C):
        val = rhs[r]
        for c in range(r):
            val = val - L[r][c] * u_ref[c]
        u_ref.append(val)

    # Verify u_ref satisfies (I + L) * u_ref == rhs
    for r in range(C):
        lhs_r = u_ref[r]
        for c in range(r):
            lhs_r = lhs_r + L[r][c] * u_ref[c]
        s.push()
        s.add(lhs_r != rhs[r])
        require(s.check() == z3.unsat, f"u_ref failed forward equation at row {r}")
        s.pop()

    # Exact Phase 4 loops from gated_delta_net_cm_f16.comp
    u_blk = [rhs[r] for r in range(C)]
    for r in range(1, 8):
        acc = u_blk[r]
        for sc in range(r):
            acc = acc - L[r][sc] * u_blk[sc]
        u_blk[r] = acc
    for r in range(8, 16):
        acc = u_blk[r]
        for sc in range(8):
            acc = acc - L[r][sc] * u_blk[sc]
        u_blk[r] = acc
    for r in range(9, 16):
        acc = u_blk[r]
        for sc in range(8, r):
            acc = acc - L[r][sc] * u_blk[sc]
        u_blk[r] = acc

    s.add(z3.Or(*[u_blk[r] != u_ref[r] for r in range(C)]))
    require(s.check() == z3.unsat, "Block 8x8+8x8+8x8 forward substitution differs from full 16x16 solve")
    print("  [PASS] Block 8x8 + 8x8 + 8x8 forward substitution algebraically identical to 16x16 solve.")


def proof_5_split16_ieee754() -> None:
    print("[5/7] Z3 BitVec + IEEE-754 Float32/Float16 proof of SPLIT16 bitmask decomposition...")
    s = z3.Solver()
    x_bv = z3.BitVec("x", 32)
    x_fp = z3.fpBVToFP(x_bv, z3.Float32())
    rne = z3.RNE()
    f65504 = z3.FPVal(65504.0, z3.Float32())
    fthresh = z3.FPVal(6.103515625e-5, z3.Float32())
    abs_x = z3.fpAbs(x_fp)
    s.add(z3.Not(z3.fpIsNaN(x_fp)), z3.Not(z3.fpIsInf(x_fp)), z3.fpLEQ(abs_x, f65504))

    hf_bv = x_bv & z3.BitVecVal(0xFFFFE000, 32)
    hf_fp = z3.If(z3.fpGEQ(abs_x, fthresh), z3.fpBVToFP(hf_bv, z3.Float32()), z3.FPVal(0.0, z3.Float32()))
    rem_fp = z3.fpSub(rne, x_fp, hf_fp)
    h_f16 = z3.fpFPToFP(rne, hf_fp, z3.Float16())
    h_back = z3.fpFPToFP(rne, h_f16, z3.Float32())
    l_f16 = z3.fpFPToFP(rne, rem_fp, z3.Float16())

    s.add(z3.Or(
        z3.fpIsNaN(h_f16),
        z3.fpIsInf(h_f16),
        z3.Not(z3.fpEQ(h_back, hf_fp)),
        z3.fpIsNaN(l_f16),
        z3.fpIsInf(l_f16),
        z3.fpGT(z3.fpAbs(rem_fp), z3.FPVal(32.0, z3.Float32())),
    ))
    require(s.check() == z3.unsat, "SPLIT16 IEEE-754 safety/exactness violated")
    print("  [PASS] SPLIT16 proven exact-FP16 & overflow-free over all finite FP32 |x| <= 65504.")


def _eval_int_const_ast(expr: str, env: dict[str, int]) -> int:
    """Safely evaluate integer constant expression over #define symbols without Z3."""
    tree = py_ast.parse(expr.strip(), mode="eval")

    def _ev(node: py_ast.AST) -> int:
        if isinstance(node, py_ast.Expression):
            return _ev(node.body)
        if isinstance(node, py_ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, py_ast.Name):
            require(node.id in env, f"Unknown shared-array constant {node.id!r}")
            return env[node.id]
        if isinstance(node, py_ast.BinOp):
            lhs, rhs = _ev(node.left), _ev(node.right)
            if isinstance(node.op, py_ast.Add):
                return lhs + rhs
            if isinstance(node.op, py_ast.Sub):
                return lhs - rhs
            if isinstance(node.op, py_ast.Mult):
                return lhs * rhs
            if isinstance(node.op, py_ast.FloorDiv) or isinstance(node.op, py_ast.Div):
                require(rhs != 0, f"Division by zero in shared-array expr {expr!r}")
                return lhs // rhs
        raise RuntimeError(f"Unsupported AST in shared-array size {expr!r}")

    return _ev(tree)


def _preprocess_gdn_replay(shader_src: str, replay_enabled: bool) -> str:
    """Resolve #ifdef GDN_REPLAY blocks while preserving line count."""
    out: list[str] = []
    stack: list[tuple[bool, bool]] = []
    for line in shader_src.splitlines():
        stripped = line.strip()
        if re.match(r"^#ifdef\s+GDN_REPLAY\b", stripped):
            parent = all(p and b for p, b in stack)
            stack.append((parent, replay_enabled))
            out.append("")
        elif re.match(r"^#else\b", stripped) and stack:
            parent, cur = stack[-1]
            stack[-1] = (parent, not cur)
            out.append("")
        elif re.match(r"^#endif\b", stripped) and stack:
            stack.pop()
            out.append("")
        else:
            active = all(p and b for p, b in stack)
            out.append(line if active else "")
    require(not stack, "Unclosed #ifdef GDN_REPLAY block in shader")
    return "\n".join(out)


def _parse_shared_regions(clean_src: str, defs: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Parse GLSL `shared` declarations into {name: (elem_bytes, total_bytes)}."""
    regions: dict[str, tuple[int, int]] = {}
    for m in re.finditer(r"\bshared\s+(float16_t|float)\s+([^;]+);", clean_src):
        eb = 2 if m.group(1) == "float16_t" else 4
        for decl in m.group(2).split(","):
            dm = re.match(r"^\s*([A-Za-z_]\w*)\s*\[([^\]]+)\]\s*$", decl.strip())
            require(dm is not None, f"Unparseable shared declaration: {decl!r}")
            name = dm.group(1)
            cnt = _eval_int_const_ast(dm.group(2), defs)
            require(cnt > 0, f"Non-positive shared array size for {name}")
            regions[name] = (eb, eb * cnt)
    return regions


_WG_DIV_IDS = frozenset({
    "sg",
    "lid",
    "tid",
    "tr",
    "valid",
    "c_o",
    "lc",
    "half_r",
    "is_pmat",
    "gl_SubgroupID",
    "gl_SubgroupInvocationID",
    "gl_LocalInvocationID",
})
_LANE_DIV_IDS = frozenset({
    "lid",
    "tid",
    "tr",
    "valid",
    "lc",
    "half_r",
    "gl_SubgroupInvocationID",
    "gl_LocalInvocationID",
})


def _extract_semi_balanced(src: str, start: int) -> tuple[str, int]:
    """Extract statement text from `start` up to matching top-level semicolon."""
    n = len(src)
    pos = start
    depth_p = 0
    depth_b = 0
    while pos < n:
        ch = src[pos]
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
        elif ch == ";" and depth_p == 0 and depth_b == 0:
            return src[start:pos], pos + 1
        pos += 1
    raise RuntimeError(f"Missing terminating semicolon near offset {start}")


def _split_top_level_commas(text: str) -> list[str]:
    """Split macro/call argument string on top-level commas."""
    parts: list[str] = []
    cur: list[str] = []
    dp = 0
    db = 0
    for ch in text:
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]":
            db -= 1
        elif ch == "," and dp == 0 and db == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def _cond_identifiers(cond: str) -> set[str]:
    """Extract identifier tokens (excluding numeric literals) from a GLSL condition."""
    return set(re.findall(r"\b[A-Za-z_]\w*\b", cond))


def _restrict_sgs(cond: str, parent_sgs: frozenset[int]) -> tuple[frozenset[int], bool]:
    """Evaluate subgroup-only condition over sg in 0..7 when possible."""
    ids = _cond_identifiers(cond)
    if re.fullmatch(r"\s*tid\s*<\s*V\s*", cond):
        return (parent_sgs & frozenset({0})), True
    if re.fullmatch(r"\s*tid\s*<\s*D\s*", cond):
        return (parent_sgs & frozenset({0, 1, 2, 3})), True
    if ids <= {"sg"}:
        py_cond = re.sub(r"\b(\d+)u\b", r"\1", cond)
        py_cond = py_cond.replace("&&", " and ").replace("||", " or ")
        try:
            tree = py_ast.parse(py_cond, mode="eval")
        except SyntaxError:
            return parent_sgs, False

        def _eval_sg(node: py_ast.AST, sg_val: int) -> object:
            if isinstance(node, py_ast.Expression):
                return _eval_sg(node.body, sg_val)
            if isinstance(node, py_ast.Constant):
                return node.value
            if isinstance(node, py_ast.Name):
                return sg_val
            if isinstance(node, py_ast.BoolOp):
                vals = [_eval_sg(v, sg_val) for v in node.values]
                return all(vals) if isinstance(node.op, py_ast.And) else any(vals)
            if isinstance(node, py_ast.UnaryOp) and isinstance(node.op, py_ast.Not):
                return not bool(_eval_sg(node.operand, sg_val))
            if isinstance(node, py_ast.Compare):
                left = _eval_sg(node.left, sg_val)
                for op, comp in zip(node.ops, node.comparators):
                    right = _eval_sg(comp, sg_val)
                    if isinstance(op, py_ast.Eq):
                        ok = left == right
                    elif isinstance(op, py_ast.NotEq):
                        ok = left != right
                    elif isinstance(op, py_ast.Lt):
                        ok = left < right
                    elif isinstance(op, py_ast.LtE):
                        ok = left <= right
                    elif isinstance(op, py_ast.Gt):
                        ok = left > right
                    elif isinstance(op, py_ast.GtE):
                        ok = left >= right
                    else:
                        raise ValueError("unsupported compare")
                    if not ok:
                        return False
                    left = right
                return True
            raise ValueError("unsupported expr")

        try:
            matched = frozenset(s for s in parent_sgs if _eval_sg(tree, s))
            return matched, True
        except ValueError:
            return parent_sgs, False
    return parent_sgs, False


@dataclass(frozen=True)
class _ParsedMemOp:
    section: str
    phase: int
    sg_step: int
    sgs: frozenset[int]
    arr: str
    op: str
    sg_slice: bool
    is_cm: bool
    stmt_id: int
    idx_tag: str


@dataclass(frozen=True)
class _SmemLedgerEvent:
    section: str
    phase: int
    sg_step: int
    seq_order: int
    sg: int
    tid: int
    region: str
    byte_offset: int
    access_bytes: int
    op: str
    is_cm: bool
    source_tag: str


def _scan_expr_array_reads(
    expr: str,
    regions: dict[str, tuple[int, int]],
    sg_slice_vars: set[str],
    out: list[tuple[str, str, bool, bool, str]],
) -> None:
    """Collect shared-array read references `arr[idx]` from an expression."""
    idx = 0
    n = len(expr)
    while idx < n:
        m = re.search(r"\b([A-Za-z_]\w*)\s*\[", expr[idx:])
        if m is None:
            break
        name = m.group(1)
        b_pos = idx + m.end() - 1
        sub_txt, next_pos = extract_delimited(expr, b_pos, "[", "]")
        if name in regions:
            compact = re.sub(r"\s+", "", sub_txt)
            is_slice = ("sg*256u" in compact) or any(
                re.search(rf"\b{re.escape(v)}\b", sub_txt) is not None for v in sg_slice_vars
            )
            tag = "bare"
            if name == "sh_delta_f32" and ("256u+" in compact or "256+" in compact):
                tag = "hi256"
            elif name == "sh_lower" and compact.startswith("D+"):
                tag = "hiD"
            elif name in ("sh_sh", "sh_sl") and compact.startswith("C*V+"):
                tag = "hiCV"
            out.append((name, "R", is_slice, False, tag))
        _scan_expr_array_reads(sub_txt, regions, sg_slice_vars, out)
        idx = next_pos


def _extract_stmt_mem_ops(
    stmt: str,
    regions: dict[str, tuple[int, int]],
    sg_slice_vars: set[str],
) -> list[tuple[str, str, bool, bool, str]]:
    """Extract (arr, op='R'|'W', sg_slice, is_cm, idx_tag) from one GLSL statement."""
    s = stmt.strip()
    if not s:
        return []
    ops: list[tuple[str, str, bool, bool, str]] = []

    m_var = re.match(r"^(?:const\s+)?uint\s+([A-Za-z_]\w*)\s*=\s*(.+)$", s, re.S)
    if m_var is not None:
        vname, rhs = m_var.group(1), m_var.group(2)
        compact_rhs = re.sub(r"\s+", "", rhs)
        if "sg*256u" in compact_rhs:
            sg_slice_vars.add(vname)
        _scan_expr_array_reads(rhs, regions, sg_slice_vars, ops)
        return ops

    m_split = re.match(r"^SPLIT16\s*\(", s)
    if m_split is not None:
        inner, _ = extract_delimited(s, m_split.end() - 1, "(", ")")
        args = _split_top_level_commas(inner)
        require(len(args) == 3, f"Expected 3 SPLIT16 args, got {len(args)}: {s!r}")
        _scan_expr_array_reads(args[0], regions, sg_slice_vars, ops)
        for dst_arg in (args[1], args[2]):
            m_dst = re.match(r"^([A-Za-z_]\w*)\s*\[", dst_arg)
            if m_dst is not None and m_dst.group(1) in regions:
                d_sub, _ = extract_delimited(dst_arg, m_dst.end() - 1, "[", "]")
                compact = re.sub(r"\s+", "", d_sub)
                tag = "hiCV" if compact.startswith("C*V+") else "bare"
                ops.append((m_dst.group(1), "W", False, False, tag))
                _scan_expr_array_reads(d_sub, regions, sg_slice_vars, ops)
            else:
                _scan_expr_array_reads(dst_arg, regions, sg_slice_vars, ops)
        return ops

    m_cm = re.match(r"^(coopMatStore|coopMatLoad)\s*\(", s)
    if m_cm is not None:
        inner, _ = extract_delimited(s, m_cm.end() - 1, "(", ")")
        args = _split_top_level_commas(inner)
        require(len(args) >= 3, f"Expected >= 3 coopMat args: {s!r}")
        arr_name = args[1].strip()
        if arr_name in regions:
            compact_off = re.sub(r"\s+", "", args[2])
            is_slice = "sg*256u" in compact_off
            op_ch = "W" if m_cm.group(1) == "coopMatStore" else "R"
            tag = "hiCV" if compact_off.startswith("C*V+") else "bare"
            ops.append((arr_name, op_ch, is_slice, True, tag))
        _scan_expr_array_reads(args[2], regions, sg_slice_vars, ops)
        return ops

    m_assign = re.match(r"^(.+?)\s*([+\-*/&|^]?=)(?!=)\s*(.+)$", s, re.S)
    if m_assign is not None:
        lhs, assign_op, rhs = m_assign.group(1).strip(), m_assign.group(2), m_assign.group(3)
        m_arr = re.match(r"^([A-Za-z_]\w*)\s*\[", lhs)
        if m_arr is not None and m_arr.group(1) in regions:
            arr_name = m_arr.group(1)
            l_sub, _ = extract_delimited(lhs, m_arr.end() - 1, "[", "]")
            compact = re.sub(r"\s+", "", l_sub)
            is_slice = ("sg*256u" in compact) or any(
                re.search(rf"\b{re.escape(v)}\b", l_sub) is not None for v in sg_slice_vars
            )
            tag = "bare"
            if arr_name == "sh_lower" and compact.startswith("D+"):
                tag = "hiD"
            elif arr_name == "sh_delta_f32" and ("256u+" in compact or "256+" in compact):
                tag = "hi256"
            if assign_op != "=":
                ops.append((arr_name, "R", is_slice, False, tag))
            ops.append((arr_name, "W", is_slice, False, tag))
            _scan_expr_array_reads(l_sub, regions, sg_slice_vars, ops)
            _scan_expr_array_reads(rhs, regions, sg_slice_vars, ops)
            return ops

    _scan_expr_array_reads(s, regions, sg_slice_vars, ops)
    return ops


def _parse_section_barriers_and_ops(
    section_name: str,
    body: str,
    regions: dict[str, tuple[int, int]],
) -> tuple[int, int, list[_ParsedMemOp]]:
    """Parse GLSL control flow to verify barrier uniformity and extract per-phase SMEM accesses."""
    state = {"phase": 0, "sg_step": 0, "wg_bars": 0, "sg_bars": 0, "stmt_id": 0}
    parsed_ops: list[_ParsedMemOp] = []

    def _walk(
        code: str,
        wg_div: bool,
        lane_div: bool,
        sgs: frozenset[int],
        slice_vars: set[str],
    ) -> None:
        pos = 0
        n = len(code)
        rem_sgs: frozenset[int] | None = None
        last_if_wg = False
        last_if_lane = False
        local_vars = set(slice_vars)

        while pos < n:
            pos = skip_ws(code, pos)
            if pos >= n:
                break
            if code[pos] == "#":
                nl = code.find("\n", pos)
                pos = n if nl < 0 else nl + 1
                continue
            if code.startswith("[[", pos):
                end_attr = code.find("]]", pos + 2)
                require(end_attr >= 0, "Unclosed GLSL attribute [[...]]")
                pos = end_attr + 2
                continue
            if code[pos] == "{":
                rem_sgs = None
                inner, next_pos = extract_delimited(code, pos, "{", "}")
                _walk(inner, wg_div, lane_div, sgs, set(local_vars))
                pos = next_pos
                continue

            m_if = re.match(r"if\s*\(", code[pos:])
            if m_if is not None:
                cond, p_end = extract_delimited(code, pos + m_if.end() - 1, "(", ")")
                cond_ids = _cond_identifiers(cond)
                c_wg = bool(cond_ids & _WG_DIV_IDS)
                c_lane = bool(cond_ids & _LANE_DIV_IDS)
                sub_sgs, sg_known = _restrict_sgs(cond, sgs)
                next_pos = skip_ws(code, p_end)
                if next_pos < n and code[next_pos] == "{":
                    inner, end_pos = extract_delimited(code, next_pos, "{", "}")
                    _walk(inner, wg_div or c_wg, lane_div or c_lane, sub_sgs, set(local_vars))
                else:
                    stmt, end_pos = _extract_semi_balanced(code, next_pos)
                    _walk(stmt + ";", wg_div or c_wg, lane_div or c_lane, sub_sgs, set(local_vars))
                rem_sgs = (sgs - sub_sgs) if sg_known else sgs
                last_if_wg = c_wg
                last_if_lane = c_lane
                pos = end_pos
                continue

            m_else = re.match(r"else\b", code[pos:])
            if m_else is not None:
                require(rem_sgs is not None, "Unexpected else without preceding if")
                e_wg = wg_div or last_if_wg
                e_lane = lane_div or last_if_lane
                after_else = skip_ws(code, pos + m_else.end())
                m_elif = re.match(r"if\s*\(", code[after_else:])
                if m_elif is not None:
                    cond, p_end = extract_delimited(code, after_else + m_elif.end() - 1, "(", ")")
                    cond_ids = _cond_identifiers(cond)
                    c_wg = bool(cond_ids & _WG_DIV_IDS)
                    c_lane = bool(cond_ids & _LANE_DIV_IDS)
                    sub_sgs, sg_known = _restrict_sgs(cond, rem_sgs)
                    next_pos = skip_ws(code, p_end)
                    if next_pos < n and code[next_pos] == "{":
                        inner, end_pos = extract_delimited(code, next_pos, "{", "}")
                        _walk(inner, wg_div or c_wg, lane_div or c_lane, sub_sgs, set(local_vars))
                    else:
                        stmt, end_pos = _extract_semi_balanced(code, next_pos)
                        _walk(stmt + ";", wg_div or c_wg, lane_div or c_lane, sub_sgs, set(local_vars))
                    rem_sgs = (rem_sgs - sub_sgs) if sg_known else rem_sgs
                    last_if_wg = last_if_wg or c_wg
                    last_if_lane = last_if_lane or c_lane
                    pos = end_pos
                else:
                    if after_else < n and code[after_else] == "{":
                        inner, end_pos = extract_delimited(code, after_else, "{", "}")
                        _walk(inner, e_wg, e_lane, rem_sgs, set(local_vars))
                    else:
                        stmt, end_pos = _extract_semi_balanced(code, after_else)
                        _walk(stmt + ";", e_wg, e_lane, rem_sgs, set(local_vars))
                    rem_sgs = None
                    pos = end_pos
                continue

            rem_sgs = None
            m_for = re.match(r"for\s*\(", code[pos:])
            if m_for is not None:
                hdr, p_end = extract_delimited(code, pos + m_for.end() - 1, "(", ")")
                hdr_ids = _cond_identifiers(hdr)
                f_wg = wg_div or bool(hdr_ids & _WG_DIV_IDS)
                f_lane = lane_div or bool(hdr_ids & _LANE_DIV_IDS)
                state["stmt_id"] += 1
                sid = state["stmt_id"]
                for arr, op_ch, is_slice, is_cm, tag in _extract_stmt_mem_ops(hdr, regions, local_vars):
                    parsed_ops.append(_ParsedMemOp(section_name, state["phase"], state["sg_step"], sgs, arr, op_ch, is_slice, is_cm, sid, tag))
                next_pos = skip_ws(code, p_end)
                require(next_pos < n and code[next_pos] == "{", f"Expected braced for-loop in {section_name}")
                inner, end_pos = extract_delimited(code, next_pos, "{", "}")
                is_vt_loop = re.match(r"^\s*uint\s+c\s*=\s*0u?\s*;\s*c\s*<\s*VT\s*;\s*\+\+c\s*$", hdr.strip()) is not None
                vt_op_start = len(parsed_ops)
                _walk(inner, f_wg, f_lane, sgs, set(local_vars))
                if is_vt_loop:
                    stage_ops = [op for op in parsed_ops[vt_op_start:] if op.arr == "sh_stage_f32"]
                    if stage_ops:
                        first_w = any(op.op == "W" for op in stage_ops)
                        last_op = stage_ops[-1]
                        if first_w:
                            require(
                                last_op.sg_step < state["sg_step"],
                                f"Missing loop-closing sg_shmem_barrier() in for(c<VT) loop of {section_name}",
                            )
                pos = end_pos
                continue

            stmt, next_pos = _extract_semi_balanced(code, pos)
            s_clean = stmt.strip()
            pos = next_pos
            if not s_clean:
                continue
            if re.fullmatch(r"barrier\s*\(\s*\)", s_clean):
                require(not wg_div, f"Workgroup-divergent barrier() in {section_name} (active sgs={sorted(sgs)})")
                state["wg_bars"] += 1
                state["phase"] += 1
                state["sg_step"] += 1
                continue
            if re.fullmatch(r"sg_shmem_barrier\s*\(\s*\)", s_clean):
                require(not lane_div, f"Lane-divergent sg_shmem_barrier() in {section_name}")
                state["sg_bars"] += 1
                state["sg_step"] += 1
                continue

            state["stmt_id"] += 1
            sid = state["stmt_id"]
            for arr, op_ch, is_slice, is_cm, tag in _extract_stmt_mem_ops(s_clean, regions, local_vars):
                parsed_ops.append(_ParsedMemOp(section_name, state["phase"], state["sg_step"], sgs, arr, op_ch, is_slice, is_cm, sid, tag))

    _walk(body, False, False, frozenset(range(8)), set())

    if section_name in ("replay_loop", "chunk_loop"):
        tail_ops = [op for op in parsed_ops if op.phase == state["wg_bars"]]
        require(not tail_ops, f"Loop-carried SMEM hazard: {section_name} has {len(tail_ops)} SMEM access(es) after final barrier()")

    by_phase_arr: dict[tuple[int, str], list[_ParsedMemOp]] = {}
    for op in parsed_ops:
        by_phase_arr.setdefault((op.phase, op.arr), []).append(op)
    for (ph, arr), ops_list in by_phase_arr.items():
        if not any(o.op == "W" for o in ops_list):
            continue
        for i in range(len(ops_list)):
            for j in range(i + 1, len(ops_list)):
                a, b = ops_list[i], ops_list[j]
                if a.stmt_id == b.stmt_id:
                    continue
                if a.op == "R" and b.op == "R":
                    continue
                if a.sg_slice and b.sg_slice:
                    if a.sgs.isdisjoint(b.sgs):
                        continue
                    if a.is_cm != b.is_cm or a.is_cm:
                        require(
                            a.sg_step != b.sg_step,
                            f"Missing sg_shmem_barrier() in {section_name} phase {ph} on {arr}",
                        )
                        continue
                    require(
                        a.sg_step != b.sg_step,
                        f"Same-sg_step hazard in {section_name} phase {ph} on {arr}",
                    )
                    continue
                if a.idx_tag != b.idx_tag:
                    continue
                raise RuntimeError(
                    f"Same-phase shared-memory hazard in {section_name} phase {ph} on {arr}: "
                    f"{a.op}({sorted(a.sgs)}) vs {b.op}({sorted(b.sgs)})"
                )

    return state["wg_bars"], state["sg_bars"], parsed_ops


def _build_gdn_cm_concrete_ledger(
    defs: dict[str, int],
    phase_map: dict[tuple[str, int], int],
    include_replay: bool,
) -> list[_SmemLedgerEvent]:
    """Build exact 256-thread / 8-subgroup byte-level SMEM event ledger anchored to parsed phases."""
    C, D, TM, TN, V, LDP, NSUB = (
        defs["C"], defs["D"], defs["TM"], defs["TN"], defs["V"], defs["LDP"], defs["NSUB"]
    )
    WGS = defs["WGS"]
    VT = V // TN
    K_SLICES = D // TM
    events: list[_SmemLedgerEvent] = []
    seq = 0

    def emit(sec: str, parsed_ph: int, sg_step: int, sg: int, tid: int, reg: str, off: int, nb: int, op: str, is_cm: bool, tag: str) -> None:
        nonlocal seq
        seq += 1
        events.append(_SmemLedgerEvent(sec, phase_map[(sec, parsed_ph)], sg_step, seq, sg, tid, reg, off, nb, op, is_cm, tag))

    if include_replay:
        for tid in range(WGS):
            sg = tid // 32
            if tid < D:
                emit("replay_loop", 0, 0, sg, tid, "sh_lower", tid * 4, 4, "W", False, "r0_pk")
            if tid < V:
                emit("replay_loop", 0, 0, sg, tid, "sh_lower", (D + tid) * 4, 4, "W", False, "r0_pv")

        step = 1
        for c in range(VT):
            for sg in range(NSUB):
                emit("replay_loop", 1, step, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "r1_store")
            step += 1
            for tid in range(WGS):
                sg, lid = tid // 32, tid % 32
                lc, half_r = lid & 15, lid >> 4
                r_base = sg * TM
                base_col = sg * 256 + lc * TM + half_r * 8
                emit("replay_loop", 1, step, sg, tid, "sh_stage_f32", base_col * 4, 8 * 4, "R", False, "r1_dot_s")
                emit("replay_loop", 1, step, sg, tid, "sh_lower", (r_base + half_r * 8) * 4, 8 * 4, "R", False, "r1_dot_k")
                if lid < TN:
                    emit("replay_loop", 1, step, sg, tid, "sh_delta_f32", (256 + (c * K_SLICES + sg) * TN + lc) * 4, 4, "W", False, "r1_pdot")
            step += 1

        for tid in range(V):
            sg = tid // 32
            ct, col_l = tid // TN, tid % TN
            for ks in range(K_SLICES):
                emit("replay_loop", 2, 10, sg, tid, "sh_delta_f32", (256 + (ct * K_SLICES + ks) * TN + col_l) * 4, 4, "R", False, "r2_red")
            emit("replay_loop", 2, 10, sg, tid, "sh_lower", (D + tid) * 4, 4, "R", False, "r2_pv")
            emit("replay_loop", 2, 10, sg, tid, "sh_delta_f32", tid * 4, 4, "W", False, "r2_delta")

        step = 20
        for c in range(VT):
            for sg in range(NSUB):
                emit("replay_loop", 3, step, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "r3_store")
            step += 1
            for tid in range(WGS):
                sg, lid = tid // 32, tid % 32
                lc, half_r = lid & 15, lid >> 4
                r_base = sg * TM
                base_col = sg * 256 + lc * TM + half_r * 8
                emit("replay_loop", 3, step, sg, tid, "sh_delta_f32", (c * TN + lc) * 4, 4, "R", False, "r3_dv")
                emit("replay_loop", 3, step, sg, tid, "sh_lower", (r_base + half_r * 8) * 4, 8 * 4, "R", False, "r3_pk")
                emit("replay_loop", 3, step, sg, tid, "sh_stage_f32", base_col * 4, 8 * 4, "R", False, "r3_upd_r")
                emit("replay_loop", 3, step, sg, tid, "sh_stage_f32", base_col * 4, 8 * 4, "W", False, "r3_upd_w")
            step += 1
            for sg in range(NSUB):
                emit("replay_loop", 3, step, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "R", True, "r3_load")
            step += 1

    for tid in range(WGS):
        sg, lid = tid // 32, tid % 32
        for j in range(tid, C * D, WGS):
            tr, d = j // D, j % D
            pi = tr * LDP + d
            emit("chunk_loop", 0, 0, sg, tid, "sh_qh", pi * 2, 2, "W", False, "c0_q")
            emit("chunk_loop", 0, 0, sg, tid, "sh_ql", pi * 2, 2, "W", False, "c0_q")
            emit("chunk_loop", 0, 0, sg, tid, "sh_kh", pi * 2, 2, "W", False, "c0_k")
            emit("chunk_loop", 0, 0, sg, tid, "sh_kl", pi * 2, 2, "W", False, "c0_k")
        for i in range(tid, C * V, WGS):
            emit("chunk_loop", 0, 0, sg, tid, "sh_delta_f32", i * 4, 4, "W", False, "c0_v")
        if sg == 0 and lid < C:
            for reg in ("sh_prefix", "sh_ep", "sh_beta", "sh_carry"):
                emit("chunk_loop", 0, 0, sg, tid, reg, lid * 4, 4, "W", False, "c0_sc")
    step = 1
    for c in range(VT):
        for sg in range(NSUB):
            emit("chunk_loop", 0, step, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "c0_sm_w")
        step += 1
        for tid in range(WGS):
            sg, lid = tid // 32, tid % 32
            r_base = sg * TM
            for i in range(lid, 256, 32):
                dst_i = (c * TN + (i >> 4)) * LDP + r_base + (i & 15)
                emit("chunk_loop", 0, step, sg, tid, "sh_stage_f32", (sg * 256 + i) * 4, 4, "R", False, "c0_sm_r")
                emit("chunk_loop", 0, step, sg, tid, "sh_sh", dst_i * 2, 2, "W", False, "c0_sh")
                emit("chunk_loop", 0, step, sg, tid, "sh_sl", dst_i * 2, 2, "W", False, "c0_sl")
        step += 1

    for sg in range(2):
        c_o = sg * TN
        for _ in range(0, D, 16):
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_kh", 0, C * LDP * 2, "R", True, "c1_ks_k")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_kl", 0, C * LDP * 2, "R", True, "c1_ks_k")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_sh", (c_o * LDP) * 2, TN * LDP * 2, "R", True, "c1_ks_s")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_sl", (c_o * LDP) * 2, TN * LDP * 2, "R", True, "c1_ks_s")
        emit("chunk_loop", 1, 10, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "c1_ks_w")
        for lid in range(32):
            tid = sg * 32 + lid
            for i in range(lid, 256, 32):
                tr, lc = i // TN, i % TN
                di = tr * V + c_o + lc
                emit("chunk_loop", 1, 11, sg, tid, "sh_stage_f32", (sg * 256 + i) * 4, 4, "R", False, "c1_ks_r")
                emit("chunk_loop", 1, 11, sg, tid, "sh_beta", tr * 4, 4, "R", False, "c1_beta")
                emit("chunk_loop", 1, 11, sg, tid, "sh_ep", tr * 4, 4, "R", False, "c1_ep")
                emit("chunk_loop", 1, 11, sg, tid, "sh_delta_f32", di * 4, 4, "R", False, "c1_dv_r")
                emit("chunk_loop", 1, 11, sg, tid, "sh_delta_f32", di * 4, 4, "W", False, "c1_dv_w")
    for sg in range(2, 4):
        c_o = (sg - 2) * TN
        for _ in range(0, D, 16):
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_qh", 0, C * LDP * 2, "R", True, "c1_qs_q")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_ql", 0, C * LDP * 2, "R", True, "c1_qs_q")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_sh", (c_o * LDP) * 2, TN * LDP * 2, "R", True, "c1_qs_s")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_sl", (c_o * LDP) * 2, TN * LDP * 2, "R", True, "c1_qs_s")
        emit("chunk_loop", 1, 10, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "c1_qs_w")
        for lid in range(32):
            tid = sg * 32 + lid
            for i in range(lid, 256, 32):
                si, tr = sg * 256 + i, i // TN
                emit("chunk_loop", 1, 11, sg, tid, "sh_ep", tr * 4, 4, "R", False, "c1_qep")
                emit("chunk_loop", 1, 11, sg, tid, "sh_stage_f32", si * 4, 4, "R", False, "c1_qs_r")
                emit("chunk_loop", 1, 11, sg, tid, "sh_stage_f32", si * 4, 4, "W", False, "c1_qs_rw")
    for sg in range(4, 8):
        is_p = (sg & 1) != 0
        if is_p:
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_qh", 0, C * LDP * 2, "R", True, "c1_gp_q")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_ql", 0, C * LDP * 2, "R", True, "c1_gp_q")
        else:
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_kh", 0, C * LDP * 2, "R", True, "c1_gp_k")
            emit("chunk_loop", 1, 10, sg, sg * 32, "sh_kl", 0, C * LDP * 2, "R", True, "c1_gp_k")
        emit("chunk_loop", 1, 10, sg, sg * 32, "sh_kh", 0, C * LDP * 2, "R", True, "c1_gp_k2")
        emit("chunk_loop", 1, 10, sg, sg * 32, "sh_kl", 0, C * LDP * 2, "R", True, "c1_gp_k2")
        emit("chunk_loop", 1, 10, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "c1_gp_w")

    for sg in (4, 6):
        row_off = 128 if sg == 6 else 0
        for lid in range(32):
            tid = sg * 32 + lid
            for i in range(row_off + lid, row_off + 128, 32):
                tr, lc = i // C, i % C
                emit("chunk_loop", 2, 20, sg, tid, "sh_stage_f32", (1024 + i) * 4, 4, "R", False, "c2_g0")
                emit("chunk_loop", 2, 20, sg, tid, "sh_stage_f32", (1536 + i) * 4, 4, "R", False, "c2_g1")
                emit("chunk_loop", 2, 20, sg, tid, "sh_prefix", tr * 4, 4, "R", False, "c2_pr")
                emit("chunk_loop", 2, 20, sg, tid, "sh_prefix", lc * 4, 4, "R", False, "c2_pc")
                emit("chunk_loop", 2, 20, sg, tid, "sh_beta", tr * 4, 4, "R", False, "c2_bt")
                emit("chunk_loop", 2, 20, sg, tid, "sh_lower", i * 4, 4, "W", False, "c2_lw")
    for sg in (5, 7):
        row_off = 128 if sg == 7 else 0
        for lid in range(32):
            tid = sg * 32 + lid
            for i in range(row_off + lid, row_off + 128, 32):
                tr, lc = i // C, i % C
                emit("chunk_loop", 2, 20, sg, tid, "sh_stage_f32", (1280 + i) * 4, 4, "R", False, "c2_p0")
                emit("chunk_loop", 2, 20, sg, tid, "sh_stage_f32", (1792 + i) * 4, 4, "R", False, "c2_p1")
                emit("chunk_loop", 2, 20, sg, tid, "sh_prefix", tr * 4, 4, "R", False, "c2_ppr")
                emit("chunk_loop", 2, 20, sg, tid, "sh_prefix", lc * 4, 4, "R", False, "c2_ppc")
                emit("chunk_loop", 2, 20, sg, tid, "sh_ph", i * 2, 2, "W", False, "c2_phw")
                emit("chunk_loop", 2, 20, sg, tid, "sh_pl", i * 2, 2, "W", False, "c2_plw")

    for sg in range(NSUB):
        for lid in range(4):
            tid = sg * 32 + lid
            vc = sg * 4 + lid
            for r in range(C):
                emit("chunk_loop", 3, 30, sg, tid, "sh_delta_f32", (r * V + vc) * 4, 4, "R", False, "c3_dr")
            for r in range(1, 8):
                for s_i in range(r):
                    emit("chunk_loop", 3, 30, sg, tid, "sh_lower", (r * C + s_i) * 4, 4, "R", False, "c3_l1")
            for r in range(8, 16):
                for s_i in range(8):
                    emit("chunk_loop", 3, 30, sg, tid, "sh_lower", (r * C + s_i) * 4, 4, "R", False, "c3_l2")
            for r in range(9, 16):
                for s_i in range(8, r):
                    emit("chunk_loop", 3, 30, sg, tid, "sh_lower", (r * C + s_i) * 4, 4, "R", False, "c3_l3")
            for r in range(C):
                oi = r * V + vc
                emit("chunk_loop", 3, 30, sg, tid, "sh_carry", r * 4, 4, "R", False, "c3_cy")
                emit("chunk_loop", 3, 30, sg, tid, "sh_sh", oi * 2, 2, "W", False, "c3_uh")
                emit("chunk_loop", 3, 30, sg, tid, "sh_sl", oi * 2, 2, "W", False, "c3_ul")
                emit("chunk_loop", 3, 30, sg, tid, "sh_sh", (C * V + oi) * 2, 2, "W", False, "c3_uch")
                emit("chunk_loop", 3, 30, sg, tid, "sh_sl", (C * V + oi) * 2, 2, "W", False, "c3_ucl")

    for sg in (2, 3):
        c_o = (sg - 2) * TN
        emit("chunk_loop", 4, 40, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "R", True, "c4_or")
        emit("chunk_loop", 4, 40, sg, sg * 32, "sh_ph", 0, C * C * 2, "R", True, "c4_ph")
        emit("chunk_loop", 4, 40, sg, sg * 32, "sh_pl", 0, C * C * 2, "R", True, "c4_pl")
        for r_row in range(C):
            emit("chunk_loop", 4, 40, sg, sg * 32, "sh_sh", (r_row * V + c_o) * 2, TN * 2, "R", True, "c4_uh")
            emit("chunk_loop", 4, 40, sg, sg * 32, "sh_sl", (r_row * V + c_o) * 2, TN * 2, "R", True, "c4_ul")
        emit("chunk_loop", 4, 41, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "c4_ow")
        for lid in range(32):
            tid = sg * 32 + lid
            for i in range(lid, 256, 32):
                emit("chunk_loop", 4, 42, sg, tid, "sh_stage_f32", (sg * 256 + i) * 4, 4, "R", False, "c4_osr")
    valid = 15
    for sg in range(NSUB):
        for lid in range(32):
            emit("chunk_loop", 4, 40, sg, sg * 32 + lid, "sh_prefix", (valid - 1) * 4, 4, "R", False, "c4_cd")
        r_base = sg * TM
        for tr_r in range(C):
            emit("chunk_loop", 4, 40, sg, sg * 32, "sh_kh", (tr_r * LDP + r_base) * 2, TM * 2, "R", True, "c4_kh")
            emit("chunk_loop", 4, 40, sg, sg * 32, "sh_kl", (tr_r * LDP + r_base) * 2, TM * 2, "R", True, "c4_kl")
        for c in range(VT):
            for r_row in range(C):
                emit("chunk_loop", 4, 40, sg, sg * 32, "sh_sh", (C * V + r_row * V + c * TN) * 2, TN * 2, "R", True, "c4_dh")
                emit("chunk_loop", 4, 40, sg, sg * 32, "sh_sl", (C * V + r_row * V + c * TN) * 2, TN * 2, "R", True, "c4_dl")

    ep_step = 50
    for c in range(VT):
        for sg in range(NSUB):
            emit("epilogue", 0, ep_step, sg, sg * 32, "sh_stage_f32", (sg * 256) * 4, 256 * 4, "W", True, "ep_w")
        ep_step += 1
        for tid in range(WGS):
            sg, lid = tid // 32, tid % 32
            lc, half_r = lid & 15, lid >> 4
            sh_col_base = sg * 256 + lc * TM + half_r * 8
            emit("epilogue", 0, ep_step, sg, tid, "sh_stage_f32", sh_col_base * 4, 8 * 4, "R", False, "ep_r")
        ep_step += 1

    return events


def _merge_issue_intervals(
    raw_issues: set[tuple[str, str, int, int, int, str]],
    hazards: dict[tuple[str, str, int, str], list[tuple[int, int]]],
) -> tuple[tuple[str, str, int, int, int, str], ...]:
    """Coalesce adjacent/overlapping hazard intervals into canonical issue tuples."""
    out = set(raw_issues)
    for (code, reg, ph, sec), spans in hazards.items():
        uniq = sorted(set(spans))
        cur_lo, cur_hi = uniq[0]
        for lo, hi in uniq[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                out.add((code, reg, ph, cur_lo, cur_hi - cur_lo, sec))
                cur_lo, cur_hi = lo, hi
        out.add((code, reg, ph, cur_lo, cur_hi - cur_lo, sec))
    return tuple(sorted(out))


def _verify_ledger_fast(
    regions: dict[str, tuple[int, int]],
    events: list[_SmemLedgerEvent],
) -> tuple[tuple[str, str, int, int, int, str], ...]:
    """Fast interval-partition SMEM ledger verifier (mirrors lean_kernel_verify fast pass)."""
    raw_issues: set[tuple[str, str, int, int, int, str]] = set()
    hazards: dict[tuple[str, str, int, str], list[tuple[int, int]]] = {}
    by_phase_reg: dict[tuple[str, int, str], list[_SmemLedgerEvent]] = {}
    for ev in events:
        if ev.region not in regions:
            raw_issues.add(("UNKNOWN_REGION", ev.region, ev.phase, ev.byte_offset, ev.access_bytes, ev.op))
            continue
        eb, total_b = regions[ev.region]
        if ev.access_bytes <= 0 or ev.byte_offset < 0 or ev.byte_offset + ev.access_bytes > total_b:
            raw_issues.add(("OOB", ev.region, ev.phase, ev.byte_offset, ev.access_bytes, ev.op))
            continue
        if (ev.byte_offset % eb) != 0 or (ev.access_bytes % eb) != 0:
            raw_issues.add(("UNALIGNED", ev.region, ev.phase, ev.byte_offset, ev.access_bytes, ev.op))
            continue
        by_phase_reg.setdefault((ev.section, ev.phase, ev.region), []).append(ev)

    for (sec, ph, reg), evs in by_phase_reg.items():
        if not any(e.op == "W" for e in evs):
            continue
        evs_sorted = sorted(evs, key=lambda e: (e.byte_offset, e.seq_order))
        active: list[_SmemLedgerEvent] = []
        for cur in evs_sorted:
            cur_end = cur.byte_offset + cur.access_bytes
            next_active: list[_SmemLedgerEvent] = []
            for prev in active:
                if prev.byte_offset + prev.access_bytes > cur.byte_offset:
                    next_active.append(prev)
                    if prev.op == "R" and cur.op == "R":
                        continue
                    ov_lo = max(prev.byte_offset, cur.byte_offset)
                    ov_hi = min(prev.byte_offset + prev.access_bytes, cur_end)
                    if prev.sg != cur.sg:
                        code = "WAW_HAZARD" if (prev.op == "W" and cur.op == "W") else "CROSS_SG_HAZARD"
                        hazards.setdefault((code, reg, ph, sec), []).append((ov_lo, ov_hi))
                    elif prev.is_cm != cur.is_cm or prev.is_cm:
                        if prev.sg_step == cur.sg_step:
                            hazards.setdefault(("MISSING_SG_BARRIER", reg, ph, sec), []).append((ov_lo, ov_hi))
                    else:
                        if prev.op == "W" and cur.op == "W" and (prev.tid != cur.tid or prev.sg_step == cur.sg_step):
                            hazards.setdefault(("WAW_HAZARD", reg, ph, sec), []).append((ov_lo, ov_hi))
                        elif prev.tid != cur.tid and prev.sg_step == cur.sg_step:
                            hazards.setdefault(("INTRA_SG_HAZARD", reg, ph, sec), []).append((ov_lo, ov_hi))
            next_active.append(cur)
            active = next_active

    return _merge_issue_intervals(raw_issues, hazards)


def _verify_ledger_reference(
    regions: dict[str, tuple[int, int]],
    events: list[_SmemLedgerEvent],
) -> tuple[tuple[str, str, int, int, int, str], ...]:
    """Brute-force per-byte ownership ledger verifier (independent reference check)."""
    raw_issues: set[tuple[str, str, int, int, int, str]] = set()
    byte_map: dict[tuple[str, int, str, int], list[_SmemLedgerEvent]] = {}
    for ev in events:
        if ev.region not in regions:
            raw_issues.add(("UNKNOWN_REGION", ev.region, ev.phase, ev.byte_offset, ev.access_bytes, ev.op))
            continue
        eb, total_b = regions[ev.region]
        if ev.access_bytes <= 0 or ev.byte_offset < 0 or ev.byte_offset + ev.access_bytes > total_b:
            raw_issues.add(("OOB", ev.region, ev.phase, ev.byte_offset, ev.access_bytes, ev.op))
            continue
        if (ev.byte_offset % eb) != 0 or (ev.access_bytes % eb) != 0:
            raw_issues.add(("UNALIGNED", ev.region, ev.phase, ev.byte_offset, ev.access_bytes, ev.op))
            continue
        sec, ph, reg = ev.section, ev.phase, ev.region
        for addr in range(ev.byte_offset, ev.byte_offset + ev.access_bytes, eb):
            byte_map.setdefault((sec, ph, reg, addr), []).append(ev)

    hazards: dict[tuple[str, str, int, str], list[tuple[int, int]]] = {}
    for (sec, ph, reg, addr), evs in byte_map.items():
        if not any(e.op == "W" for e in evs):
            continue
        eb = regions[reg][0]
        for i in range(len(evs)):
            for j in range(i + 1, len(evs)):
                a, b = evs[i], evs[j]
                if a.op == "R" and b.op == "R":
                    continue
                if a.sg != b.sg:
                    code = "WAW_HAZARD" if (a.op == "W" and b.op == "W") else "CROSS_SG_HAZARD"
                    hazards.setdefault((code, reg, ph, sec), []).append((addr, addr + eb))
                elif a.is_cm != b.is_cm or a.is_cm:
                    if a.sg_step == b.sg_step:
                        hazards.setdefault(("MISSING_SG_BARRIER", reg, ph, sec), []).append((addr, addr + eb))
                else:
                    if a.op == "W" and b.op == "W" and (a.tid != b.tid or a.sg_step == b.sg_step):
                        hazards.setdefault(("WAW_HAZARD", reg, ph, sec), []).append((addr, addr + eb))
                    elif a.tid != b.tid and a.sg_step == b.sg_step:
                        hazards.setdefault(("INTRA_SG_HAZARD", reg, ph, sec), []).append((addr, addr + eb))

    return _merge_issue_intervals(raw_issues, hazards)


def verify_lkv_barrier_and_smem_ledger(sh_src: str) -> dict[str, int]:
    """Independent zero-Z3 barrier-uniformity & dual-path SMEM phase-ledger check."""
    defs = _extract_defines(sh_src)
    regions: dict[str, tuple[int, int]] = {}
    summary: dict[str, int] = {}

    for replay_enabled in (True, False):
        pp_src = _preprocess_gdn_replay(sh_src, replay_enabled=replay_enabled)
        clean = strip_c_comments(pp_src)
        regions = _parse_shared_regions(clean, defs)
        total_bytes = sum(sz for _, sz in regions.values())
        require(len(regions) == 15 and total_bytes == 47360,
                f"Expected 15 shared regions / 47360 B, got {len(regions)} / {total_bytes}")

        m_main = re.search(r"\bvoid\s+main\s*\(", clean)
        require(m_main is not None, "Missing void main()")
        _, mp_end = extract_delimited(clean, m_main.end() - 1, "(", ")")
        main_body, _ = extract_delimited(clean, skip_ws(clean, mp_end), "{", "}")

        m_cloop = re.search(r"\bfor\s*\((?=\s*uint\s+t0\s*=)", main_body)
        require(m_cloop is not None, "Missing main chunk loop")
        _, cp_end = extract_delimited(main_body, m_cloop.end() - 1, "(", ")")
        chunk_body, chunk_end = extract_delimited(main_body, skip_ws(main_body, cp_end), "{", "}")
        epilogue_body = main_body[chunk_end:]

        c_wg, c_sg, _ = _parse_section_barriers_and_ops("chunk_loop", chunk_body, regions)
        e_wg, e_sg, _ = _parse_section_barriers_and_ops("epilogue", epilogue_body, regions)
        require(c_wg == 5 and c_sg == 6, f"Expected 5 wg + 6 sg barriers in chunk_loop, got {c_wg} + {c_sg}")
        require(e_wg == 0 and e_sg == 2, f"Expected 0 wg + 2 sg barriers in epilogue, got {e_wg} + {e_sg}")

        phase_map: dict[tuple[str, int], int] = {}
        next_ph = 0
        if replay_enabled:
            m_rep = re.search(r"\bvoid\s+replay\s*\(", clean)
            require(m_rep is not None, "Missing void replay() under GDN_REPLAY")
            _, rp_end = extract_delimited(clean, m_rep.end() - 1, "(", ")")
            rep_fn, _ = extract_delimited(clean, skip_ws(clean, rp_end), "{", "}")
            m_rloop = re.search(r"\bfor\s*\((?=\s*uint\s+t\s*=)", rep_fn)
            require(m_rloop is not None, "Missing replay loop")
            _, rlp_end = extract_delimited(rep_fn, m_rloop.end() - 1, "(", ")")
            rloop_body, _ = extract_delimited(rep_fn, skip_ws(rep_fn, rlp_end), "{", "}")
            r_wg, r_sg, _ = _parse_section_barriers_and_ops("replay_loop", rloop_body, regions)
            require(r_wg == 4 and r_sg == 5, f"Expected 4 wg + 5 sg barriers in replay_loop, got {r_wg} + {r_sg}")
            for p_idx in range(r_wg):
                phase_map[("replay_loop", p_idx)] = next_ph
                next_ph += 1
        else:
            r_wg, r_sg = 0, 0

        for p_idx in range(c_wg):
            phase_map[("chunk_loop", p_idx)] = next_ph
            next_ph += 1
        phase_map[("epilogue", 0)] = next_ph

        events = _build_gdn_cm_concrete_ledger(defs, phase_map, include_replay=replay_enabled)
        fast_issues = _verify_ledger_fast(regions, events)
        ref_issues = _verify_ledger_reference(regions, events)
        require(fast_issues == ref_issues, f"Dual-path LKV discrepancy: fast={fast_issues!r} != ref={ref_issues!r}")
        require(not fast_issues, f"LKV phase-ledger found SMEM hazards: {fast_issues[:5]!r}")

        if replay_enabled:
            summary = {
                "wg_barriers": r_wg + c_wg + e_wg,
                "sg_barriers": r_sg + c_sg + e_sg,
                "regions": len(regions),
                "total_bytes": total_bytes,
                "concrete_events": len(events),
            }
    return summary


def proof_6_shader_hygiene_and_mutations() -> None:
    print("[6/7] Static shader hygiene & negative mutation self-tests...")
    sh_src = SH_PATH.read_text(encoding="utf-8")
    gen_src = GEN_CPP_PATH.read_text(encoding="utf-8")
    verify_shader_hygiene(sh_src, gen_src)

    sh_muts = [
        ("re-introduced GL_EXT_bfloat16", "#extension GL_KHR_cooperative_matrix : enable",
         "#extension GL_KHR_cooperative_matrix : enable\n#extension GL_EXT_bfloat16 : require"),
        ("re-introduced GL_EXT_cooperative_matrix_maintenance1", "#extension GL_KHR_cooperative_matrix : enable",
         "#extension GL_KHR_cooperative_matrix : enable\n#extension GL_EXT_cooperative_matrix_maintenance1 : enable"),
        ("re-introduced subgroupBroadcast", "subgroupShuffle(acc, valid - 1u)", "subgroupBroadcast(acc, valid - 1u)"),
        ("removed 0xFFFFE000u bitmask", "0xFFFFE000u", "0xFFFF0000u"),
        ("removed precise qualifier in SPLIT16", "precise float rem_ = x_ - hf_;", "float rem_ = x_ - hf_;"),
        ("comma-separated MUB coopmat declarator",
         "coopmat<float16_t, SG, KT, TN, MUB> sbh;\n                coopmat<float16_t, SG, KT, TN, MUB> sbl;",
         "coopmat<float16_t, SG, KT, TN, MUB> sbh, sbl;"),
    ]
    for desc, old_s, new_s in sh_muts:
        require(old_s in sh_src, f"Expected pattern for shader mutation: {desc}")
        mut_sh = sh_src.replace(old_s, new_s, 1)
        expect_runtime_error(lambda ms=mut_sh: verify_shader_hygiene(ms, gen_src), desc)
    print(f"  [PASS] Shader portability, 47,360 B layout match, gen wiring & {len(sh_muts)}/{len(sh_muts)} mutations caught.")


def proof_7_lkv_independent_barrier_smem_ledger() -> None:
    print("[7/7] Zero-Z3 LKV barrier-uniformity & dual-path SMEM phase-ledger verification...")
    sh_src = SH_PATH.read_text(encoding="utf-8")
    stats = verify_lkv_barrier_and_smem_ledger(sh_src)

    sh_muts = [
        ("deleted Phase 1->2 barrier()", "coopMatStore(gp, sh_stage_f32, sg * 256u, C, ROW);\n        }\n        barrier();",
         "coopMatStore(gp, sh_stage_f32, sg * 256u, C, ROW);\n        }"),
        ("deleted Phase 2->3 barrier()", "SPLIT16(pv, sh_ph[i], sh_pl[i]);\n            }\n        }\n        barrier();",
         "SPLIT16(pv, sh_ph[i], sh_pl[i]);\n            }\n        }"),
        ("deleted Phase 3->4 barrier()", "SPLIT16(u[r] * sh_carry[r], sh_sh[C * V + oi], sh_sl[C * V + oi]);\n            }\n        }\n        barrier();",
         "SPLIT16(u[r] * sh_carry[r], sh_sh[C * V + oi], sh_sl[C * V + oi]);\n            }\n        }"),
        ("deleted loop-closing Phase 4 barrier()", "PRODUCT(state[c], kth, ktl, dh, dl);\n        }\n        barrier();\n    }",
         "PRODUCT(state[c], kth, ktl, dh, dl);\n        }\n    }"),
        ("placed subgroup-divergent barrier()", "const uint c_o = sg * TN;",
         "barrier();\n            const uint c_o = sg * TN;"),
        ("placed lane-divergent sg_shmem_barrier()", "sh_delta_f32[256u + (c * K_SLICES + sg) * TN + lc] = col_dot;",
         "sg_shmem_barrier();\n                sh_delta_f32[256u + (c * K_SLICES + sg) * TN + lc] = col_dot;"),
        ("deleted Phase 4 sg_shmem_barrier() before coopMatStore(O)",
         "PRODUCT(O, ph, pl, soh, sol);\n            sg_shmem_barrier();\n            coopMatStore(O, sh_stage_f32, sg * 256u, TN, ROW);",
         "PRODUCT(O, ph, pl, soh, sol);\n            coopMatStore(O, sh_stage_f32, sg * 256u, TN, ROW);"),
        ("deleted replay() loop-closing sg_shmem_barrier() after coopMatLoad",
         "coopMatLoad(state[c], sh_stage_f32, sg * 256u, TM, COL);\n            if (c + 1u < VT) {\n                sg_shmem_barrier();\n            }",
         "coopMatLoad(state[c], sh_stage_f32, sg * 256u, TM, COL);"),
    ]
    for desc, old_s, new_s in sh_muts:
        require(old_s in sh_src, f"Expected pattern for LKV mutation: {desc}")
        mut_sh = sh_src.replace(old_s, new_s, 1)
        expect_runtime_error(lambda ms=mut_sh: verify_lkv_barrier_and_smem_ledger(ms), desc)

    defs = _extract_defines(sh_src)
    regions = _parse_shared_regions(strip_c_comments(_preprocess_gdn_replay(sh_src, True)), defs)
    pmap = {("replay_loop", i): i for i in range(4)}
    pmap.update({("chunk_loop", i): 4 + i for i in range(5)})
    pmap[("epilogue", 0)] = 9
    base_evs = _build_gdn_cm_concrete_ledger(defs, pmap, include_replay=True)
    bad_evs = [
        _SmemLedgerEvent(
            e.section, e.phase, e.sg_step, e.seq_order, e.sg, e.tid, e.region,
            (e.byte_offset - defs["C"] * defs["V"] * 2) if e.source_tag in ("c3_uch", "c3_ucl") else e.byte_offset,
            e.access_bytes, e.op, e.is_cm, e.source_tag,
        )
        for e in base_evs
    ]
    fast_bad = _verify_ledger_fast(regions, bad_evs)
    ref_bad = _verify_ledger_reference(regions, bad_evs)
    require(fast_bad == ref_bad, f"Corrupted ledger fast != ref mismatch: {fast_bad!r} vs {ref_bad!r}")
    require(any(item[0] == "WAW_HAZARD" and item[1] in ("sh_sh", "sh_sl") for item in fast_bad),
            f"Corrupted Phase 4 U*carry offset failed to trigger WAW_HAZARD: {fast_bad!r}")

    bad_cm_evs = [
        _SmemLedgerEvent(
            e.section, e.phase, 40 if e.source_tag == "c4_ow" else e.sg_step,
            e.seq_order, e.sg, e.tid, e.region, e.byte_offset, e.access_bytes, e.op, e.is_cm, e.source_tag,
        )
        for e in base_evs
    ]
    fast_cm = _verify_ledger_fast(regions, bad_cm_evs)
    ref_cm = _verify_ledger_reference(regions, bad_cm_evs)
    require(fast_cm == ref_cm, f"Corrupted Phase 4 cm barrier fast != ref mismatch: {fast_cm!r} vs {ref_cm!r}")
    require(any(item[0] == "MISSING_SG_BARRIER" and item[1] == "sh_stage_f32" for item in fast_cm),
            f"Missing Phase 4 sg_shmem_barrier failed to trigger MISSING_SG_BARRIER: {fast_cm!r}")

    print(
        f"  [PASS] Zero-Z3 LKV: {stats['wg_barriers']} wg + {stats['sg_barriers']} sg uniform barriers, "
        f"{stats['regions']} regions ({stats['total_bytes']} B), {stats['concrete_events']} events "
        f"fast==ref (0 issues), {len(sh_muts) + 2}/{len(sh_muts) + 2} mutations caught."
    )


def main() -> None:
    proof_1_cpp_asts_and_mutations()
    proof_2_shmem_disjointness_and_bijections()
    proof_3_tail_and_prefix_decay()
    proof_4_triangular_block_equivalence()
    proof_5_split16_ieee754()
    proof_6_shader_hygiene_and_mutations()
    proof_7_lkv_independent_barrier_smem_ledger()
    print("ALL 7 GDN CHUNK16 FORMAL CHECKS PASSED")


if __name__ == "__main__":
    main()
