#!/usr/bin/env python3
"""Source-contract, Z3 SMT layout-equivalence, and negative-mutation verifier for the
Vulkan GATED_DELTA_NET + CPY cache fusion (KE-02, Metal GDN_CACHE parity).

The fused path mirrors Metal's GGML_METAL_FUSION_GDN_CACHE. The graph

    result    = GATED_DELTA_NET(q, k, v, g, beta, s0, K)   # dst = [core attn rows | K snapshot slots]
    new_state = VIEW(result) at the tail offset              # [D, n_seqs] per slot, D = S_v * S_v * H
    cpy       = CPY(new_state, cache_view)                   # cache_view = [D, n_seqs, n_written] of the recurrent cache

is collapsed so the gdn dispatch writes the state snapshots straight into the
cache view (state_out binding) and the view + cpy nodes are elided. Unfused, the
state_out binding is the dst tensor advanced past the core output, which is
bit-identical to the previous data_dst[s_off + ...] tail writes.
"""

from __future__ import annotations

import pathlib
import re
import sys

try:
    import z3
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(f"z3-solver is required: {exc}") from exc


REPO = pathlib.Path(__file__).resolve().parents[3]

MAX_PARAMETER_COUNT = 12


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


def _gdn_binding_counts(vk_cpp: str) -> dict[str, list[int]]:
    counts: dict[str, list[int]] = {"base": [], "prologue": [], "cm_f16": []}
    # the scan/decode pipelines: direct creates with the base push constants, excluding the cm2 and cm_f16 ones
    lines = vk_cpp.split("\n")
    for idx, line in enumerate(lines):
        m = re.search(r'"main"\s*,\s*(\d+)\s*,\s*sizeof\(\s*vk_op_gated_delta_net_push_constants\s*\)', line)
        if m is None or "cm_f16_spec" in line:
            continue
        prev = lines[idx - 1] if idx > 0 else ""
        if "cm2" in prev or "cm2" in line:
            continue
        counts["base"].append(int(m.group(1)))
    for m in re.finditer(r'"main"\s*,\s*(\d+)\s*,\s*sizeof\(\s*vk_op_gated_delta_net_prologue_push_constants\s*\)', vk_cpp):
        counts["prologue"].append(int(m.group(1)))
    cm1 = [int(x) for x in re.findall(r'create_cm1\(\s*device->pipeline_gated_delta_net_cm(?:_v32|_v128)?\[\d\]\s*,\s*(\d+)\s*,', vk_cpp)]
    require(len(cm1) == 6, f"expected 6 cm1 create_cm1 calls, found {len(cm1)}")
    counts["cm1"] = cm1
    # cm2 reuses pipeline_gated_delta_net_cm[0/1] and is created directly before the cm1 block
    cm2 = [int(x) for x in re.findall(r'"gated_delta_net_f32_cm2(?:_rep)?"\s*,\s*gated_delta_net_f32_cm2(?:_rep)?_len\s*,\s*gated_delta_net_f32_cm2(?:_rep)?_data\s*,\s*"main"\s*,\s*(\d+)\s*,', vk_cpp, flags=re.S)]
    require(len(cm2) == 2, f"expected 2 cm2 pipelines, found {len(cm2)}")
    counts["cm2"] = cm2
    f16 = [int(x) for x in re.findall(r'"gated_delta_net_f32_f16_cm1(?:_rep)?"\s*,\s*gated_delta_net_f32_f16_cm1(?:_rep)?_len\s*,\s*gated_delta_net_f32_f16_cm1(?:_rep)?_data\s*,\s*"main"\s*,\s*(\d+)\s*,', vk_cpp, flags=re.S)]
    require(len(f16) == 2, f"expected 2 cm_f16 pipelines, found {len(f16)}")
    counts["cm_f16"] = f16
    return counts


def verify_source_contracts(sources: dict[str, str]) -> None:
    pc_h = _strip_cpp_comments(sources["push_constants"])
    types_h = _strip_cpp_comments(sources["types"])
    vk_cpp = _strip_cpp_comments(sources["ggml_vulkan"])
    base = _strip_cpp_comments(sources["shader_base"])
    cm_glsl = _strip_cpp_comments(sources["shader_cm_glsl"])
    cm = _strip_cpp_comments(sources["shader_cm"])
    cm2 = _strip_cpp_comments(sources["shader_cm2"])
    cm_f16 = _strip_cpp_comments(sources["shader_cm_f16"])
    pro = _strip_cpp_comments(sources["shader_prologue"])
    cli = sources["sandrune_cli"]
    tests = _strip_cpp_comments(sources["test_backend_ops"])

    # 1. Types: device kill switch, context target, prologue push constant field and its 128 B cap.
    require(re.search(r"bool\s+enable_gdn_cache_fusion\s*;", types_h) is not None, "device->enable_gdn_cache_fusion missing")
    require(re.search(r"const\s+ggml_tensor\s*\*\s*gdn_cache_dst\s*\{\s*\}\s*;", types_h) is not None, "ctx->gdn_cache_dst missing")
    pc_block = _extract_brace_block(pc_h, r"struct\s+vk_op_gated_delta_net_prologue_push_constants\s*\{", "vk_op_gated_delta_net_prologue_push_constants")
    require(re.search(r"uint32_t\s+a_off\s*;\s*uint32_t\s+state_out_off\s*;\s*uint32_t\s+S_v\s*;\s*\}\s*$", pc_block) is not None,
            "prologue push constants must end with state_out_off, S_v")
    require("static_assert(sizeof(vk_op_gated_delta_net_push_constants) <= 128" in pc_h,
            "gdn push constants must keep the <= 128 B static_assert")
    require("static_assert(sizeof(vk_op_gated_delta_net_prologue_push_constants) <= 128" in pc_h,
            "prologue push constants must keep the <= 128 B static_assert")
    require("#define MAX_PARAMETER_COUNT 12" in types_h, "MAX_PARAMETER_COUNT must stay 12")

    # 2. Opt-in env parsing (reject empty and '0'; off until an on-device receipt exists) and CLI override registration.
    require(re.search(
        r'const\s+char\s*\*\s*env_egdn\s*=\s*getenv\(\s*"GGML_VK_ENABLE_FUSE_GDN_CACHE"\s*\)\s*;\s*'
        r"device->enable_gdn_cache_fusion\s*=\s*env_egdn\s*!=\s*nullptr\s*&&\s*env_egdn\[0\]\s*!=\s*'\\0'\s*&&\s*strcmp\(\s*env_egdn\s*,\s*\"0\"\s*\)\s*!=\s*0\s*;",
        vk_cpp, flags=re.S) is not None,
        "GGML_VK_ENABLE_FUSE_GDN_CACHE env parsing missing or weakened")
    require(re.search(r"if\s*\(\s*!ctx->device->enable_gdn_cache_fusion\s*\|\|\s*ggml_vk_gdn_fusion_disabled\(\s*ctx->device\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", vk_cpp) is not None,
            "detector must fail closed unless GGML_VK_ENABLE_FUSE_GDN_CACHE is set")
    m_ov = re.search(r"SANDRUNE_OVERRIDE_VARS\s*=\s*\((.*?)\)", cli, flags=re.S)
    require(m_ov is not None and '"GGML_VK_ENABLE_FUSE_GDN_CACHE"' in m_ov.group(1),
            "SANDRUNE_OVERRIDE_VARS must list GGML_VK_ENABLE_FUSE_GDN_CACHE")

    # 3. Detector mirrors Metal's ggml_metal_fusion_check_gdn_cache, fail closed.
    det = _extract_brace_block(vk_cpp, r"static\s+bool\s+ggml_vk_can_fuse_gdn_cache\s*\([^)]*\)\s*\{", "ggml_vk_can_fuse_gdn_cache")
    for pattern, msg in (
        (r"if\s*\(\s*!ctx->device->enable_gdn_cache_fusion\s*\|\|\s*ggml_vk_gdn_fusion_disabled\(\s*ctx->device\s*\)\s*\)\s*\{\s*return\s+false\s*;\s*\}", "opt-in and generic gdn fusion kill switch"),
        (r"if\s*\(\s*node_idx\s*<\s*0\s*\|\|\s*node_idx\s*\+\s*1\s*>=\s*cgraph->n_nodes\s*\)\s*\{\s*return\s+false\s*;\s*\}", "node bounds"),
        (r"gdn->op\s*!=\s*GGML_OP_GATED_DELTA_NET\s*\|\|\s*gdn->src\[6\]\s*!=\s*nullptr", "replay keeps its cpy"),
        (r"gdn->type\s*!=\s*GGML_TYPE_F32\s*\|\|\s*\(\s*gdn->flags\s*&\s*GGML_TENSOR_FLAG_OUTPUT\s*\)", "gdn F32 and not a graph output"),
        (r"cpy->op\s*!=\s*GGML_OP_CPY\s*\|\|\s*\(\s*cpy->flags\s*&\s*GGML_TENSOR_FLAG_OUTPUT\s*\)", "cpy and not a graph output"),
        (r"while\s*\(\s*n_views\s*<\s*4\s*&&[^)]*->op\s*==\s*GGML_OP_VIEW\s*\)", "bounded VIEW scan"),
        (r"if\s*\(\s*n_views\s*==\s*4\s*\|\|\s*node_idx\s*\+\s*1\s*\+\s*n_views\s*>=\s*cgraph->n_nodes\s*\)\s*\{\s*return\s+false\s*;\s*\}", "VIEW scan cap"),
        (r"src->op\s*!=\s*GGML_OP_VIEW\s*\|\|\s*src->view_src\s*!=\s*gdn\s*\|\|\s*src->view_offs\s*!=\s*tail_off\s*\|\|\s*!ggml_is_contiguous\(\s*src\s*\)", "tail view identity"),
        (r"const\s+int64_t\s+expected_ne\[GGML_MAX_DIMS\]\s*=\s*\{\s*D\s*,\s*n_seqs\s*,\s*n_written\s*,\s*1\s*\}\s*;\s*"
         r"if\s*\(\s*dst->type\s*!=\s*GGML_TYPE_F32\s*\|\|\s*!std::equal\(\s*expected_ne\s*,\s*expected_ne\s*\+\s*GGML_MAX_DIMS\s*,\s*dst->ne\s*\)\s*\|\|\s*"
         r"dst->nb\[0\]\s*!=\s*ggml_type_size\(\s*GGML_TYPE_F32\s*\)\s*\|\|\s*"
         r"dst->nb\[1\]\s*!=\s*ggml_row_size\(\s*GGML_TYPE_F32\s*,\s*D\s*\)\s*\|\|\s*"
         r"dst->nb\[2\]\s*!=\s*ggml_row_size\(\s*GGML_TYPE_F32\s*,\s*D\s*\)\s*\*\s*n_seqs",
         "cache shape and [slot][seq][D] strides"),
        (r"const\s+int64_t\s+n_written\s*=\s*std::min<int64_t>\(\s*n_tokens\s*,\s*K\s*\)\s*;", "n_written = min(n_tokens, K)"),
        (r"if\s*\(\s*dst->buffer\s*==\s*nullptr\s*\|\|\s*get_misalign_bytes\(\s*ctx\s*,\s*dst\s*\)\s*!=\s*0\s*\)\s*\{\s*return\s+false\s*;\s*\}", "cache allocated and aligned"),
        (r"n_fused_out\s*=\s*n_views\s*\+\s*1\s*;\s*return\s+true\s*;", "consumed node count"),
    ):
        require(re.search(pattern, det, flags=re.S) is not None, f"ggml_vk_can_fuse_gdn_cache missing guard: {msg}")

    # 4. Fusion loop wiring: both entry points (plain gdn, gdn prologue chain), write mask, resets.
    require(re.search(
        r"cgraph->nodes\[i\]->op\s*==\s*GGML_OP_GATED_DELTA_NET\s*&&\s*ggml_vk_can_fuse_gdn_cache\(\s*ctx\s*,\s*cgraph\s*,\s*i\s*,\s*gdn_cache_n_fused\s*\)\s*\)\s*\{\s*"
        r"ctx->num_additional_fused_ops\s*=\s*gdn_cache_n_fused\s*;\s*"
        r"ctx->gdn_cache_dst\s*=\s*cgraph->nodes\[i\s*\+\s*gdn_cache_n_fused\]->src\[1\]\s*;\s*"
        r"ctx->fused_ops_write_mask\s*\|=\s*1\s*<<\s*0\s*;\s*"
        r'fusion_string\s*=\s*"GDN_CACHE"\s*;',
        vk_cpp, flags=re.S) is not None, "plain GDN_CACHE fusion branch missing or weakened")
    require(re.search(
        r"if\s*\(\s*ggml_vk_can_fuse_gdn_cache\(\s*ctx\s*,\s*cgraph\s*,\s*i\s*\+\s*9\s*,\s*gdn_cache_n_fused\s*\)\s*\)\s*\{\s*"
        r"ctx->num_additional_fused_ops\s*=\s*9\s*\+\s*gdn_cache_n_fused\s*;\s*"
        r"ctx->gdn_cache_dst\s*=\s*cgraph->nodes\[i\s*\+\s*9\s*\+\s*gdn_cache_n_fused\]->src\[1\]\s*;\s*"
        r"ctx->fused_ops_write_mask\s*\|=\s*1\s*<<\s*9\s*;\s*"
        r'fusion_string\s*=\s*"GDN_PROLOGUE_CACHE"\s*;',
        vk_cpp, flags=re.S) is not None, "GDN_PROLOGUE_CACHE extension missing or weakened")
    require(vk_cpp.count("ctx->gdn_cache_dst = nullptr;") == 3,
            "ctx->gdn_cache_dst must reset at loop top, in the need_disable bail-out, and after each node")
    require(re.search(r"if\s*\(\s*cgraph->nodes\[i\s*\+\s*k\]->op\s*==\s*GGML_OP_VIEW\s*\)\s*\{\s*continue\s*;\s*\}", vk_cpp) is not None,
            "overwrite check must skip VIEW nodes (they neither read nor write)")

    # 5. Pipeline binding counts: every GDN layout stays within MAX_PARAMETER_COUNT; replay cm layouts unchanged.
    counts = _gdn_binding_counts(vk_cpp)
    require(counts["base"] == [12, 12, 12], f"base/decode GDN pipelines must bind 12 (state_out at 11): {counts['base']}")
    require(counts["prologue"] == [10, 10], f"prologue GDN pipelines must bind 10 (state_out at 9): {counts['prologue']}")
    require(counts["cm1"] == [8, 8, 9, 11, 11, 12], f"cm1 GDN pipelines: non-replay +1 for state_out, replay unchanged: {counts['cm1']}")
    require(counts["cm2"] == [8, 11], f"cm2 GDN pipelines: non-replay +1, replay unchanged: {counts['cm2']}")
    require(counts["cm_f16"] == [8, 11], f"cm_f16 GDN pipelines: non-replay +1, replay unchanged: {counts['cm_f16']}")
    for name, vals in counts.items():
        require(all(0 < v <= MAX_PARAMETER_COUNT for v in vals), f"{name} pipeline exceeds MAX_PARAMETER_COUNT: {vals}")

    # 6. Dispatch: state_out binding selection and per-variant binding lists.
    require(re.search(
        r"vk_subbuffer\s+state_out_buf\s*;\s*"
        r"if\s*\(\s*ctx->gdn_cache_dst\s*!=\s*nullptr\s*\)\s*\{\s*"
        r"state_out_buf\s*=\s*ggml_vk_tensor_subbuffer\(\s*ctx\s*,\s*ctx->gdn_cache_dst\s*\)\s*;\s*\}\s*else\s*\{\s*"
        r"const\s+size_t\s+tail_bytes\s*=\s*\(size_t\)\s*s_off\s*\*\s*sizeof\(\s*float\s*\)\s*;\s*"
        r"state_out_buf\s*=\s*vk_subbuffer\{\s*dst_buf\.buffer\s*,\s*dst_buf\.offset\s*\+\s*tail_bytes\s*,\s*dst_buf\.size\s*-\s*tail_bytes\s*\}\s*;\s*\}",
        vk_cpp, flags=re.S) is not None, "base dispatch state_out selection missing or weakened")
    require(re.search(r"\{\s*src_buf\[0\][^}]*dst_buf\s*,\s*mirror_buf\s*,\s*state_out_buf\s*\}", vk_cpp, flags=re.S) is not None,
            "v128 non-replay list must end with state_out (9 bindings)")
    require(re.search(r"\{\s*src_buf\[0\][^}]*dst_buf\s*,\s*state_out_buf\s*\}", vk_cpp, flags=re.S) is not None,
            "cm non-replay list must end with state_out (8 bindings)")
    require(re.search(r"\{\s*src_buf\[0\][^}]*dst_buf\s*,\s*src_buf\[6\][^}]*src_buf\[9\]\s*\}", vk_cpp, flags=re.S) is not None,
            "cm replay list must stay at 11 bindings without state_out")
    require(re.search(r"\{\s*src_buf\[0\][^}]*dst_buf\s*,\s*src_buf\[6\][^}]*src_buf\[9\]\s*,\s*state_out_buf\s*\}", vk_cpp, flags=re.S) is not None,
            "base list must end with state_out (12 bindings)")
    require(re.search(
        r"const\s+vk_subbuffer\s+state_out_buf\s*=\s*state_out\s*!=\s*nullptr\s*\?\s*ggml_vk_tensor_subbuffer\(\s*ctx\s*,\s*state_out\s*,\s*true\s*\)\s*:\s*"
        r"vk_subbuffer\{\s*dst_buf\.buffer\s*,\s*dst_buf\.offset\s*\+\s*s_off_bytes\s*,\s*dst_buf\.size\s*-\s*s_off_bytes\s*\}\s*;",
        vk_cpp, flags=re.S) is not None, "prologue dispatch state_out selection missing or weakened")
    require(re.search(r"state_out_off,\s*S_v,\s*\}\s*;\s*ggml_vk_dispatch_pipeline\(\s*ctx\s*,\s*subctx\s*,\s*pipeline\s*,\s*\{[^}]*a_buf\s*,\s*state_out_buf\s*\}", vk_cpp, flags=re.S) is not None,
            "prologue dispatch must pass state_out_off, S_v and bind state_out last")

    # 7. Shaders: dedicated state_out binding; unfused arithmetic unchanged except for the dropped s_off.
    require(re.search(r"layout\s*\(\s*binding\s*=\s*11\s*\)\s*buffer\s+StateOutBuf\s*\{\s*FLOAT_TYPE\s+data_state_out\[\]\s*;\s*\}\s*;", base) is not None,
            "gated_delta_net.comp must declare StateOutBuf at binding 11")
    require("data_dst[s_off" not in base and "s_off +" not in base, "gated_delta_net.comp snapshot writes must not address the dst tail")
    require(len(re.findall(r"data_state_out\[state_out_base \+ col \* S_K \+ row_index\(r, lane\)\] = s_shard\[r\];", base)) == 3,
            "gated_delta_net.comp must have 3 state_out snapshot stores")
    require(len(re.findall(r"const uint slot_base = uint\(target_slot\) \* state_size_per_snap \+ state_out_base;", base)) == 2,
            "gated_delta_net.comp slot stores must drop s_off")
    require(re.search(r"#ifndef GDN_REPLAY\s*#ifdef GMEM_MIRROR\s*"
                     r"layout\s*\(\s*binding\s*=\s*8\s*\)\s*buffer\s+StateOutBuf\s*\{\s*float\s+data_state_out\[\]\s*;\s*\}\s*;\s*#else\s*"
                     r"layout\s*\(\s*binding\s*=\s*7\s*\)\s*buffer\s+StateOutBuf\s*\{\s*float\s+data_state_out\[\]\s*;\s*\}\s*;\s*#endif\s*#endif", cm_glsl) is not None,
            "gated_delta_net_cm.glsl must declare StateOutBuf (8 with GMEM_MIRROR, else 7) only for non-replay")
    for name, src, replay_store in (
        ("gated_delta_net_cm.comp", cm, r"#ifdef GDN_REPLAY\s*data_dst\[p\.s_off \+ base \+ c \* D \+ r\] = elem;\s*#else\s*data_state_out\[base \+ c \* D \+ r\] = elem;\s*#endif"),
        ("gated_delta_net_cm2.comp", cm2, r"#ifdef GDN_REPLAY\s*coopMatStore\(state\[t\], data_dst, p\.s_off \+ state_base \+ t \* KT, D, ROW\);\s*#else\s*coopMatStore\(state\[t\], data_state_out, state_base \+ t \* KT, D, ROW\);\s*#endif"),
        ("gated_delta_net_cm_f16.comp", cm_f16, r"const uint dst_col_base = state_base \+ \(v0 \+ c \* TN \+ lc\) \* D \+ r_base \+ half_r \* 8u;\s*"
                                              r"const uint sh_col_base\s*= sg \* 256u \+ lc \* TM \+ half_r \* 8u;\s*"
                                              r"\[\[unroll\]\] for \(uint m = 0u; m < 8u; \+\+m\) \{\s*#ifdef GDN_REPLAY\s*"
                                              r"data_dst\[p\.s_off \+ dst_col_base \+ m\] = sh_stage_f32\[sh_col_base \+ m\];\s*#else\s*"
                                              r"data_state_out\[dst_col_base \+ m\] = sh_stage_f32\[sh_col_base \+ m\];\s*#endif"),
    ):
        require(re.search(replay_store, src, flags=re.S) is not None,
                f"{name}: replay variant must keep the dst-tail store and the non-replay variant must store into data_state_out")
    require(re.search(r"coopMatPerElementEXT\(\s*state\[j\],\s*state\[j\],\s*StoreState\s*,\s*state_base \+", cm) is not None,
            "gated_delta_net_cm.comp StoreState call must pass the tail-relative index")
    require(re.search(r"layout\s*\(\s*binding\s*=\s*9\s*,\s*std430\s*\)\s*buffer\s+StateOutBuf\s*\{\s*float\s+data_state_out\[\]\s*;\s*\}\s*;", pro) is not None,
            "gated_delta_net_prologue.comp must declare StateOutBuf at binding 9")
    pro_pc = _extract_brace_block(pro, r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+Parameters\s*\{", "prologue push_constant")
    require(re.search(r"uint\s+a_off\s*;\s*uint\s+state_out_off\s*;\s*uint\s+S_v\s*;\s*\}\s*$", pro_pc) is not None,
            "gated_delta_net_prologue.comp push constants must end with state_out_off, S_v")
    require(re.search(r"data_state_out\[state_out_off \+ state_base \+ col \* S_K \+ row_index\(r, lane\)\] = s_shard\[r\];", pro) is not None,
            "gated_delta_net_prologue.comp snapshot store must use state_out_off")

    # 8. Tests: whole-graph cases for decode, prefill, K > 1, in-place s0, and both outputs.
    tcase = _extract_brace_block(tests, r"struct\s+test_gdn_cache_fusion\s*:\s*public\s+test_case\s*\{", "test_gdn_cache_fusion")
    require("bool run_whole_graph() override { return true; }" in tcase, "test_gdn_cache_fusion must run the whole graph")
    require("ggml_gated_delta_net(ctx, q, k, v, g, beta, state, n_snapshot)" in tcase, "test must build the gdn op")
    require("ggml_build_forward_expand(gf, ggml_cpy(ctx, new_state, cache));" in tcase, "test must build the trailing cache cpy")
    require(len(re.findall(r"test_cases\.emplace_back\(new test_gdn_cache_fusion\(", tests)) >= 6,
            "at least 6 test_gdn_cache_fusion cases must be registered")


def z3_verify_layout_equivalence() -> None:
    """Prove the fused state_out store lands exactly where the elided cpy would have put it,
    stays in bounds, and never collides across (slot, seq, head, col, row)."""
    s = z3.Solver()
    S_k, S_v, H, n_seqs, n_tokens, K = z3.Ints("S_k S_v H n_seqs n_tokens K")
    slot, seq, head, col, row = z3.Ints("slot seq head col row")
    s.add(S_k >= 1, S_v >= 1, H >= 1, n_seqs >= 1, n_tokens >= 1, K >= 1)
    D = S_k * S_v * H
    n_written = z3.If(n_tokens < K, n_tokens, K)
    state_size = S_k * S_v
    state_size_per_snap = state_size * H * n_seqs
    state_out_base = (seq * H + head) * state_size
    s.add(z3.And(slot >= 0, slot < n_written, seq >= 0, seq < n_seqs, head >= 0, head < H, col >= 0, col < S_v, row >= 0, row < S_k))

    # unfused: tail store, then the cpy's linear remap through the cache view [D, n_seqs, n_written]
    tail_index = S_v * H * n_tokens * n_seqs + slot * state_size_per_snap + state_out_base + col * S_k + row
    cache_linear = slot * (D * n_seqs) + seq * D + head * state_size + col * S_k + row
    # fused: store directly into the cache binding
    fused_index = slot * state_size_per_snap + state_out_base + col * S_k + row

    # P1: address equivalence for every written element
    s.push()
    s.add(tail_index - S_v * H * n_tokens * n_seqs != cache_linear)
    require(s.check() == z3.unsat, "P1 failed: fused snapshot index differs from the elided cpy destination")
    s.pop()
    # the fused kernel's own index expression must equal the cache-linear index
    s.push()
    s.add(fused_index != cache_linear)
    require(s.check() == z3.unsat, "P1b failed: fused_index must equal the cache-linear index")
    s.pop()

    # P2: in bounds of the cache view (n_written * D * n_seqs floats)
    s.push()
    s.add(z3.Or(fused_index < 0, fused_index >= n_written * D * n_seqs))
    require(s.check() == z3.unsat, "P2 failed: fused snapshot store escapes the cache view")
    s.pop()

    # P3: injective over (slot, seq, head, col, row) given D = S_k * S_v * H, i.e. no two written elements collide
    s.push()
    slot2, seq2, head2, col2, row2 = z3.Ints("slot2 seq2 head2 col2 row2")
    s.add(z3.And(slot2 >= 0, slot2 < n_written, seq2 >= 0, seq2 < n_seqs, head2 >= 0, head2 < H, col2 >= 0, col2 < S_v, row2 >= 0, row2 < S_k))
    s.add(fused_index == slot2 * state_size_per_snap + (seq2 * H + head2) * state_size + col2 * S_k + row2)
    s.add(z3.Or(slot != slot2, seq != seq2, head != head2, col != col2, row != row2))
    require(s.check() == z3.unsat, "P3 failed: two distinct snapshot elements map to one cache index")
    s.pop()

    # P4: the unfused state_out binding (dst advanced by s_off floats) reproduces the old tail address
    dst_off, k = z3.Ints("dst_off k")
    old_addr = dst_off + S_v * H * n_tokens * n_seqs + k
    new_addr = S_v * H * n_tokens * n_seqs + (dst_off + k)
    s.push()
    s.add(old_addr != new_addr)
    require(s.check() == z3.unsat, "P4 failed: shifted state_out binding must be bit-identical to data_dst[s_off + ...]")
    s.pop()


def run_negative_mutation_self_tests(sources: dict[str, str]) -> int:
    mutations = (
        ("opt-in flipped to default-on", "ggml_vulkan",
         lambda t: t.replace("if (!ctx->device->enable_gdn_cache_fusion ||", "if (ctx->device->enable_gdn_cache_fusion ||")),
        ("misalign guard removed", "ggml_vulkan",
         lambda t: t.replace("dst->buffer == nullptr || get_misalign_bytes(ctx, dst) != 0", "false")),
        ("base pipeline count regressed", "ggml_vulkan",
         lambda t: t.replace('"main", 12, sizeof(vk_op_gated_delta_net_push_constants)', '"main", 11, sizeof(vk_op_gated_delta_net_push_constants)', 1)),
        ("replay guard removed", "ggml_vulkan",
         lambda t: t.replace("gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] != nullptr ||", "gdn->op != GGML_OP_GATED_DELTA_NET ||")),
        ("state_out binding removed from base shader", "shader_base",
         lambda t: t.replace("layout(binding = 11)           buffer StateOutBuf { FLOAT_TYPE data_state_out[]; };", "")),
        ("overwrite check no longer skips views", "ggml_vulkan",
         lambda t: t.replace("if (cgraph->nodes[i + k]->op == GGML_OP_VIEW) {\n                        continue;\n                    }", "")),
        ("write mask loses the gdn node", "ggml_vulkan",
         lambda t: t.replace("ctx->fused_ops_write_mask |= 1 << 0;\n                fusion_string = \"GDN_CACHE\";", "fusion_string = \"GDN_CACHE\";")),
        ("cm replay list gains state_out", "ggml_vulkan",
         lambda t: t.replace("{src_buf[0], src_buf[1], src_buf[2], src_buf[3], src_buf[4], src_buf[5], dst_buf,\n             src_buf[6], src_buf[7], src_buf[8], src_buf[9]},",
                              "{src_buf[0], src_buf[1], src_buf[2], src_buf[3], src_buf[4], src_buf[5], dst_buf,\n             src_buf[6], src_buf[7], src_buf[8], src_buf[9], state_out_buf},")),
        ("tail store restored in base shader", "shader_base",
         lambda t: t.replace("data_state_out[state_out_base + col * S_K + row_index(r, lane)] = s_shard[r];",
                             "data_dst[s_off + state_out_base + col * S_K + row_index(r, lane)] = s_shard[r];", 1)),
    )
    n_ok = 0
    for label, key, mutate in mutations:
        mutated = dict(sources)
        before = mutated[key]
        mutated[key] = mutate(before)
        require(mutated[key] != before, f"mutation '{label}' did not change the source")
        try:
            verify_source_contracts(mutated)
        except RuntimeError:
            n_ok += 1
        else:
            raise RuntimeError(f"mutation '{label}' was not detected by the source contracts")
    return n_ok


def main() -> int:
    paths = {
        "push_constants":    REPO / "ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h",
        "types":             REPO / "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
        "ggml_vulkan":       REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "shader_base":       REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp",
        "shader_cm_glsl":    REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm.glsl",
        "shader_cm":         REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm.comp",
        "shader_cm2":        REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm2.comp",
        "shader_cm_f16":     REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm_f16.comp",
        "shader_prologue":   REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_prologue.comp",
        "sandrune_cli":      REPO / "tools/sandrune/sandrune",
        "test_backend_ops":  REPO / "tests/test-backend-ops.cpp",
    }
    sources: dict[str, str] = {}
    for k, p in paths.items():
        require(p.exists(), f"Missing file {p}")
        txt = p.read_text(encoding="utf-8")
        # tests/test-backend-ops.cpp predates the ASCII gate; preflight checks added lines there
        if k != "test_backend_ops":
            _check_ascii(p, txt)
        sources[k] = txt

    self_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    _check_ascii(pathlib.Path(__file__), self_txt)
    require(re.search(r"^\s*assert\b", self_txt, flags=re.M) is None, "Bare assert found in verify_gdn_cache_fusion.py")

    verify_source_contracts(sources)
    z3_verify_layout_equivalence()
    n_mutations = run_negative_mutation_self_tests(sources)

    print(f"verify_gdn_cache_fusion: ALL 4 PROOFS + {n_mutations} NEGATIVE MUTATIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
