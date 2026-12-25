#!/usr/bin/env python3
"""Static-contract, ASCII, safety-guard, and negative-mutation verifier for KE-03 prefill fusion."""

from __future__ import annotations

import pathlib
import re
import sys


REPO = pathlib.Path(__file__).resolve().parents[3]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _check_ascii(label: str, text: str) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        for ch in line:
            if ord(ch) > 127:
                raise RuntimeError(f"Non-ASCII character {repr(ch)} at {label}:{lineno}")


def verify_contracts(sources: dict[str, str]) -> None:
    hdr_raw = sources["header"]
    types_raw = sources["types"]
    vk_raw = sources["ggml_vulkan"]
    test_raw = sources["test_cpp"]
    cmake_raw = sources["tests_cmake"]

    hdr = _strip_cpp_comments(hdr_raw)
    types = _strip_cpp_comments(types_raw)
    vk = _strip_cpp_comments(vk_raw)
    test = _strip_cpp_comments(test_raw)

    # 1. Strictly ASCII in all KE-03 files.
    _check_ascii("ggml-vulkan-prefill-fusion.h", hdr_raw)
    _check_ascii("test-vk-prefill-fusion.cpp", test_raw)

    # 2. Zero forbidden calls in KE-03 header and test.
    for label, stripped in (("ggml-vulkan-prefill-fusion.h", hdr), ("test-vk-prefill-fusion.cpp", test)):
        require(re.search(r"\bassert\s*\(", stripped) is None, f"Raw assert() found in {label}")
        require(re.search(r"\b(?:setenv|unsetenv)\s*\(", stripped) is None, f"setenv/unsetenv found in {label}")
        require(
            re.search(r"\b(?:atoi|stoi|stoul)\s*\(|\bstrtof\s*\([^,]+,\s*nullptr\s*\)", stripped) is None,
            f"Unguarded numeric parse found in {label}",
        )

    # 3. Header guard, API symbols, and reject reasons.
    require("#pragma once" in hdr, "Missing #pragma once in ggml-vulkan-prefill-fusion.h")
    for sym in (
        "ggml_vk_can_fuse_prefill_siblings",
        "ggml_vk_plan_prefill_fusion_groups",
        "ggml_vk_prefill_groups_non_overlapping",
        "ggml_vk_prefill_estimate_shmem_bytes",
        "ggml_vk_prefill_ranges_overlap",
        "GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N = 2u",
        "GGML_VK_PREFILL_FUSION_MAX_SIBLINGS = 3u",
    ):
        require(sym in re.sub(r"\s+", " ", hdr), f"Missing required symbol or constant: {sym}")

    for reason in (
        "DISABLED_BY_ENV",
        "DISABLE_FUSION_FLAG",
        "INVALID_ARITY",
        "NOT_MUL_MAT",
        "NON_CONTIGUOUS",
        "HAS_BIAS_OR_SCALE",
        "HAS_HADAMARD_HINT",
        "UNSUPPORTED_QUANT_BF16",
        "UNSUPPORTED_QUANT_OTHER",
        "DECODE_OR_BELOW_MIN_N",
        "NON_UNIT_BATCH_DIMS",
        "MISMATCHED_SRC1",
        "MISMATCHED_N",
        "MISMATCHED_TYPE",
        "MISMATCHED_K",
        "INVALID_DIMENSIONS",
        "DUPLICATE_NODE_ID",
        "OUTPUT_ALIAS",
        "INPUT_OUTPUT_ALIAS",
        "SHMEM_BUDGET_EXCEEDED",
        "SLOT_LIMIT_EXCEEDED",
        "VENDOR_TURING_OPTIN_REQUIRED",
        "VENDOR_HONEYKRISP_UNSAFE_QUANT",
        "VENDOR_HONEYKRISP_AGX_TILE_GUARD",
    ):
        require(reason in hdr, f"Missing reject reason {reason}")

    # 4. Falsification guards in header.
    hdr_norm = re.sub(r"\s+", " ", hdr)
    require("if (!policy.enabled)" in hdr_norm, "Master opt-in gate missing")
    require("if (policy.disable_fusion)" in hdr_norm, "disable_fusion gate missing")
    require("GGML_TYPE_BF16" in hdr_norm and "UNSUPPORTED_QUANT_BF16" in hdr_norm,
            "BF16 rejection guard missing")
    require(
        "policy.vendor_id == GGML_VK_PREFILL_VENDOR_NVIDIA && policy.is_turing && count == 3u && !policy.allow_turing_qkv_optin"
        in hdr_norm,
        "NVIDIA Turing QKV opt-in guard missing or weakened",
    )
    require(
        "policy.is_honeykrisp && policy.request_phased_b_split && is_k_q45" in hdr_norm,
        "Honeykrisp Q4_K/Q5_K phased B-split guard missing",
    )
    require(
        "policy.is_agx && policy.request_mmid_batch && is_k_q45" in hdr_norm,
        "AGX Q4_K/Q5_K MMID_BATCH guard missing",
    )
    require(
        "if (buf_a == 0u || buf_b == 0u) { return true; }" in hdr_norm,
        "Unresolved buffer id must fail closed",
    )
    require(
        "const uint32_t required_slots = 2u * arity + 1u;" in hdr_norm,
        "Storage buffer slot count check missing",
    )
    require(
        "const bool hk_agx_capped = policy.is_honeykrisp && policy.is_agx;" in hdr_norm
        and "std::min<uint32_t>(policy.max_shmem_bytes, 32768u)" in hdr_norm,
        "Honeykrisp AGX 32 KiB cap guard missing",
    )
    require(
        "std::max<uint32_t>(GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N, policy.min_prefill_n)" in hdr_norm,
        "Decode n==1 clamp (min_prefill_n >= 2) missing",
    )

    # 5. Vulkan device flags default strictly false (opt-in).
    require(
        re.search(r"\bbool\s+enable_prefill_qkv_gateup\s*=\s*false\s*;", types) is not None,
        "enable_prefill_qkv_gateup must default to false in ggml-vulkan-types.h",
    )
    require(
        re.search(r"\bbool\s+enable_prefill_qkv_turing\s*=\s*false\s*;", types) is not None,
        "enable_prefill_qkv_turing must default to false in ggml-vulkan-types.h",
    )

    # 6. Vulkan backend wiring contracts.
    require('#include "ggml-vulkan-prefill-fusion.h"' in vk,
            "ggml-vulkan.cpp must include ggml-vulkan-prefill-fusion.h")
    require(
        re.search(
            r'device->enable_prefill_qkv_gateup\s*=\s*ggml_vk_parse_bool_env\("GGML_VK_ENABLE_PREFILL_QKV_GATEUP"\)\s*==\s*1\s*;',
            vk,
            flags=re.S,
        ) is not None,
        "GGML_VK_ENABLE_PREFILL_QKV_GATEUP strict == 1 opt-in parsing missing",
    )
    require(
        re.search(
            r'device->enable_prefill_qkv_turing\s*=\s*ggml_vk_parse_bool_env\("GGML_VK_ENABLE_PREFILL_QKV_TURING"\)\s*==\s*1\s*;',
            vk,
            flags=re.S,
        ) is not None,
        "GGML_VK_ENABLE_PREFILL_QKV_TURING strict == 1 opt-in parsing missing",
    )
    require(
        "if (ctx->device->enable_prefill_qkv_gateup && !ctx->device->disable_fusion)" in vk,
        "ggml_vk_graph_optimize prefill block must be strictly gated on enable_prefill_qkv_gateup && !disable_fusion",
    )
    require("ggml_vk_plan_prefill_fusion_groups(pf_win, avail, pf_policy)" in vk,
            "ggml_vk_graph_optimize must call ggml_vk_plan_prefill_fusion_groups")
    require("pf_policy.request_phased_b_split   = false;" in vk,
            "ggml_vk_graph_optimize must keep request_phased_b_split = false")
    require("pf_policy.request_mmid_batch       = false;" in vk,
            "ggml_vk_graph_optimize must keep request_mmid_batch = false")

    # 7. Ensure existing Turing decode QKV opt-in was not broken.
    require(
        "if (ggml_vk_is_nvidia_turing_fused_mmv_eligible(device)) {" in vk
        and "return false;" in vk,
        "Existing Turing decode QKV opt-in check missing in ggml-vulkan.cpp",
    )

    # 8. CMake registration and test coverage.
    require("test-vk-prefill-fusion.cpp" in cmake_raw,
            "tests/CMakeLists.txt must register test-vk-prefill-fusion.cpp")
    for tok in (
        "test_basic_qkv_and_gateup",
        "test_structural_and_dtype_rejections",
        "test_aliasing_and_resource_guards",
        "test_vendor_falsification_guards",
        "test_randomized_dag_grouping_1000",
    ):
        require(tok in test, f"tests/test-vk-prefill-fusion.cpp missing {tok}")


def run_negative_mutations(base_sources: dict[str, str]) -> int:
    mutations: list[tuple[str, str, str, str]] = [
        ("types", "bool enable_prefill_qkv_gateup = false;", "bool enable_prefill_qkv_gateup = true;",
         "default_prefill_gateup_true"),
        ("types", "bool enable_prefill_qkv_turing = false;", "bool enable_prefill_qkv_turing = true;",
         "default_prefill_turing_true"),
        ("header", "if (!policy.enabled)", "if (false && !policy.enabled)",
         "master_optin_bypass"),
        ("header", "count == 3u && !policy.allow_turing_qkv_optin", "count == 3u && false",
         "turing_qkv_guard_bypass"),
        ("header", "policy.is_honeykrisp && policy.request_phased_b_split && is_k_q45",
         "false && policy.is_honeykrisp", "honeykrisp_phased_b_split_bypass"),
        ("header", "policy.is_agx && policy.request_mmid_batch && is_k_q45",
         "false && policy.is_agx", "agx_mmid_batch_bypass"),
        ("header", "if (buf_a == 0u || buf_b == 0u) {\n        return true;\n    }",
         "if (buf_a == 0u || buf_b == 0u) {\n        return false;\n    }", "unresolved_buf_fail_open"),
        ("header", "GGML_TYPE_BF16 || n.type_b == GGML_TYPE_BF16 || n.type_d == GGML_TYPE_BF16",
         "GGML_TYPE_COUNT", "bf16_guard_removed"),
        ("header", "std::max<uint32_t>(GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N, policy.min_prefill_n)",
         "policy.min_prefill_n", "decode_min_n_clamp_removed"),
        ("ggml_vulkan", 'ggml_vk_parse_bool_env("GGML_VK_ENABLE_PREFILL_QKV_GATEUP") == 1;',
         'ggml_vk_parse_bool_env("GGML_VK_ENABLE_PREFILL_QKV_GATEUP") != 0;', "env_parsing_weakened"),
        ("ggml_vulkan", "if (ctx->device->enable_prefill_qkv_gateup && !ctx->device->disable_fusion)",
         "if (!ctx->device->disable_fusion)", "graph_opt_unconditional"),
        ("ggml_vulkan", "pf_policy.request_phased_b_split   = false;",
         "pf_policy.request_phased_b_split   = true;", "graph_opt_phased_b_split_enabled"),
        ("ggml_vulkan", "pf_policy.request_mmid_batch       = false;",
         "pf_policy.request_mmid_batch       = true;", "graph_opt_mmid_batch_enabled"),
    ]
    for key, old, new, label in mutations:
        mut = dict(base_sources)
        if old not in mut[key]:
            raise LookupError(f"Mutation anchor missing for {label} in {key}")
        mut[key] = mut[key].replace(old, new, 1)
        rejected = False
        try:
            verify_contracts(mut)
        except RuntimeError:
            rejected = True
        require(rejected, f"Negative mutation {label} escaped verify_contracts!")
    return len(mutations)


def main() -> int:
    paths = {
        "header":      REPO / "ggml/src/ggml-vulkan/ggml-vulkan-prefill-fusion.h",
        "types":       REPO / "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
        "ggml_vulkan": REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "test_cpp":    REPO / "tests/test-vk-prefill-fusion.cpp",
        "tests_cmake": REPO / "tests/CMakeLists.txt",
    }
    sources: dict[str, str] = {}
    for k, p in paths.items():
        require(p.exists(), f"Missing file {p}")
        sources[k] = p.read_text(encoding="utf-8")

    self_txt = pathlib.Path(__file__).read_text(encoding="utf-8")
    _check_ascii("verify_prefill_fusion.py", self_txt)
    require(re.search(r"^\s*assert\b", self_txt, flags=re.M) is None,
            "Bare assert found in verify_prefill_fusion.py")

    verify_contracts(sources)
    n_mut = run_negative_mutations(sources)
    print(f"verify_prefill_fusion: ALL CONTRACTS + {n_mut} NEGATIVE MUTATIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
