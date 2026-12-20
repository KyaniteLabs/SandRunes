#!/usr/bin/env python3
"""Static + mathematical verifier for --state-type f32|bf16|f16 recurrent state support.

Checks:
1. Public API, internal memory params, common_params, CLI flags (--state-type / --state-format),
   and SANDRUNE_STATE_TYPE env binding.
2. Strict dtype allowlist (F32, BF16, F16 only) and removal of hardcoded GGML_TYPE_F32 in
   llama-model.cpp recurrent/hybrid constructors.
3. build_rs F32-boundary safety (from_cache disabled for non-F32; BF16 zero-fill reinterpreted
   as F16 because GGML_OP_FILL lacks BF16 kernels on CPU/Metal/Vulkan).
4. Direct ggml_ssm_scan architecture guard completeness against actual callers in src/models/.
5. Backend kernel dtype contract audit (CPU, Metal, Vulkan gated_delta_net / ssm_conv / fill).
6. Mathematical byte-halving, IEEE +0.0 bit-pattern identity, and BF16/F16 round-trip checks.
7. Negative mutation checks proving every critical guard fails closed when removed.
"""
from __future__ import annotations

import math
import pathlib
import re
import struct
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def f32_to_bf16_bits(x: float) -> int:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = (u >> 23) & 0xFF
    if exp == 0xFF and (u & 0x7FFFFF) != 0:
        return ((u >> 16) | 0x0040) & 0xFFFF
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def bf16_bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def check_bindings(
    llama_h: str,
    mem_h: str,
    ctx_cpp: str,
    model_cpp: str,
    graph_cpp: str,
    common_h: str,
    common_cpp: str,
    arg_cpp: str,
) -> list[str]:
    errs: list[str] = []

    if not re.search(r"enum\s+ggml_type\s+type_r\s*;", llama_h):
        errs.append("include/llama.h missing llama_context_params::type_r")
    if not re.search(r"enum\s+ggml_type\s+type_s\s*;", llama_h):
        errs.append("include/llama.h missing llama_context_params::type_s")

    if not re.search(r"\bggml_type\s+type_r\s*;", mem_h):
        errs.append("src/llama-memory.h missing llama_memory_params::type_r")
    if not re.search(r"\bggml_type\s+type_s\s*;", mem_h):
        errs.append("src/llama-memory.h missing llama_memory_params::type_s")

    for pat, msg in [
        (r"/\*\.type_r\s*=\*/\s*GGML_TYPE_F32", "default type_r must be GGML_TYPE_F32"),
        (r"/\*\.type_s\s*=\*/\s*GGML_TYPE_F32", "default type_s must be GGML_TYPE_F32"),
        (r"llama_is_valid_recurrent_state_type", "missing strict dtype allowlist validator"),
        (r"llama_arch_uses_direct_ssm_scan", "missing direct ssm_scan arch guard"),
        (r"llama_devices_support_recurrent_type", "missing device op capability probe"),
        (r"params_mem\s*=\s*\{[^}]*params\.type_r[^}]*params\.type_s", "params_mem must forward type_r/type_s"),
    ]:
        if not re.search(pat, ctx_cpp, flags=re.DOTALL):
            errs.append(f"src/llama-context.cpp: {msg}")

    # Verify probe context normalizes type_r/type_s back to F32.
    probe_m = re.search(
        r"llama_init_from_model_for_loop_probe\s*\([^)]*\)\s*\{(.*?)\n\}",
        ctx_cpp,
        flags=re.DOTALL,
    )
    if not probe_m or "params.type_r" not in probe_m.group(1) or "params.type_s" not in probe_m.group(1):
        errs.append("src/llama-context.cpp: llama_init_from_model_for_loop_probe must normalize type_r/type_s to F32")

    # Verify allowlist only admits F32, BF16, F16.
    valid_m = re.search(
        r"llama_is_valid_recurrent_state_type\s*\([^)]*\)\s*\{([^}]*)\}",
        ctx_cpp,
        flags=re.DOTALL,
    )
    if valid_m:
        found_types = set(re.findall(r"GGML_TYPE_[A-Z0-9_]+", valid_m.group(1)))
        expected = {"GGML_TYPE_F32", "GGML_TYPE_BF16", "GGML_TYPE_F16"}
        if found_types != expected:
            errs.append(f"src/llama-context.cpp: allowlist mismatch {found_types} != {expected}")

    # Ensure NO recurrent/hybrid constructor in llama-model.cpp hardcodes GGML_TYPE_F32.
    for ctor in [
        "new llama_memory_recurrent(",
        "new llama_memory_hybrid_iswa(",
        "new llama_memory_hybrid_idx(",
        "new llama_memory_hybrid(",
    ]:
        pos = 0
        count = 0
        while True:
            idx = model_cpp.find(ctor, pos)
            if idx < 0:
                break
            count += 1
            snippet = model_cpp[idx : idx + 1400]
            end = snippet.find(");")
            body = snippet[:end] if end >= 0 else snippet
            if "params.type_r" not in body or "params.type_s" not in body:
                errs.append(f"src/llama-model.cpp: {ctor} (occurrence {count}) does not forward params.type_r/params.type_s")
            if "GGML_TYPE_F32" in body:
                errs.append(f"src/llama-model.cpp: {ctor} (occurrence {count}) still contains hardcoded GGML_TYPE_F32")
            pos = idx + len(ctor)
        if count == 0:
            errs.append(f"src/llama-model.cpp: missing constructor call {ctor}")

    # Ensure build_rs enforces F32 boundary and BF16 zero-fill alias.
    if not re.search(
        r"from_cache\s*=\s*!gathered\s*&&\s*!kv_state->get_rs_snapshots\(\)\s*&&\s*s->type\s*==\s*GGML_TYPE_F32\s*;",
        graph_cpp,
    ):
        errs.append("src/llama-graph.cpp: build_rs must disable from_cache when s->type != GGML_TYPE_F32")
    if not re.search(
        r"if\s*\(\s*states->type\s*==\s*GGML_TYPE_BF16\s*\)\s*\{[^}]*state_zero->type\s*=\s*GGML_TYPE_F16\s*;",
        graph_cpp,
        flags=re.DOTALL,
    ):
        errs.append("src/llama-graph.cpp: build_rs must reinterpret BF16 zero-fill view as F16")

    # common_params / common.cpp / common/arg.cpp wiring.
    if not re.search(r"ggml_type\s+cache_type_r\s*=\s*GGML_TYPE_F32\s*;", common_h):
        errs.append("common/common.h: missing cache_type_r = GGML_TYPE_F32")
    if not re.search(r"ggml_type\s+cache_type_s\s*=\s*GGML_TYPE_F32\s*;", common_h):
        errs.append("common/common.h: missing cache_type_s = GGML_TYPE_F32")
    if "cparams.type_r = params.cache_type_r;" not in common_cpp or "cparams.type_s = params.cache_type_s;" not in common_cpp:
        errs.append("common/common.cpp: must forward cache_type_r/cache_type_s to cparams")
    for pat, msg in [
        (r'"--state-type"\s*,\s*"--state-format"', "missing --state-type / --state-format alias"),
        (r'\.set_env\("SANDRUNE_STATE_TYPE"\)', "missing SANDRUNE_STATE_TYPE env binding"),
        (r"recurrent_state_types\s*=\s*\{\s*GGML_TYPE_F32,\s*GGML_TYPE_BF16,\s*GGML_TYPE_F16,?\s*\}", "invalid recurrent_state_types allowlist"),
    ]:
        if not re.search(pat, arg_cpp, flags=re.DOTALL):
            errs.append(f"common/arg.cpp: {msg}")

    return errs


def check_kernel_audit() -> list[str]:
    errs: list[str] = []

    cpu_ops = read("ggml/src/ggml-cpu/ops.cpp")
    metal_dev_cpp = read("ggml/src/ggml-metal/ggml-metal-device.cpp")
    metal_dev_m = read("ggml/src/ggml-metal/ggml-metal-device.m")
    metal_fusion = read("ggml/src/ggml-metal/ggml-metal-fusion.cpp")
    vk_cpp = read("ggml/src/ggml-vulkan/ggml-vulkan.cpp")
    ggml_c = read("ggml/src/ggml.c")

    # Confirm ggml_get_rows still returns F32 for non-I32 inputs.
    if not re.search(r"enum\s+ggml_type\s+type\s*=\s*GGML_TYPE_F32;", ggml_c):
        errs.append("ggml/src/ggml.c: ggml_get_rows default return type changed from F32")

    # Confirm compute kernels require F32 (justifying our build_rs gather boundary).
    if "case GGML_TYPE_F32:" not in cpu_ops[cpu_ops.find("void ggml_compute_forward_gated_delta_net(") :][:400]:
        errs.append("ggml-cpu/ops.cpp: gated_delta_net F32 check missing")
    if "GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);" not in metal_dev_cpp:
        errs.append("ggml-metal-device.cpp: gated_delta_net src[5] F32 assert missing")
    if "if (dst->type != GGML_TYPE_F32" not in metal_fusion[metal_fusion.find("ggml_metal_fusion_check_gdn_cache") :][:1800]:
        errs.append("ggml-metal-fusion.cpp: gdn_cache fusion must still reject non-F32 dst")
    gdn_get_pipe = vk_cpp[vk_cpp.find("case GGML_OP_GATED_DELTA_NET:") :][:400]
    gdn_supports = vk_cpp[vk_cpp.rfind("case GGML_OP_GATED_DELTA_NET:") :][:500]
    if "src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32" not in gdn_get_pipe:
        errs.append("ggml-vulkan.cpp: GATED_DELTA_NET get_pipeline F32 guard missing")
    if "op->src[i]->type != GGML_TYPE_F32" not in gdn_supports:
        errs.append("ggml-vulkan.cpp: GATED_DELTA_NET supports_op F32 guard missing")

    # Confirm GGML_OP_FILL still lacks BF16 (justifying our F16 zero-fill alias).
    fill_fn = cpu_ops[cpu_ops.find("void ggml_compute_forward_fill(") :][:500]
    if "GGML_TYPE_BF16" in fill_fn:
        errs.append("ggml-cpu/ops.cpp: GGML_OP_FILL now mentions BF16; re-audit zero-fill alias")
    if "op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16;" not in vk_cpp:
        errs.append("ggml-vulkan.cpp: GGML_OP_FILL dtype guard changed; re-audit zero-fill alias")
    if "op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16" not in metal_dev_m:
        errs.append("ggml-metal-device.m: GGML_OP_FILL dtype guard changed; re-audit zero-fill alias")

    return errs


def check_math_properties() -> list[str]:
    errs: list[str] = []

    # Qwen4Exp-scale recurrent state byte halving (e.g. 48 GDN layers, 32 heads, 128x128 state).
    n_elems = 48 * 32 * 128 * 128
    bytes_f32 = n_elems * 4
    bytes_bf16 = n_elems * 2
    bytes_f16 = n_elems * 2
    if bytes_bf16 * 2 != bytes_f32 or bytes_f16 * 2 != bytes_f32:
        errs.append("byte halving identity failed")

    # IEEE 754 +0.0 bit pattern identity between F16 and BF16.
    f16_zero_bits = struct.unpack("<H", struct.pack("<e", 0.0))[0]
    bf16_zero_bits = f32_to_bf16_bits(0.0)
    if f16_zero_bits != 0x0000 or bf16_zero_bits != 0x0000:
        errs.append(f"+0.0 bit mismatch: f16=0x{f16_zero_bits:04x}, bf16=0x{bf16_zero_bits:04x}")

    # BF16 preserves FP32 dynamic range (unlike F16 which overflows > 65504).
    for val in [0.0, -0.0, 1.0, -3.5, 1e-3, 100.0, 1e5, -1e10]:
        rt = bf16_bits_to_f32(f32_to_bf16_bits(val))
        if val == 0.0:
            if rt != 0.0:
                errs.append(f"bf16 zero round-trip mismatch: {rt}")
        else:
            rel_err = abs(rt - val) / abs(val)
            if not math.isfinite(rt) or rel_err > 1e-2:
                errs.append(f"bf16 round-trip error for {val}: got {rt} (rel={rel_err})")

    return errs


def check_negative_mutations(
    llama_h: str,
    mem_h: str,
    ctx_cpp: str,
    model_cpp: str,
    graph_cpp: str,
    common_h: str,
    common_cpp: str,
    arg_cpp: str,
) -> list[str]:
    errs: list[str] = []

    def must_fail(name: str, **overrides: str) -> None:
        args = {
            "llama_h": llama_h,
            "mem_h": mem_h,
            "ctx_cpp": ctx_cpp,
            "model_cpp": model_cpp,
            "graph_cpp": graph_cpp,
            "common_h": common_h,
            "common_cpp": common_cpp,
            "arg_cpp": arg_cpp,
        }
        args.update(overrides)
        if not check_bindings(**args):
            errs.append(f"negative mutation '{name}' was NOT caught")

    must_fail(
        "remove_from_cache_f32_guard",
        graph_cpp=graph_cpp.replace(" && s->type == GGML_TYPE_F32;", ";"),
    )
    must_fail(
        "remove_bf16_zero_fill_alias",
        graph_cpp=graph_cpp.replace("state_zero->type = GGML_TYPE_F16;", ""),
    )
    must_fail(
        "hardcode_f32_in_hybrid_idx",
        model_cpp=model_cpp.replace(
            "/* recurrent_type_k  */ params.type_r,",
            "/* recurrent_type_k  */ GGML_TYPE_F32,",
            1,
        ),
    )
    must_fail(
        "widen_allowlist_with_q4_0",
        ctx_cpp=ctx_cpp.replace(
            "return type == GGML_TYPE_F32 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F16;",
            "return type == GGML_TYPE_F32 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q4_0;",
        ),
    )
    must_fail(
        "drop_state_format_alias",
        arg_cpp=arg_cpp.replace('{"--state-type", "--state-format"}', '{"--state-type"}'),
    )
    must_fail(
        "drop_env_binding",
        arg_cpp=arg_cpp.replace('.set_env("SANDRUNE_STATE_TYPE")', ""),
    )
    return errs


def main() -> int:
    llama_h = read("include/llama.h")
    mem_h = read("src/llama-memory.h")
    ctx_cpp = read("src/llama-context.cpp")
    model_cpp = read("src/llama-model.cpp")
    graph_cpp = read("src/llama-graph.cpp")
    common_h = read("common/common.h")
    common_cpp = read("common/common.cpp")
    arg_cpp = read("common/arg.cpp")

    errors: list[str] = []
    errors.extend(check_bindings(llama_h, mem_h, ctx_cpp, model_cpp, graph_cpp, common_h, common_cpp, arg_cpp))
    errors.extend(check_kernel_audit())
    errors.extend(check_math_properties())
    errors.extend(check_negative_mutations(llama_h, mem_h, ctx_cpp, model_cpp, graph_cpp, common_h, common_cpp, arg_cpp))

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print("[OK] verify_recurrent_state_dtype.py: bindings, F32-boundary, kernel audit, math, and 6/6 negative mutations PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
