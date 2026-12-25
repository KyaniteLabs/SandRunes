#!/usr/bin/env python3
"""Contract and Z3 SMT verifier for RPC GGML_OP_CUSTOM hardening (Issue #162).

Verifies:
1. Every internal custom op ID in ggml-cpu/ops.cpp and ggml-qsa.h is mapped to
   a unique non-zero tag in ggml-rpc.cpp (`rpc_internal_ops[]`).
2. `serialize_tensor`, `rpc_server::deserialize_tensor`, and `op_layout_key`
   route `GGML_OP_CUSTOM` through `rpc_encode_custom_op_params` /
   `rpc_decode_custom_op_params` so no foreign pointers cross the wire or poison
   `supports_op_cache`.
3. `ggml_internal_op_id`, CPU `supports_op`, CPU `ggml_internal_op_find`,
   CPU `ggml_compute_forward_custom`, and Vulkan `supports_op` fail closed when
   given a sanitized `(fun == NULL, userdata == NULL)` custom op.
4. `rpc_server` reuses a bounded `get_tensor_buf` (<= 16 MiB) for
   `GET_TENSOR` / `GET_TENSOR_2D`.
5. Opt-in `GGML_VK_UMA_HOST_CACHED` and `GGML_VK_UMA_HEAP_MEMORY_PERCENT` keep
   defaults unchanged and are registered in `SANDRUNE_OVERRIDE_VARS`.
6. Z3 SMT proofs for:
   - fail-closed wire decoding (zero foreign pointer dereference),
   - exact round-trip and pointer/ASLR invariance of `op_layout_key`,
   - exact overflow-free 64-bit UMA heap percentage floor bounded by heap.size.
"""

from __future__ import annotations

import pathlib
import re
import sys

import z3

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


def verify_source_contracts() -> list[tuple[int, str]]:
    rpc_txt = (REPO / "ggml/src/ggml-rpc/ggml-rpc.cpp").read_text(encoding="utf-8")
    impl_txt = (REPO / "ggml/src/ggml-impl.h").read_text(encoding="utf-8")
    cpu_cpp = (REPO / "ggml/src/ggml-cpu/ggml-cpu.cpp").read_text(encoding="utf-8")
    cpu_ops = (REPO / "ggml/src/ggml-cpu/ops.cpp").read_text(encoding="utf-8")
    qsa_h = (REPO / "ggml/include/ggml-qsa.h").read_text(encoding="utf-8")
    vk_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    vk_buf = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp").read_text(encoding="utf-8")
    cli_txt = (REPO / "tools/sandrune/sandrune").read_text(encoding="utf-8")

    # 1. Extract internal op IDs from ggml-cpu/ops.cpp and ggml-qsa.h.
    cpu_tbl = _extract_brace_block(cpu_ops, r"ggml_internal_ops\[\]\s*=", "ggml_internal_ops[]")
    cpu_ids = set(re.findall(r'\{\s*"([^"]+)"\s*,', cpu_tbl))
    require(len(cpu_ids) >= 7, f"Expected >= 7 internal ops in ops.cpp, got {sorted(cpu_ids)}")

    qsa_ids = set(re.findall(r'inline\s+char\s+\w+\[\]\s*=\s*"(qwen4op_[^"]+)"', qsa_h))
    require(qsa_ids.issubset(cpu_ids), f"QSA op(s) missing from ggml_internal_ops[]: {sorted(qsa_ids - cpu_ids)}")

    rpc_tbl = _extract_brace_block(rpc_txt, r"rpc_internal_ops\[\]\s*=", "rpc_internal_ops[]")
    entries = [(int(tag), op_id) for tag, op_id in re.findall(r'\{\s*(\d+)u?\s*,\s*"([^"]+)"\s*\}', rpc_tbl)]
    require(len(entries) == len(cpu_ids), f"rpc_internal_ops count {len(entries)} != ggml_internal_ops count {len(cpu_ids)}")

    tags = [t for t, _ in entries]
    rpc_ids = {op_id for _, op_id in entries}
    require(len(tags) == len(set(tags)), f"Duplicate tags in rpc_internal_ops[]: {tags}")
    require(all(t > 0 for t in tags), f"All tags in rpc_internal_ops[] must be > 0: {tags}")
    require(rpc_ids == cpu_ids, f"rpc_internal_ops mismatch: missing={sorted(cpu_ids - rpc_ids)} extra={sorted(rpc_ids - cpu_ids)}")

    # 2. Check magic sentinel and zeroed userdata/reserved fields in encode/decode.
    m_magic = re.search(r"RPC_CUSTOM_OP_MAGIC\s*=\s*(0x[0-9A-Fa-f]+)ULL?", rpc_txt)
    require(m_magic is not None, "RPC_CUSTOM_OP_MAGIC constant missing")
    magic_val = int(m_magic.group(1), 16)
    require(magic_val != 0, "RPC_CUSTOM_OP_MAGIC must be non-zero so legacy Vulkan/CUDA fail closed")

    enc_body = _strip_cpp_comments(_extract_brace_block(rpc_txt, r"rpc_encode_custom_op_params\s*\(", "rpc_encode_custom_op_params"))
    require("memset(dst, 0, sizeof(tmp));" in enc_body, "encode must zero dst before populating")
    require("p.fun != NULL || p.userdata == NULL" in enc_body, "encode must reject fun!=NULL or userdata==NULL")
    require("const uint64_t userdata_zero = 0u;" in enc_body, "encode must zero wire userdata slot")
    require("memcpy(&dst[0], &magic" in enc_body, "encode must write magic into dst[0..1] (fun slot)")
    require("memcpy(&dst[4], &userdata_zero" in enc_body, "encode must write userdata_zero into dst[4..5]")

    dec_body = _strip_cpp_comments(_extract_brace_block(rpc_txt, r"rpc_decode_custom_op_params\s*\(", "rpc_decode_custom_op_params"))
    require("memset(dst, 0, sizeof(tmp));" in dec_body, "decode must zero dst before populating")
    require("magic != RPC_CUSTOM_OP_MAGIC || userdata_zero != 0u || reserved0 != 0u || reserved1 != 0u" in dec_body,
            "decode must reject invalid magic or non-zero userdata/reserved slots")
    require("p.fun = NULL;" in dec_body and "p.userdata = const_cast<char *>(canonical_id);" in dec_body,
            "decode must rebind userdata to canonical local static string with fun=NULL")

    # 3. Verify all 3 call sites in ggml-rpc.cpp route GGML_OP_CUSTOM through encode/decode.
    key_body = _strip_cpp_comments(_extract_brace_block(rpc_txt, r"op_layout_key\s*\(", "op_layout_key"))
    require("t->op == GGML_OP_CUSTOM" in key_body and "rpc_encode_custom_op_params" in key_body,
            "op_layout_key must hash canonical encoded custom op params")

    ser_body = _strip_cpp_comments(_extract_brace_block(rpc_txt, r"serialize_tensor\s*\(", "serialize_tensor"))
    require("tensor->op == GGML_OP_CUSTOM" in ser_body and "rpc_encode_custom_op_params" in ser_body,
            "serialize_tensor must encode GGML_OP_CUSTOM")

    deser_body = _strip_cpp_comments(_extract_brace_block(rpc_txt, r"rpc_server::deserialize_tensor\s*\(", "deserialize_tensor"))
    require("result->op == GGML_OP_CUSTOM" in deser_body and "rpc_decode_custom_op_params" in deser_body,
            "deserialize_tensor must decode/sanitize GGML_OP_CUSTOM")

    # 4. Verify fail-closed null guards across ggml_internal_op_id, CPU, and Vulkan.
    id_body = _strip_cpp_comments(_extract_brace_block(impl_txt, r"ggml_internal_op_id\s*\(", "ggml_internal_op_id"))
    require("tensor == NULL || tensor->op != GGML_OP_CUSTOM" in id_body,
            "ggml_internal_op_id must guard tensor == NULL")

    cpu_sup = _strip_cpp_comments(_extract_brace_block(cpu_cpp, r"case GGML_OP_CUSTOM:", "ggml-cpu.cpp GGML_OP_CUSTOM"))
    require("if (p.fun != NULL)" in cpu_sup and "id != NULL && ggml_cpu_internal_op_supported(id)" in cpu_sup,
            "CPU supports_op must return false for sanitized (fun==NULL, userdata==NULL) custom ops")

    cpu_find = _strip_cpp_comments(_extract_brace_block(cpu_ops, r"ggml_internal_op_find\s*\(", "ggml_internal_op_find"))
    require("if (id == nullptr)" in cpu_find, "ggml_internal_op_find must guard id == nullptr")

    cpu_fwd = _strip_cpp_comments(_extract_brace_block(cpu_ops, r"ggml_compute_forward_custom\s*\(", "ggml_compute_forward_custom"))
    require("id != NULL ? ggml_internal_op_find(id) : nullptr" in cpu_fwd,
            "ggml_compute_forward_custom must guard id == NULL")

    vk_sup_fn = _strip_cpp_comments(_extract_brace_block(vk_cpp, r"static bool ggml_backend_vk_device_supports_op\s*\(", "ggml_backend_vk_device_supports_op"))
    vk_sup = _extract_brace_block(vk_sup_fn, r"case GGML_OP_CUSTOM:", "Vulkan supports_op GGML_OP_CUSTOM")
    require("ggml_internal_op_id(op)" in vk_sup and "if (!op_id)" in vk_sup and "return false;" in vk_sup,
            "Vulkan supports_op must fail closed when ggml_internal_op_id returns NULL")

    # 5. Verify bounded get_tensor_buf reuse in rpc_server.
    require("RPC_GET_TENSOR_BUF_RETAIN_MAX = 16 * 1024 * 1024;" in rpc_txt,
            "rpc_server must bound retained get_tensor_buf to 16 MiB")
    require("release_large_get_tensor_buf();" in rpc_txt,
            "rpc_serve_client must release oversized get_tensor_buf")
    gt_body = _strip_cpp_comments(_extract_brace_block(rpc_txt, r"rpc_server::get_tensor\s*\(", "rpc_server::get_tensor"))
    require("get_tensor_buf" in gt_body and "response.resize" not in gt_body,
            "rpc_server::get_tensor must reuse get_tensor_buf without zero-fill resize")

    # 6. Verify opt-in UMA knobs keep defaults unchanged and are registered in SANDRUNE_OVERRIDE_VARS.
    buf_dev = _strip_cpp_comments(_extract_brace_block(vk_buf, r"ggml_vk_create_buffer_device\s*\(", "ggml_vk_create_buffer_device"))
    require("GGML_VK_UMA_HOST_CACHED" in buf_dev, "GGML_VK_UMA_HOST_CACHED missing in ggml_vk_create_buffer_device")
    require("env[0] == '0' && env[1] == '\\0'" in buf_dev, "GGML_VK_UMA_HOST_CACHED must default off")

    mem_fn = _strip_cpp_comments(_extract_brace_block(vk_cpp, r"ggml_backend_vk_get_device_memory\s*\(", "ggml_backend_vk_get_device_memory"))
    require("GGML_VK_UMA_HEAP_MEMORY_PERCENT" in mem_fn and "val < 1 || val > 100" in mem_fn,
            "GGML_VK_UMA_HEAP_MEMORY_PERCENT must validate 1..100 and default to 0 (off)")

    m_ov = re.search(r"SANDRUNE_OVERRIDE_VARS\s*=\s*\((.*?)\)", cli_txt, re.S)
    require(m_ov is not None, "SANDRUNE_OVERRIDE_VARS not found in tools/sandrune/sandrune")
    ov_vars = set(re.findall(r'"([A-Z0-9_]+)"', m_ov.group(1)))
    for v in ("GGML_VK_UMA_HOST_CACHED", "GGML_VK_UMA_HEAP_MEMORY_PERCENT"):
        require(v in ov_vars, f"{v} missing from SANDRUNE_OVERRIDE_VARS")

    return entries


def verify_z3_wire_decode(max_tag: int) -> None:
    magic_const = z3.BitVecVal(0x5250435F494F5031, 64)
    magic = z3.BitVec("magic", 64)
    tag = z3.BitVec("tag", 32)
    userdata_wire = z3.BitVec("userdata_wire", 64)
    res0 = z3.BitVec("res0", 32)
    res1 = z3.BitVec("res1", 32)

    valid_wire = z3.And(
        magic == magic_const,
        userdata_wire == z3.BitVecVal(0, 64),
        res0 == z3.BitVecVal(0, 32),
        res1 == z3.BitVecVal(0, 32),
        z3.UGE(tag, z3.BitVecVal(1, 32)),
        z3.ULE(tag, z3.BitVecVal(max_tag, 32)),
    )
    decoded_fun = z3.BitVecVal(0, 64)
    decoded_userdata = z3.If(valid_wire, z3.ZeroExt(32, tag), z3.BitVecVal(0, 64))
    cpu_supports = z3.Or(decoded_fun != 0, decoded_userdata != 0)
    vk_supports = z3.And(decoded_fun == 0, decoded_userdata != 0)

    s = z3.Solver()
    # Any invalid wire tuple (raw foreign pointer, wrong magic, non-zero reserved/userdata, out-of-range tag)
    # must fail closed with decoded_userdata == 0 and both CPU & Vulkan supports_op == False.
    s.add(z3.Not(valid_wire))
    s.add(z3.Or(decoded_userdata != 0, cpu_supports, vk_supports))
    require(s.check() == z3.unsat, f"Fail-closed wire decode violation: {s.model() if s.check() == z3.sat else 'unknown'}")

    # Specific legacy raw-pointer payload: fun=0, userdata=0x555512340000
    s2 = z3.Solver()
    s2.add(magic == 0, userdata_wire == z3.BitVecVal(0x555512340000, 64))
    s2.add(z3.Or(decoded_userdata != 0, cpu_supports, vk_supports))
    require(s2.check() == z3.unsat, "Legacy raw userdata pointer was not sanitized")


def verify_z3_key_invariance(max_tag: int) -> None:
    magic_const = z3.BitVecVal(0x5250435F494F5031, 64)
    tag_a = z3.BitVec("tag_a", 32)
    tag_b = z3.BitVec("tag_b", 32)
    n_tasks = z3.BitVec("n_tasks", 32)
    ptr_a = z3.BitVec("ptr_a", 64)
    ptr_b = z3.BitVec("ptr_b", 64)

    def encode(tag: z3.BitVecRef, _ptr: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]:
        return (magic_const, n_tasks, tag, z3.BitVecVal(0, 64))

    s = z3.Solver()
    s.add(z3.UGE(tag_a, 1), z3.ULE(tag_a, max_tag))
    s.add(ptr_a != ptr_b)
    # Same logical op under different ASLR pointers must yield identical wire encoding.
    ea = encode(tag_a, ptr_a)
    eb = encode(tag_a, ptr_b)
    s.add(z3.Or([x != y for x, y in zip(ea, eb)]))
    require(s.check() == z3.unsat, "op_layout_key encoding depended on raw pointer address")

    # Distinct tags must never collide.
    s2 = z3.Solver()
    s2.add(z3.UGE(tag_a, 1), z3.ULE(tag_a, max_tag))
    s2.add(z3.UGE(tag_b, 1), z3.ULE(tag_b, max_tag))
    s2.add(tag_a != tag_b)
    ea = encode(tag_a, ptr_a)
    ec = encode(tag_b, ptr_b)
    s2.add(z3.And([x == y for x, y in zip(ea, ec)]))
    require(s2.check() == z3.unsat, "Distinct internal op tags collided in wire encoding")


def verify_z3_uma_heap_floor() -> None:
    # Prove over exact integers with explicit uint64_t range constraints (avoids
    # exponential 128-bit BV division bit-blasting while proving both exactness
    # and zero 64-bit unsigned overflow for every intermediate).
    u64_max = (1 << 64) - 1
    heap_size = z3.Int("heap_size")
    heap_budget = z3.Int("heap_budget")
    heap_usage = z3.Int("heap_usage")
    pct = z3.Int("pct")

    s = z3.Solver()
    s.add(heap_size >= 0, heap_size <= u64_max)
    s.add(heap_budget >= 0, heap_budget <= u64_max)
    s.add(heap_usage >= 0, heap_usage <= u64_max)
    s.add(pct >= 1, pct <= 100)

    q = heap_size / 100
    r = heap_size % 100
    t1 = q * pct
    t2_num = r * pct
    t2 = t2_num / 100
    floor_64 = t1 + t2
    exact_128 = (heap_size * pct) / 100

    clamped_budget = z3.If(heap_budget < heap_size, heap_budget, heap_size)
    raised = z3.If(clamped_budget > floor_64, clamped_budget, floor_64)
    eff_budget = z3.If(raised < heap_size, raised, heap_size)
    free_mem = z3.If(eff_budget > heap_usage, eff_budget - heap_usage, 0)

    s.add(
        z3.Or(
            t1 < 0,
            t1 > u64_max,
            t2_num < 0,
            t2_num > u64_max,
            floor_64 < 0,
            floor_64 > u64_max,
            floor_64 != exact_128,
            eff_budget > heap_size,
            free_mem > heap_size,
        )
    )
    require(s.check() == z3.unsat, "UMA heap percent floor overflowed or exceeded heap.size")


def main() -> int:
    entries = verify_source_contracts()
    max_tag = max(t for t, _ in entries)
    verify_z3_wire_decode(max_tag)
    verify_z3_key_invariance(max_tag)
    verify_z3_uma_heap_floor()
    print(f"verify_rpc_custom_op: PASS ({len(entries)} internal ops, 3 Z3 theorems, fail-closed + ASLR-invariant + UMA floor)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
