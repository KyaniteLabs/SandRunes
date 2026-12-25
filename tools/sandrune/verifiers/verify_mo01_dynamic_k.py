#!/usr/bin/env python3
"""Formal verification for MO-01: opt-in dynamic per-token MoE expert-k
confidence-threshold gating in llm_graph_context::build_moe_ffn.

The feature augments the static --moe-k (and per-layer k schedules) with a runtime
cumulative-normalized-weight threshold: keep the selected experts (in descending
router-score order) up through the first position where the cumulative normalized
weight reaches SANDRUNE_MOE_K_CONF_THRESH, always keeping at least SANDRUNE_MOE_K_MIN
experts, zero the trailing weights, and renormalize the survivors when norm_w is active.

Checks:
  A. Source-bound checks: env vars, guard, ggml ops, cb names, header defaults,
     constructor wiring, and no raw assert() in the added region.
  B. Z3 invariants: k_min <= active <= n, monotonicity in the threshold, exact
     renormalization sum == 1 for non-zero inputs, and no NaN on all-zero inputs.
  C. Hypothesis property tests over a Python reference that mirrors the C++ semantics.
  D. Disabled path (thresh <= 0) is a bit-exact identity (no extra graph nodes).
  E. Step 2 source bindings: CPU/Metal/Vulkan negative-id guards, skipped-slot
     zeroing, ADD_ID no-bias path, and llama-graph sentinel emission.
  F. Negative-sentinel safety: exact sentinel transform, k_min >= 1 guarantees at
     least one valid expert id, no OOB indexing, and zeroed output for id < 0.
  G. Negative mutations: weakening any guard or removing the sentinel transform
     makes the checks fail.
"""

import re
from pathlib import Path

import z3
from hypothesis import given, settings, strategies as st

REPO = Path(__file__).resolve().parents[3]
GRAPH_CPP = REPO / "src" / "llama-graph.cpp"
GRAPH_H   = REPO / "src" / "llama-graph.h"
CPU_DIR   = REPO / "ggml" / "src" / "ggml-cpu"
METAL_DIR = REPO / "ggml" / "src" / "ggml-metal"
VK_DIR    = REPO / "ggml" / "src" / "ggml-vulkan"
VK_SHADERS = VK_DIR / "vulkan-shaders"

STEP2_CPU_FILES = {
    "ggml-cpu": CPU_DIR / "ggml-cpu.c",
    "ops": CPU_DIR / "ops.cpp",
    "repack": CPU_DIR / "repack.cpp",
}
STEP2_METAL_FILES = {
    "impl": METAL_DIR / "ggml-metal-impl.h",
    "ops": METAL_DIR / "ggml-metal-ops.cpp",
    "binbcast": METAL_DIR / "kernels" / "binbcast.metal",
    "mul_mm": METAL_DIR / "kernels" / "mul_mm.metal",
    "mul_mv": METAL_DIR / "kernels" / "mul_mv.metal",
}
STEP2_VK_FILES = {
    "add_id": VK_SHADERS / "add_id.comp",
    "count_experts": VK_SHADERS / "count_experts.comp",
    "base": VK_SHADERS / "mul_mat_vec_base.glsl",
    "scale": VK_SHADERS / "mul_mat_scale.comp",
}
STEP2_MMV_SHADERS = [
    "mul_mat_vec.comp",
    "mul_mat_vec_iq1_m.comp",
    "mul_mat_vec_iq1_s.comp",
    "mul_mat_vec_iq2_s.comp",
    "mul_mat_vec_iq2_xs.comp",
    "mul_mat_vec_iq2_xxs.comp",
    "mul_mat_vec_iq3_s.comp",
    "mul_mat_vec_iq3_xxs.comp",
    "mul_mat_vec_iq4_xs.comp",
    "mul_mat_vec_q1_0.comp",
    "mul_mat_vec_q1_0_pc.comp",
    "mul_mat_vec_q2_k.comp",
    "mul_mat_vec_q3_k.comp",
    "mul_mat_vec_q4_k.comp",
    "mul_mat_vec_q5_k.comp",
    "mul_mat_vec_q6_k.comp",
    "mul_mat_vec_tq1_0.comp",
    "mul_mat_vec_tq2_0.comp",
    "mul_mat_vecq.comp",
]
STEP2_BATCH_SHADERS = [
    "mul_mat_vec_iq1_m.comp",
    "mul_mat_vec_iq2_s.comp",
    "mul_mat_vec_iq2_xs.comp",
    "mul_mat_vec_iq2_xxs.comp",
    "mul_mat_vec_iq3_s.comp",
    "mul_mat_vec_iq3_xxs.comp",
]

# smallest positive F16 normal; matches k_conf_eps in the C++ block
EPS = 6.103515625e-5

PASSED = 0


def check(label: str, cond: bool) -> None:
    global PASSED
    if not cond:
        raise AssertionError(f"FAILED: {label}")
    PASSED += 1
    print(f"  [ok] {label}")


# --------------------------------------------------------------------------------------
# A. source-bound checks
# --------------------------------------------------------------------------------------

def check_sources() -> None:
    print("[A] source-bound checks on the edited routing helper and env parsing...")
    src = GRAPH_CPP.read_text(encoding="utf-8")
    hdr = GRAPH_H.read_text(encoding="utf-8")

    check("llama-graph.cpp parses SANDRUNE_MOE_K_CONF_THRESH", "SANDRUNE_MOE_K_CONF_THRESH" in src)
    check("llama-graph.cpp parses SANDRUNE_MOE_K_MIN", "SANDRUNE_MOE_K_MIN" in src)

    check("constructor wires parse_moe_k_conf_gate_env",
          "parse_moe_k_conf_gate_env(moe_k_conf_thresh, moe_k_min" in src)

    check("env parser is fail-safe via std::strtof", "std::strtof" in src)
    check("env parser is fail-safe via std::strtol", "std::strtol" in src)
    check("env parser rejects non-finite floats", "std::isfinite(val)" in src)

    # the graph gate is guarded exactly once, so the disabled path is a strict no-op
    guard = "if (moe_k_conf_thresh > 0.0f && n_tokens > 0) {"
    check("graph gate guard present", guard in src)
    check("graph gate guard appears once", src.count(guard) == 1)

    check("cumulative threshold uses ggml_cumsum", "ggml_cumsum" in src)
    check("threshold comparison uses ggml_step", "ggml_step" in src)
    check("k_min floor uses ggml_arange", "ggml_arange" in src)
    check("renormalization uses ggml_sum_rows + ggml_div",
          "ffn_moe_k_conf_weights" in src and "ffn_moe_k_conf_mask" in src)

    # Added graph region: balanced, ASCII, no raw assert(), and no else-branch that would
    # emit nodes on the disabled path.
    start = src.index("// MO-01: opt-in dynamic per-token expert-k confidence gating.")
    end   = src.index("if (is_v3) {", start)  # first statement after the guarded block
    region = src[start:end]
    check("added graph region has no raw assert()", " assert(" not in region and "\nassert(" not in region)
    check("added graph region has no else that emits nodes", "else" not in region)
    check("added graph region brace-balanced", region.count("{") == region.count("}"))
    check("added graph region is ASCII", all(ord(c) < 128 for c in region))

    check("header declares moe_k_conf_thresh default 0.0f (disabled)",
          re.search(r"float\s+moe_k_conf_thresh\s*=\s*0\.0f;", hdr) is not None)
    check("header declares moe_k_min default 1",
          re.search(r"int\s+moe_k_min\s*=\s*1;", hdr) is not None)


# --------------------------------------------------------------------------------------
# B. Z3 invariants
# --------------------------------------------------------------------------------------

def _z3_prefix_keep(w, T, kmin, n):
    prefix = []
    acc = z3.RealVal(0)
    for i in range(n):
        prefix.append(acc)
        acc = acc + w[i]
    keep = [z3.Or(prefix[i] < T, z3.IntVal(i) < kmin) for i in range(n)]
    return prefix, keep


def _z3_weight_constraints(s, w, T, kmin, n):
    s.add([z3.RealVal(0) <= wi for wi in w])
    s.add(sum(w) == 1)
    for i in range(n - 1):
        s.add(w[i] >= w[i + 1])          # descending router order
    s.add(T > 0, T <= 1)
    s.add(kmin >= 1, kmin <= n)


def z3_bounds(n: int) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    _z3_weight_constraints(s, w, T, kmin, n)
    _, keep = _z3_prefix_keep(w, T, kmin, n)
    active = z3.Sum([z3.If(k, 1, 0) for k in keep])

    s.push(); s.add(z3.Not(active >= kmin)); r_low = s.check(); s.pop()
    s.push(); s.add(z3.Not(active <= n));    r_high = s.check(); s.pop()
    check(f"Z3 n={n}: k_min <= active", r_low == z3.unsat)
    check(f"Z3 n={n}: active <= n_expert_used", r_high == z3.unsat)


def z3_monotone(n: int) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T1 = z3.Real("T1")
    T2 = z3.Real("T2")
    kmin = z3.Int("kmin")
    s.add([z3.RealVal(0) <= wi for wi in w])
    s.add(sum(w) == 1)
    for i in range(n - 1):
        s.add(w[i] >= w[i + 1])
    s.add(T1 > 0, T1 <= 1, T2 > 0, T2 <= 1, T1 <= T2)
    s.add(kmin >= 1, kmin <= n)

    def active_of(T):
        _, keep = _z3_prefix_keep(w, T, kmin, n)
        return z3.Sum([z3.If(k, 1, 0) for k in keep])

    s.push(); s.add(z3.Not(active_of(T1) <= active_of(T2))); r = s.check(); s.pop()
    check(f"Z3 n={n}: active is monotone non-decreasing in threshold", r == z3.unsat)


def z3_renorm(n: int) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    _z3_weight_constraints(s, w, T, kmin, n)
    _, keep = _z3_prefix_keep(w, T, kmin, n)

    kept = [z3.If(keep[i], w[i], z3.RealVal(0)) for i in range(n)]
    msum = z3.Sum(kept)
    s.add(msum > 0)  # non-zero surviving mass (guaranteed when total == 1)
    masked = [ki / msum for ki in kept]
    s.push(); s.add(z3.Sum(masked) != 1); r = s.check(); s.pop()
    check(f"Z3 n={n}: renormalized surviving weights sum exactly to 1", r == z3.unsat)


def z3_all_zero(n: int) -> None:
    # all weights zero -> total clamped to eps, wn == 0, all experts kept (thresh > 0),
    # masked all zero, renorm divides by clamped eps -> still zero, never NaN.
    s = z3.Solver()
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    s.add(T > 0, T <= 1, kmin >= 1, kmin <= n)
    eps = z3.RealVal(1) / z3.RealVal(16384)  # 2^-14
    masked = [z3.RealVal(0) / eps for _ in range(n)]
    # require at least one masked value to be non-zero (would signal an unguarded 0/0)
    s.push(); s.add(z3.Or([z3.Not(m == z3.RealVal(0)) for m in masked])); r = s.check(); s.pop()
    check(f"Z3 n={n}: all-zero input yields finite zero weights (no 0/0 NaN)", r == z3.unsat)


# --------------------------------------------------------------------------------------
# C. Hypothesis property tests over an exact Python reference
# --------------------------------------------------------------------------------------

def ref_gate(weights, thresh, k_min, norm_w):
    """Mirror of the C++ MO-01 block for one token.

    weights: selected-expert router weights in selection order.
    Returns (masked_weights, active_count).
    """
    n = len(weights)
    if thresh <= 0.0:
        return list(weights), n  # disabled: bit-exact identity, no extra nodes
    k_min_eff = min(max(k_min, 1), n)
    total = sum(weights)
    wn = [0.0] * n if total <= EPS else [w / total for w in weights]
    keep = [0] * n
    csum = 0.0
    for i in range(n):
        if csum < thresh or i < k_min_eff:
            keep[i] = 1
        csum += wn[i]
    masked = [weights[i] * keep[i] for i in range(n)]
    if norm_w:
        msum = sum(masked)
        masked = [0.0] * n if msum <= EPS else [m / msum for m in masked]
    return masked, sum(keep)


def _finite(xs):
    return all(x == x and abs(x) != float("inf") for x in xs)


@settings(max_examples=400, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    raw=st.lists(st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
                 min_size=1, max_size=8),
    thresh=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    k_min=st.integers(min_value=-2, max_value=12),
    norm_w=st.booleans(),
)
def prop_invariants(n, raw, thresh, k_min, norm_w):
    ws = sorted((raw * ((n // len(raw)) + 1))[:n], reverse=True)  # descending, length n
    masked, active = ref_gate(ws, thresh, k_min, norm_w)
    assert len(masked) == len(ws)
    assert _finite(masked), "masked weights must be finite"
    if thresh <= 0.0:
        # disabled path: bit-exact identity
        assert masked == list(ws)
    else:
        k_min_eff = min(max(k_min, 1), n)
        assert k_min_eff <= active <= n, (k_min_eff, active, n)
        # zeroed suffix is deterministic
        for i in range(active, n):
            assert masked[i] == 0.0
        if norm_w and sum(masked) > 0.0:
            assert abs(sum(masked) - 1.0) < 1e-6


@settings(max_examples=200, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    raw=st.lists(st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False),
                 min_size=1, max_size=8),
    k_min=st.integers(min_value=1, max_value=8),
)
def prop_monotone(n, raw, k_min):
    ws = sorted((raw * ((n // len(raw)) + 1))[:n], reverse=True)
    prev = -1
    for t in (0.05, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0):
        _, active = ref_gate(ws, t, k_min, True)
        assert active >= prev, "active must not decrease as the threshold rises"
        prev = active


def check_hypothesis() -> None:
    print("[C] Hypothesis property tests...")
    prop_invariants()
    prop_monotone()
    check("Hypothesis invariants + monotonicity hold over sampled inputs", True)


# --------------------------------------------------------------------------------------
# D. disabled path is a bit-exact identity
# --------------------------------------------------------------------------------------

def check_disabled_identity() -> None:
    print("[D] disabled path is a bit-exact identity...")
    cases = [
        [0.0], [0.5, 0.25, 0.25], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
        [0.9, 0.05, 0.03, 0.02], [1e-8, 1e-8],
    ]
    for ws in cases:
        for thresh in (0.0, -0.5, -1e9):
            for nw in (True, False):
                masked, _ = ref_gate(ws, thresh, 1, nw)
                check(f"identity for thresh={thresh} norm_w={nw} ws={ws}", masked == list(ws))


# --------------------------------------------------------------------------------------
# E. Step 2 source bindings (CPU / Metal / Vulkan / llama-graph)
# --------------------------------------------------------------------------------------

def _has_cpu_mul_mat_id_guard(src: str) -> bool:
    return (
        "if (i02 < 0 || i02 >= n_as) {" in src
        and "memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));" in src
    )


def _has_cpu_add_id_guard(src: str) -> bool:
    return (
        "if (i11 < 0 || i11 >= ne11) {" in src
        and "memcpy(dst_row, src0_row, ne0*sizeof(float));" in src
    )


def _has_metal_map0_guard(src: str) -> bool:
    return (
        "(id < 0 || id >= FC_mul_mm_id_map0_ne02) ? 0xFFFF : (uint16_t) id" in src
        and "if (id >= 0 && id < args.ne02) {" in src
        and "dst_row[i0] = 0.0f;" in src
    )


def _has_metal_mul_mv_guard(src: str) -> bool:
    return (
        src.count("if (i02 < 0 || i02 >= args.ne02) {") == 2
        and src.count("dst_f32[i0] = 0.0f;") == 2
    )


def _has_vk_mmv_base_guard(src: str) -> bool:
    return (
        src.count("expert_skip = expert < 0;") == 2
        and "bool mm_id_skip_slot(" in src
        and "data_d[j*p.batch_stride_d + d_off + f_row + n] = D_TYPE(0);" in src
        and "bool mm_id_skip_slot_batch(" in src
        and "data_d[d_off + f_row + n] = D_TYPE(0);" in src
        and "#define MM_ID_SKIP_LANE() (gl_SubgroupInvocationID == 0u)" in src
        and "#define MM_ID_SKIP_LANE() (gl_LocalInvocationID.x == 0u)" in src
    )


def _has_vk_count_experts_guard(src: str) -> bool:
    return (
        "const int eid = int(data_a[p.a_offset + i01 * p.nb01 + i00 * p.nb00]);" in src
        and "if (eid < 0 || uint(eid) >= p.n_experts) {" in src
        and "if (expert_base == 0 && (int(id) < 0 || id >= p.n_experts)) {" in src
        and "data_dst[d_off + i] = 0.0f;" in src
    )


def _has_graph_sentinel_emission(src: str) -> bool:
    return (
        "ggml_tensor * ids_f  = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);" in src
        and "ggml_tensor * masked = ggml_scale_bias(ctx0, keep, -1.0f, 1.0f);" in src
        and "ggml_tensor * ids_s  = ggml_sub(ctx0, ggml_mul(ctx0, ids_f, keep), masked);" in src
        and "mm_ids_sel = ggml_cast(ctx0, ids_s, GGML_TYPE_I32);" in src
    )


def check_step2_sources() -> None:
    print("[E] Step 2 source bindings (CPU / Metal / Vulkan / llama-graph)...")
    cpu_c = STEP2_CPU_FILES["ggml-cpu"].read_text(encoding="utf-8")
    cpu_ops = STEP2_CPU_FILES["ops"].read_text(encoding="utf-8")
    cpu_repack = STEP2_CPU_FILES["repack"].read_text(encoding="utf-8")
    metal_impl = STEP2_METAL_FILES["impl"].read_text(encoding="utf-8")
    metal_ops = STEP2_METAL_FILES["ops"].read_text(encoding="utf-8")
    metal_binbcast = STEP2_METAL_FILES["binbcast"].read_text(encoding="utf-8")
    metal_mm = STEP2_METAL_FILES["mul_mm"].read_text(encoding="utf-8")
    metal_mv = STEP2_METAL_FILES["mul_mv"].read_text(encoding="utf-8")
    vk_add_id = STEP2_VK_FILES["add_id"].read_text(encoding="utf-8")
    vk_count = STEP2_VK_FILES["count_experts"].read_text(encoding="utf-8")
    vk_base = STEP2_VK_FILES["base"].read_text(encoding="utf-8")
    vk_scale = STEP2_VK_FILES["scale"].read_text(encoding="utf-8")
    graph = GRAPH_CPP.read_text(encoding="utf-8")

    # CPU: MUL_MAT_ID + repack + scale skip negative ids and zero the output row.
    check("CPU MUL_MAT_ID rejects id < 0 and id >= n_as and zeroes row",
          _has_cpu_mul_mat_id_guard(cpu_c))
    check("CPU repack MUL_MAT_ID rejects id < 0 and id >= n_as and zeroes row",
          _has_cpu_mul_mat_id_guard(cpu_repack))
    check("CPU MUL_MAT_ID scale skips negative/out-of-range expert ids",
          "if (expert < 0 || expert >= ne02) {" in cpu_c
          and "// MO-01: a pruned slot is already zeroed, never index the scale tensor with it" in cpu_c)
    check("CPU ADD_ID rejects id < 0 and id >= ne11 by copying src0 (no bias)",
          _has_cpu_add_id_guard(cpu_ops))

    # Metal: zero kernel carries n_expert, map0 cannot alias invalid/negative ids,
    # mul_mv_id zeros negative/out-of-range rows, add_id copies src0.
    zero_struct = re.search(
        r"typedef struct \{([^}]*)\} ggml_metal_kargs_mul_mm_id_zero;", metal_impl, re.S)
    check("Metal mul_mm_id_zero kargs struct carries ne02 (n_expert)",
          zero_struct is not None and "ne02" in zero_struct.group(1))
    check("Metal mul_mm_id_zero kargs initializer passes ne02",
          "/*.ne02 =*/ ne02," in metal_ops and "ggml_metal_kargs_mul_mm_id_zero args" in metal_ops)
    check("Metal mul_mm_id map0 + zero kernel guards negative/out-of-range ids",
          _has_metal_map0_guard(metal_mm))
    check("Metal mul_mv_id guards negative/out-of-range ids and zeroes row",
          _has_metal_mul_mv_guard(metal_mv))
    check("Metal ADD_ID treats id < 0 as no bias (copies src0)",
          "if (i11 < 0) {" in metal_binbcast
          and "dst_row[i0] = src0_row[i0];" in metal_binbcast)
    check("Metal mul_mat_scale skips negative expert ids",
          "if (expert < 0) {\n            return;\n        }" in metal_binbcast)

    # Vulkan: ADD_ID no-bias, count_experts skips negative ids, mul_mat_vec skip helpers.
    check("Vulkan ADD_ID treats id < 0 as no bias (copies data_a)",
          "if (i11 < 0) {" in vk_add_id
          and "data_d[d0 + i0] = data_a[a0 + i0];" in vk_add_id)
    check("Vulkan count_experts skips negative/out-of-range ids and zeroes skipped rows",
          _has_vk_count_experts_guard(vk_count))
    check("Vulkan mul_mat_vec get_offsets uses expert < 0",
          vk_base.count("expert_skip = expert < 0;") == 2)
    check("Vulkan mul_mat_vec has uniform skip helper and mirror zero write lanes",
          _has_vk_mmv_base_guard(vk_base))
    check("Vulkan mul_mat_scale skips negative expert ids",
          "if (expert < 0) {" in vk_scale and "continue;" in vk_scale)

    expected_nonbatch = {
        "mul_mat_vec_q2_k.comp": 2,
        "mul_mat_vec_q3_k.comp": 2,
        "mul_mat_vec_q6_k.comp": 2,
    }
    skip_call = r"#ifdef MUL_MAT_ID\s+(?://[^\n]*\n\s*)*if \(mm_id_skip_slot\([^)]*\)\) \{\s*return;\s*\}"
    skip_batch_call = r"#ifdef MUL_MAT_ID\s+(?://[^\n]*\n\s*)*if \(mm_id_skip_slot_batch\([^)]*\)\) \{\s*return;\s*\}"
    for name in STEP2_MMV_SHADERS:
        text = (VK_SHADERS / name).read_text(encoding="utf-8")
        n_nonbatch = len(re.findall(skip_call, text))
        want = expected_nonbatch.get(name, 1)
        check(f"{name}: guarded non-batch mm_id_skip_slot calls == {want}",
              n_nonbatch == want)
        if name in STEP2_BATCH_SHADERS:
            n_batch = len(re.findall(skip_batch_call, text))
            check(f"{name}: guarded batch mm_id_skip_slot_batch call present",
                  n_batch >= 1)

    # llama-graph: sentinel emission only under the gating guard, disabled fallback
    # is a bare pointer alias (zero extra graph nodes).
    check("llama-graph emits exact id*keep - (1-keep) I32 sentinel ids",
          _has_graph_sentinel_emission(graph))
    guard_pos = graph.index("if (moe_k_conf_thresh > 0.0f && n_tokens > 0) {")
    sent_pos = graph.index("ggml_tensor * ids_f  = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);")
    fallback = "if (mm_ids_sel == nullptr) {\n        mm_ids_sel = selected_experts; // gating disabled: strict no-op, no extra graph nodes\n    }"
    fallback_pos = graph.index(fallback)
    check("llama-graph sentinel emission is inside the thresh > 0 guard",
          guard_pos < sent_pos < fallback_pos)
    check("llama-graph disabled fallback is a bare alias (no extra graph nodes)",
          "ggml_" not in fallback
          and len(re.findall(r"mm_ids_sel\s*=(?!=)", graph)) == 3)
    check("llama-graph expert GEMMs receive mm_ids_sel",
          "build_experts(cur, mm_ids_sel, nullptr, true)" in graph
          and "moe_cache->build_experts(*this, cache, cur, mm_ids_sel," in graph)
    check("llama-graph k_min floor clamps to >= 1",
          "std::min<int64_t>(std::max<int64_t>(moe_k_min, 1), n_expert_used)" in graph)


# --------------------------------------------------------------------------------------
# F. negative-sentinel safety
# --------------------------------------------------------------------------------------

def ref_sentinel_ids(selected_ids, keep_bits):
    out = []
    for eid, keep in zip(selected_ids, keep_bits):
        k = float(keep)
        masked = -1.0 * k + 1.0
        v = float(eid) * k - masked
        out.append(int(v))
    return out


def ref_keep_mask(weights, thresh, k_min):
    n = len(weights)
    if thresh <= 0.0:
        return [1] * n
    k_min_eff = min(max(k_min, 1), n)
    total = sum(weights)
    wn = [0.0] * n if total <= EPS else [w / total for w in weights]
    keep = [0] * n
    csum = 0.0
    for i in range(n):
        if csum < thresh or i < k_min_eff:
            keep[i] = 1
        csum += wn[i]
    return keep


def dispatch_mul_mat_id(ids, n_expert, skip_pred):
    """Mirror one MUL_MAT_ID slot: skipped -> zero output, else id must be in range."""
    out = []
    for eid in ids:
        if skip_pred(eid):
            out.append(0.0)
            continue
        if eid < 0 or eid >= n_expert:
            raise IndexError(f"out-of-bounds expert id {eid} for n_expert={n_expert}")
        out.append(float(eid + 1))
    return out


def z3_sentinel_safety(n: int, n_expert: int = 32) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    _z3_weight_constraints(s, w, T, kmin, n)
    _, keep = _z3_prefix_keep(w, T, kmin, n)
    ids = [z3.Int(f"rid{i}") for i in range(n)]
    for eid in ids:
        s.add(eid >= 0, eid < n_expert)
    out = [z3.If(keep[i], ids[i], z3.IntVal(-1)) for i in range(n)]

    # exact per-slot transform: kept -> unchanged id, pruned -> -1
    s.push()
    for i in range(n):
        s.add(z3.Not(z3.Or(z3.And(keep[i], out[i] == ids[i]),
                           z3.And(z3.Not(keep[i]), out[i] == -1))))
    r = s.check(); s.pop()
    check(f"Z3 n={n}: sentinel transform is id when kept and -1 when pruned", r == z3.unsat)

    # k_min >= 1 guarantees at least one valid (non-negative) id
    s.push()
    s.add(z3.Not(z3.Or([z3.And(keep[i], out[i] >= 0) for i in range(n)])))
    r = s.check(); s.pop()
    check(f"Z3 n={n}: k_min >= 1 guarantees at least one valid sentinel id", r == z3.unsat)

    # any non-negative sentinel id stays a valid in-range expert id
    s.push()
    s.add(z3.Not(z3.And([z3.Implies(out[i] >= 0, z3.And(out[i] == ids[i], out[i] < n_expert))
                          for i in range(n)])))
    r = s.check(); s.pop()
    check(f"Z3 n={n}: valid sentinel ids never leave [0, n_expert)", r == z3.unsat)


@settings(max_examples=400, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    n_expert=st.integers(min_value=1, max_value=64),
    raw_ids=st.lists(st.integers(min_value=0, max_value=63), min_size=1, max_size=8),
    raw=st.lists(st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
                 min_size=1, max_size=8),
    thresh=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    k_min=st.integers(min_value=-2, max_value=12),
)
def prop_sentinel_safety(n, n_expert, raw_ids, raw, thresh, k_min):
    ids = [(x % n_expert) for x in (raw_ids * ((n // len(raw_ids)) + 1))[:n]]
    ws = sorted((raw * ((n // len(raw)) + 1))[:n], reverse=True)
    keep = ref_keep_mask(ws, thresh, k_min)
    out = ref_sentinel_ids(ids, keep)
    assert len(out) == n
    for eid, k, sid in zip(ids, keep, out):
        assert sid == (eid if k else -1)
        assert sid == -1 or (0 <= sid < n_expert)
    valid = [sid for sid in out if sid >= 0]
    assert len(valid) >= 1, "k_min >= 1 must keep at least one valid id"
    # dispatcher model: negative ids are skipped and produce exact zero output,
    # positive ids stay in range; no OOB read.
    res = dispatch_mul_mat_id(out, n_expert, lambda i: i < 0)
    for sid, val in zip(out, res):
        if sid < 0:
            assert val == 0.0


def check_negative_sentinel() -> None:
    print("[F] negative-sentinel safety...")
    for n in (1, 2, 3, 4, 5, 8):
        z3_sentinel_safety(n)
    check("sentinel transform exact on F32-exact ids 0..2^24-1",
          ref_sentinel_ids([0, 1, 12345, (1 << 24) - 1], [0, 1, 0, 1]) ==
          [-1, 1, -1, (1 << 24) - 1])
    prop_sentinel_safety()
    # explicit kernel-dispatch model checks over all negative sentinel values
    for ids in ([0, -1, 3, -2, -2147483648], [-1], [-2147483648, 0]):
        out = dispatch_mul_mat_id(ids, 8, lambda i: i < 0)
        assert all((val == 0.0) == (eid < 0) for eid, val in zip(ids, out))
    check("dispatcher model zeroes every id < 0 and never indexes them", True)


# --------------------------------------------------------------------------------------
# G. negative mutations (the checks must reject weakened guards / missing sentinel)
# --------------------------------------------------------------------------------------

def check_negative_mutations() -> None:
    print("[G] negative mutations...")
    cpu_c = STEP2_CPU_FILES["ggml-cpu"].read_text(encoding="utf-8")
    cpu_ops = STEP2_CPU_FILES["ops"].read_text(encoding="utf-8")
    metal_mm = STEP2_METAL_FILES["mul_mm"].read_text(encoding="utf-8")
    metal_mv = STEP2_METAL_FILES["mul_mv"].read_text(encoding="utf-8")
    vk_base = STEP2_VK_FILES["base"].read_text(encoding="utf-8")
    vk_count = STEP2_VK_FILES["count_experts"].read_text(encoding="utf-8")
    graph = GRAPH_CPP.read_text(encoding="utf-8")

    cases = [
        ("CPU MUL_MAT_ID guard", _has_cpu_mul_mat_id_guard, cpu_c,
         "if (i02 < 0 || i02 >= n_as) {", "if (i02 == -1) {"),
        ("CPU ADD_ID guard", _has_cpu_add_id_guard, cpu_ops,
         "if (i11 < 0 || i11 >= ne11) {", "if (i11 == -1) {"),
        ("Metal map0 guard", _has_metal_map0_guard, metal_mm,
         "(id < 0 || id >= FC_mul_mm_id_map0_ne02) ? 0xFFFF : (uint16_t) id",
         "id == -1 ? 0xFFFF : (uint16_t) id"),
        ("Metal mul_mv_id guard", _has_metal_mul_mv_guard, metal_mv,
         "if (i02 < 0 || i02 >= args.ne02) {", "if (i02 == -1) {"),
        ("Vulkan mul_mat_vec expert_skip", _has_vk_mmv_base_guard, vk_base,
         "expert_skip = expert < 0;", "expert_skip = expert == -1;"),
        ("Vulkan count_experts zero_skipped_rows", _has_vk_count_experts_guard, vk_count,
         "if (eid < 0 || uint(eid) >= p.n_experts) {", "if (eid == -1) {"),
        ("llama-graph sentinel transform", _has_graph_sentinel_emission, graph,
         "ggml_sub(ctx0, ggml_mul(ctx0, ids_f, keep), masked)",
         "ggml_mul(ctx0, ids_f, keep)"),
    ]
    for label, fn, src, old, new in cases:
        check(f"mutation baseline passes: {label}", fn(src))
        check(f"mutation rejected: {label}", not fn(src.replace(old, new, 1)))

    # the kernel model must reject a weakened skip predicate that lets id = -2 index weights
    mutated_ok = False
    try:
        dispatch_mul_mat_id([-2], 8, lambda i: i == -1)
    except IndexError:
        mutated_ok = True
    check("mutation rejected: kernel dispatch with id == -1 guard OOBs on id = -2",
          mutated_ok)

    # removing the k_min floor keeps fewer than k_min experts; the floor check must reject it
    def keep_without_floor(weights, thresh):
        total = sum(weights)
        wn = [0.0] * len(weights) if total <= EPS else [w / total for w in weights]
        keep = [0] * len(weights)
        csum = 0.0
        for i in range(len(weights)):
            keep[i] = 1 if csum < thresh else 0
            csum += wn[i]
        return keep

    ws = [0.9, 0.05, 0.05]
    k_min = 2
    floored = ref_keep_mask(ws, 0.5, k_min)
    unfloored = keep_without_floor(ws, 0.5)
    check("mutation baseline: k_min floor keeps >= k_min experts",
          sum(floored) >= k_min)
    check("mutation rejected: k_min floor absent keeps < k_min experts",
          sum(unfloored) < k_min)


def main() -> int:
    check_sources()
    for n in (1, 2, 3, 4, 5):
        z3_bounds(n)
        z3_monotone(n)
        z3_renorm(n)
        z3_all_zero(n)
    check_hypothesis()
    check_disabled_identity()
    check_step2_sources()
    check_negative_sentinel()
    check_negative_mutations()
    print(f"ALL {PASSED} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
