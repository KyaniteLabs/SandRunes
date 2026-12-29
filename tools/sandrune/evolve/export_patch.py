"""Localized C++/GLSL patch exporter for verified Sandrune-Evolve winners."""

from __future__ import annotations

from dataclasses import replace
import difflib, hashlib, math, re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .device_profiles import get_device_profile
from .gf2_layout import swizzle_is_active
from .kernel_space import KernelGenome, baseline_genome
from .map_elites import DEFAULT_ARCHIVE_PATH, ConstrainedMapElitesArchive, regime_key

REPO_ROOT = Path(__file__).resolve().parents[3]
_PATCH_DIR = Path(__file__).resolve().parent / "patches"
DEFAULT_PATCH_PATH = _PATCH_DIR / "rtx2060_evolved_winners.patch"
DEFAULT_INTEL_PATCH_PATH = _PATCH_DIR / "intel_uhd_gen9_evolved_winners.patch"
DEFAULT_AMD_RDNA2_PATCH_PATH = _PATCH_DIR / "amd_rdna2_evolved_winners.patch"

_CPP_REL = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
_MV_REL = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp"
_MM_REL = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp"
_FUNCS_REL = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl"
_INTEL_Q4K_SHADER_GUARD = "(defined(MULMAT_QUANT) || defined(DATA_A_Q4_K))"

_CREATE_Q8_1_MODERN = (
    "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
    "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
    "                                            sizeof(vk_mat_vec_push_constants), {den_rows, 1, 1}, mmvq_spec,\n"
    "                                            1, true, use_subgroups, req_sg_int);"
)
_CREATE_Q8_1_LEGACY = (
    "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
    "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
    "                                            sizeof(vk_mat_vec_push_constants), {rows, 1, 1}, {wg_size_subgroup_int, rows, i+1},\n"
    "                                            1, true, use_subgroups, subgroup_size_int);"
)

def _require_anchor(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)

def _replace_exact(src: str, old: str, new: str, expected_count: int, label: str) -> str:
    if (actual := src.count(old)) != expected_count:
        raise RuntimeError(f"Expected {expected_count} match(es) for {label}, found {actual}")
    return src.replace(old, new)

def _subn_exact(pattern: re.Pattern[str], repl: Any, src: str, expected_count: int, label: str) -> str:
    out, actual = pattern.subn(repl, src)
    if actual != expected_count:
        raise RuntimeError(f"Expected {expected_count} regex match(es) for {label}, found {actual}")
    return out

def _subn_or_replace(src: str, existing_re: re.Pattern[str], anchor: str, replacement: str, label: str) -> str:
    return _subn_exact(existing_re, lambda _m: replacement, src, 1, f"existing {label}") if existing_re.search(src) else _replace_exact(src, anchor, replacement, 1, label)

def _find_first_anchor(src: str, candidates: Sequence[str], label: str) -> str:
    for cand in candidates:
        if cand in src:
            return cand
    raise RuntimeError(f"Cannot locate {label}")

def _ensure_ascii(text: str, label: str) -> None:
    for idx, ch in enumerate(text):
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII char {ch!r} in {label} at offset {idx}")

def _unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    return "" if old_text == new_text else "".join(difflib.unified_diff(old_text.splitlines(keepends=True), new_text.splitlines(keepends=True), fromfile=f"a/{rel_path}", tofile=f"b/{rel_path}", n=3))

def _strict_finite_float(val: Any) -> Optional[float]:
    return float(val) if type(val) in (int, float) and math.isfinite(float(val)) else None

_FORBIDDEN_SUBSTRS = ("replay", "unit_test", "unittest", "self_test", "selftest", "mock", "stub", "fake", "dry_run", "dryrun", "synthetic", "simulated", "simulator")
_FORBIDDEN_TOKENS = frozenset({"test", "tests", "testing", "sim", "mock", "stub", "fake", "replay", "unittest", "selftest", "synthetic", "dry"})

def _is_valid_hardware_eval_source(eval_source: Any) -> bool:
    if not isinstance(eval_source, str) or not eval_source or not eval_source.isascii() or eval_source != eval_source.strip():
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in eval_source) or not eval_source.startswith(("remote_ssh:", "hardware:")):
        return False
    suffix = eval_source.split(":", 1)[1]
    if not suffix or suffix != suffix.strip() or any(t in eval_source.lower() for t in _FORBIDDEN_SUBSTRS):
        return False
    tokens = [t for t in re.split(r"[^a-z0-9]+", suffix.lower()) if t]
    return bool(tokens) and not any(t in _FORBIDDEN_TOKENS or re.fullmatch(r"(?:test|sim)\d*", t) for t in tokens)

def _matches_target_metadata(m: Mapping[str, Any], *, device_name: str, op: str, quant: str, rk: str) -> bool:
    pairs = (("regime", rk), ("op", op), ("device", device_name), ("target_device", device_name), ("device_profile", device_name), ("quant", quant), ("quant_type", quant))
    return all(isinstance(m[k], str) and m[k] == exp for k, exp in pairs if k in m)

def _abba_has_strict_parity(abba: Mapping[str, Any]) -> bool:
    has_f = False
    for k in ("parity_ok", "parity"):
        if k in abba:
            has_f = True
            if abba.get(k) is not True:
                return False
    if any(k in abba for k in ("a_parity_ok", "b_parity_ok", "ab_parity_ok")):
        has_f = True
        if not all(abba.get(k) is True for k in ("a_parity_ok", "b_parity_ok", "ab_parity_ok")):
            return False
    return has_f

def _positive_int_values(containers: Sequence[Tuple[Mapping[str, Any], Sequence[str]]]) -> Optional[List[int]]:
    vals: List[int] = []
    for mapping, keys in containers:
        for k in keys:
            if k in mapping:
                if type(v := mapping[k]) is not int or v <= 0:
                    return None
                vals.append(v)
    return vals

def select_device_winner(
    archive: ConstrainedMapElitesArchive, device_name: str, op: str, quant: str,
    m: int, n: int, k: int, min_speedup_pct: float = 5.0, *, require_hardware: bool = False,
) -> Optional[Tuple[KernelGenome, float, float, str]]:
    if (min_spd := _strict_finite_float(min_speedup_pct)) is None:
        return None
    rk = regime_key(device_name, op, quant, m, n, k)
    rcpt = archive.abba_receipts.get(rk)
    if not isinstance(rcpt, dict) or not rcpt or not _matches_target_metadata(rcpt, device_name=device_name, op=op, quant=quant, rk=rk):
        return None
    ek = rcpt.get("eval_kind")
    if ek not in ("hardware", "replay") or (require_hardware and (ek != "hardware" or not _is_valid_hardware_eval_source(rcpt.get("eval_source")))):
        return None
    ma, rnd = rcpt.get("map_elites_abba"), rcpt.get("random_search_control")
    if not isinstance(ma, dict) or not isinstance(rnd, dict) or rnd.get("completed") is not True:
        return None
    if not all(ma.get(f) is True for f in ("ok", "a_parity_ok", "b_parity_ok", "ab_parity_ok")) or ("parity_ok" in ma and ma.get("parity_ok") is not True):
        return None

    me_best = rcpt.get("map_elites_best")
    me_genome = me_best.get("genome") if isinstance(me_best, dict) else None
    if not isinstance(me_best, dict) or not isinstance(me_genome, dict) or not me_genome:
        return None
    if not _matches_target_metadata(me_best, device_name=device_name, op=op, quant=quant, rk=rk) or not _matches_target_metadata(me_genome, device_name=device_name, op=op, quant=quant, rk=rk):
        return None
    try:
        winner = KernelGenome.from_dict(me_genome)
    except (KeyError, TypeError, ValueError):
        return None
    if (winner.device_profile, winner.quant_type, winner.op) != (device_name, quant, op) or winner.genome_id() == baseline_genome(get_device_profile(device_name), op, quant, m, n, k).genome_id():
        return None
    e2e = rcpt.get("e2e_kill_gate")
    if e2e is not None:
        if not isinstance(e2e, dict) or e2e.get("genome_id") != winner.genome_id() or e2e.get("passed") is not True:
            return None

    grid, ab = archive.regimes.get(rk), archive.best_entry(rk, feasible_only=True)
    if ab is not None:
        if (ab.genome.device_profile, ab.genome.quant_type, ab.genome.op) != (device_name, quant, op):
            return None
        if any(hasattr(ab, a) and getattr(ab, a) != exp for a, exp in (("device", device_name), ("target_device", device_name), ("device_profile", device_name), ("quant", quant), ("quant_type", quant))):
            return None
    if require_hardware:
        if not grid or ab is None or not ab.feasible or ab.eval_kind != "hardware" or ab.genome.genome_id() != winner.genome_id():
            return None
    elif ab is not None and (ab.eval_kind == "static" or (ab.eval_kind in ("hardware", "replay") and ab.genome.genome_id() != winner.genome_id())):
        return None

    spd, ci_lo, ci_hi = _strict_finite_float(ma.get("speedup_pct")), _strict_finite_float(ma.get("ci95_low_pct")), _strict_finite_float(ma.get("ci95_high_pct"))
    if spd is None or ci_lo is None or ci_hi is None or ci_lo > ci_hi:
        return None
    rnd_abba = rnd.get("abba_vs_baseline")
    if require_hardware:
        if not isinstance(rnd_abba, dict) or rnd_abba.get("ok") is not True or not _abba_has_strict_parity(rnd_abba):
            return None
        if (rnd_spd := _strict_finite_float(rnd_abba.get("speedup_pct"))) is None:
            return None
        ev_v = _positive_int_values([(rnd, ("evals_used", "n_evals"))])
        bg_v = _positive_int_values([(rnd, ("budget", "eval_budget", "evolve_evals")), (rcpt, ("budget", "eval_budget", "evolve_evals", "evals_used", "n_evals"))])
        if not ev_v or not bg_v or len(set(ev_v)) != 1 or len(set(bg_v)) != 1 or ev_v[0] != bg_v[0]:
            return None
        if "candidates_sampled" in rnd and (type(rnd["candidates_sampled"]) is not int or rnd["candidates_sampled"] <= 0):
            return None
    elif isinstance(rnd_abba, dict) and "speedup_pct" in rnd_abba:
        if (rnd_spd := _strict_finite_float(rnd_abba.get("speedup_pct"))) is None:
            return None
    elif rnd_abba is None or rnd_abba == {}:
        rnd_spd = 0.0
    else:
        return None
    return (winner, spd, rnd_spd, rk) if (spd >= min_spd and spd > rnd_spd) else None

_WINNER_SPECS: Dict[str, Tuple[Tuple[str, str, str, int, int, int], ...]] = {
    "intel_uhd_gen9": (("mm_m_q4k", "mul_mm_scalar", "q4_K", 4096, 64, 4096), ("mm_s_q4k", "mul_mm_scalar", "q4_K", 4096, 32, 4096), ("mm_m_f16", "mul_mm_scalar", "f16", 4096, 64, 4096)),
    "amd_rdna2": (("mm_m_q4k", "mul_mm_scalar", "q4_K", 4096, 64, 4096), ("mm_m_q8", "mul_mm_scalar", "q8_0", 4096, 64, 4096), ("mv_q4k_n1", "mul_mat_vecq", "q4_K", 4096, 1, 14336), ("mv_q40_n1", "mul_mat_vecq", "q4_0", 4096, 1, 14336), ("mv_q8_n1", "mul_mat_vecq", "q8_0", 4096, 1, 14336)),
    "nvidia_turing": (
        ("mm_l", "mul_mm_cm1", "q4_K", 4096, 512, 14336), ("mm_l_q8", "mul_mm_cm1", "q8_0", 4096, 512, 14336),
        ("mm_l_q5_k", "mul_mm_cm1", "q5_K", 4096, 512, 14336), ("mm_l_q6_k", "mul_mm_cm1", "q6_K", 4096, 512, 14336),
        ("mm_m", "mul_mm_cm1", "q4_K", 4096, 64, 14336), ("mm_n32", "mul_mm_cm1", "q4_K", 4096, 32, 14336),
        ("mm_n16", "mul_mm_cm1", "q4_K", 4096, 16, 14336), ("mv_q8", "mul_mat_vecq", "q8_0", 4096, 1, 14336),
        ("mv_q4k_n1", "mul_mat_vecq", "q4_K", 4096, 1, 14336), ("mv_q4k_n4", "mul_mat_vecq", "q4_K", 4096, 4, 14336),
    ),
}

def _get_verified_winners(archive: ConstrainedMapElitesArchive, device: str, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    return {slot: res for slot, op, qt, m, n, k in _WINNER_SPECS[device] if (res := select_device_winner(archive, device, op, qt, m, n, k, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)) is not None}

def select_turing_winner(archive: ConstrainedMapElitesArchive, op: str, quant: str, m: int, n: int, k: int, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Optional[Tuple[KernelGenome, float, float, str]]:
    return select_device_winner(archive, "nvidia_turing", op, quant, m, n, k, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)
def select_intel_gen9_winner(archive: ConstrainedMapElitesArchive, op: str, quant: str, m: int, n: int, k: int, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Optional[Tuple[KernelGenome, float, float, str]]:
    return select_device_winner(archive, "intel_uhd_gen9", op, quant, m, n, k, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)
def select_amd_rdna2_winner(archive: ConstrainedMapElitesArchive, op: str, quant: str, m: int, n: int, k: int, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Optional[Tuple[KernelGenome, float, float, str]]:
    return select_device_winner(archive, "amd_rdna2", op, quant, m, n, k, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)
def get_verified_intel_gen9_winners(archive: ConstrainedMapElitesArchive, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    return _get_verified_winners(archive, "intel_uhd_gen9", min_speedup_pct, require_hardware=require_hardware)
def get_verified_amd_rdna2_winners(archive: ConstrainedMapElitesArchive, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    return _get_verified_winners(archive, "amd_rdna2", min_speedup_pct, require_hardware=require_hardware)
def get_verified_turing_winners(archive: ConstrainedMapElitesArchive, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    return _get_verified_winners(archive, "nvidia_turing", min_speedup_pct, require_hardware=require_hardware)

def _validate_turing_cm1_lowerable(slot: str, g: KernelGenome) -> None:
    if g.op != "mul_mm_cm1":
        return
    if bad := [m for c, m in ((g.k_loop_unroll != 1, f"k_loop_unroll={g.k_loop_unroll} (expected 1)"), (g.load_unroll != 1, f"load_unroll={g.load_unroll} (expected 1)"), (g.b_row_major != 1, f"b_row_major={g.b_row_major} (expected 1)"), (g.swizzle_a is not None, f"swizzle_a={g.swizzle_a!r} (expected None)"), (g.swizzle_b is not None, f"swizzle_b={g.swizzle_b!r} (expected None)")) if c]:
        raise ValueError(f"Unlowerable mul_mm_cm1 winner in slot {slot!r} ({g.quant_type}): {', '.join(bad)}")

def _parse_existing_nv_l_overrides(existing_block: str) -> Dict[str, Tuple[Tuple[int, ...], Tuple[int, int, int], int, str]]:
    parsed: Dict[str, Tuple[Tuple[int, ...], Tuple[int, int, int], int, str]] = {}
    for m in re.finditer(r"            (?:\} else )?if \((?P<cond>.*?)\) \{\n(?P<body>.*?)(?=\n            (?:\} else if |\}\n))", existing_block, re.DOTALL):
        types, body = re.findall(r"type\s*==\s*(GGML_TYPE_[A-Z0-9_]+)", m.group("cond")), m.group("body")
        wt_m = re.search(r"wt_[a-zA-Z0-9_]+\s*=\s*\{\s*([^}]+?)\s*\}", body)
        tc_m = re.search(r"tc_mmq_(?:q8_nv|nv_l)\[2\]\s*=\s*\{\s*wt_[a-zA-Z0-9_]+\s*,\s*\{\s*(\d+)u?\s*,\s*(\d+)u?\s*,\s*(\d+)u?\s*\}\s*,\s*(\d+)u?\s*\}", body)
        if not types or not wt_m or not tc_m or len(wt_v := tuple(int(t.rstrip("uU")) for t in re.findall(r"\d+u?", wt_m.group(1)))) != 11:
            continue
        cmts = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("//")]
        cmt = cmts[0] if len(cmts) == 1 else "// Preserved landed NVIDIA Turing+ coopmat1 large-tile override:"
        for es in types:
            parsed[es] = (wt_v, (int(tc_m.group(1)), int(tc_m.group(2)), int(tc_m.group(3))), int(tc_m.group(4)), cmt)
    return parsed

def _apply_q8_1_mmvq_branches(src: str, existing_re: re.Pattern[str], br_str: str, label: str, *, legacy_req_sg: bool) -> str:
    if existing_re.search(src) or _CREATE_Q8_1_MODERN in src:
        return _subn_or_replace(src, existing_re, _CREATE_Q8_1_MODERN, br_str + _CREATE_Q8_1_MODERN, label)
    hdr = "                    uint32_t den_rows = rows;\n" + ("                    uint32_t req_sg_int = subgroup_size_int;\n" if legacy_req_sg else "") + "                    std::vector<uint32_t> mmvq_spec = { wg_size_subgroup_int, rows, i + 1 };\n"
    tail = _CREATE_Q8_1_MODERN if legacy_req_sg else _CREATE_Q8_1_MODERN.replace("req_sg_int);", "subgroup_size_int);")
    return _replace_exact(src, _CREATE_Q8_1_LEGACY, hdr + br_str + tail, 1, label)

def _patch_ggml_vulkan_cpp(cpp_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
    for slot, pair in winners.items():
        _validate_turing_cm1_lowerable(slot, pair[0])
    src = cpp_src

    if (mm_m := winners.get("mm_m")) is not None:
        g, spd, _, _ = mm_m
        anchor = _find_first_anchor(src, (
            "        if (ggml_vk_is_apple_agx_tuned(device->driver_id) && !device->tunables.agx_tuning_disabled) {\n            if (!device->coopmat_support) {",
            "        if (ggml_vk_is_honeykrisp(device->driver_id) && !device->tunables.agx_tuning_disabled) {\n            if (!device->coopmat_support) {",
            "        if (ggml_vk_is_apple_agx_tuned(device->driver_id) && !device->tunables.agx_tuning_disabled) {",
            "        if (ggml_vk_is_honeykrisp(device->driver_id) && !device->tunables.agx_tuning_disabled) {",
        ), "AGX tuning anchor in ggml-vulkan.cpp")
        block = (
            "        if (!device->tunables.agx_tuning_disabled &&\n            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            "            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n            device->coopmat_support) {\n"
            f"        // Evolved medium tile (+{spd:.2f}% on RTX 2060):\n"
            f"        m_warptile_mmq   = {{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, tm_m, tn_m, tk_m, {g.warp_size} }};\n"
            f"        m_mmq_wg_denoms  = {{ {g.bm}, {g.bn}, 1 }};\n        }}\n\n" + anchor
        )
        ex_re = re.compile(r"        if \(!device->tunables.agx_tuning_disabled &&\n            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n            device->coopmat_support\) \{\n        // Evolved medium tile .*?\n        \}\n\n" + re.escape(anchor), re.DOTALL)
        src = _subn_or_replace(src, ex_re, anchor, block, "Turing medium-tile block in ggml-vulkan.cpp")

    incoming_nv_l = {
        es: ((g.block_size, g.bm, g.bn, g.bk, g.wm, g.wn, g.wmiter, g.tm, g.tn, g.tk, g.warp_size), (g.bm, g.bn, 1), max(g.bk, 32), f"// Evolved by Sandrune-Evolve (ABBA +{spd:.2f}% on RTX 2060):")
        for sk, es in (("mm_l_q8", "GGML_TYPE_Q8_0"), ("mm_l", "GGML_TYPE_Q4_K"), ("mm_l_q5_k", "GGML_TYPE_Q5_K"), ("mm_l_q6_k", "GGML_TYPE_Q6_K"))
        if sk in winners for g, spd, _, _ in (winners[sk],)
    }
    if incoming_nv_l:
        has_bcol = "const bool use_bcol = device->fp16 && ggml_vk_nv_q1_0_bcol(device, type, false);" in src
        if has_bcol:
            cm1_tail = (
                "            const bool use_bcol = device->fp16 && ggml_vk_nv_q1_0_bcol(device, type, false);\n"
                "            if (device->coopmat_acc_f16_support) {\n"
                "                if (use_bcol) {\n"
                "                    cm1_create_quant({type, GGML_TYPE_F32, false, true},  %s, \"matmul_quant_f32_f16acc_bcol\", matmul_quant_f32_f16acc_cm1_bcol_len, matmul_quant_f32_f16acc_cm1_bcol_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                    cm1_create_quant({type, GGML_TYPE_F16, false, true},  %s, \"matmul_quant_f16_f16acc_bcol\", matmul_quant_f16_f16acc_cm1_bcol_len, matmul_quant_f16_f16acc_cm1_bcol_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                } else {\n"
                "                    cm1_create_quant({type, GGML_TYPE_F32, false, true},  %s, \"matmul_quant_f32_f16acc\", matmul_quant_f32_f16acc_cm1_len, matmul_quant_f32_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                    cm1_create_quant({type, GGML_TYPE_F16, false, true},  %s, \"matmul_quant_f16_f16acc\", matmul_quant_f16_f16acc_cm1_len, matmul_quant_f16_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                }\n"
                "            }\n"
                "            if (device->coopmat_acc_f32_support) {\n"
                "                if (use_bcol) {\n"
                "                    cm1_create_quant({type, GGML_TYPE_F32, false, false}, %s, \"matmul_quant_f32_bcol\", matmul_quant_f32_cm1_bcol_len, matmul_quant_f32_cm1_bcol_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                    cm1_create_quant({type, GGML_TYPE_F16, false, false}, %s, \"matmul_quant_f16_bcol\", matmul_quant_f16_cm1_bcol_len, matmul_quant_f16_cm1_bcol_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                } else {\n"
                "                    cm1_create_quant({type, GGML_TYPE_F32, false, false}, %s, \"matmul_quant_f32\", matmul_quant_f32_cm1_len, matmul_quant_f32_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                    cm1_create_quant({type, GGML_TYPE_F16, false, false}, %s, \"matmul_quant_f16\", matmul_quant_f16_cm1_len, matmul_quant_f16_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                }\n"
                "            }\n        }"
            )
            n_tail_slots = 8
            ex_nv_re = re.compile(
                r"        for \(const auto type : non_lut_quant_types\) \{\n            const std::vector<vk_tile_config> \* tc_q = &tc_mmq;\n            std::vector<vk_tile_config> tc_mmq_(?:q8_nv|nv_l);.*?"
                r"            const bool use_bcol = device->fp16 && ggml_vk_nv_q1_0_bcol\(device, type, false\);.*?"
                r"                \} else \{\n                    cm1_create_quant\(\{type, GGML_TYPE_F32, false, false\}, \*tc_q, \"matmul_quant_f32\", matmul_quant_f32_cm1_len, matmul_quant_f32_cm1_data, sizeof\(vk_mat_mat_push_constants\), 3\);\n"
                r"                    cm1_create_quant\(\{type, GGML_TYPE_F16, false, false\}, \*tc_q, \"matmul_quant_f16\", matmul_quant_f16_cm1_len, matmul_quant_f16_cm1_data, sizeof\(vk_mat_mat_push_constants\), 3\);\n                \}\n            \}\n        \}",
                re.DOTALL,
            )
        else:
            cm1_tail = (
                "            if (device->coopmat_acc_f16_support) {\n"
                "                cm1_create_quant({type, GGML_TYPE_F32, false, true},  %s, \"matmul_quant_f32_f16acc\", matmul_quant_f32_f16acc_cm1_len, matmul_quant_f32_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                cm1_create_quant({type, GGML_TYPE_F16, false, true},  %s, \"matmul_quant_f16_f16acc\", matmul_quant_f16_f16acc_cm1_len, matmul_quant_f16_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n            }\n"
                "            if (device->coopmat_acc_f32_support) {\n"
                "                cm1_create_quant({type, GGML_TYPE_F32, false, false}, %s, \"matmul_quant_f32\",        matmul_quant_f32_cm1_len,        matmul_quant_f32_cm1_data,        sizeof(vk_mat_mat_push_constants), 3);\n"
                "                cm1_create_quant({type, GGML_TYPE_F16, false, false}, %s, \"matmul_quant_f16\",        matmul_quant_f16_cm1_len,        matmul_quant_f16_cm1_data,        sizeof(vk_mat_mat_push_constants), 3);\n            }\n        }"
            )
            n_tail_slots = 4
            ex_nv_re = re.compile(
                r"        for \(const auto type : non_lut_quant_types\) \{\n            const std::vector<vk_tile_config> \* tc_q = &tc_mmq;\n            std::vector<vk_tile_config> tc_mmq_(?:q8_nv|nv_l);.*?"
                r"            if \(device->coopmat_acc_f32_support\) \{\n                cm1_create_quant\(\{type, GGML_TYPE_F32, false, false\}, \*tc_q, \"matmul_quant_f32\",        matmul_quant_f32_cm1_len,        matmul_quant_f32_cm1_data,        sizeof\(vk_mat_mat_push_constants\), 3\);\n"
                r"                cm1_create_quant\(\{type, GGML_TYPE_F16, false, false\}, \*tc_q, \"matmul_quant_f16\",        matmul_quant_f16_cm1_len,        matmul_quant_f16_cm1_data,        sizeof\(vk_mat_mat_push_constants\), 3\);\n            \}\n        \}", re.DOTALL,
            )
        merged = {**(_parse_existing_nv_l_overrides(m.group(0)) if (m := ex_nv_re.search(src)) else {}), **incoming_nv_l}
        canon = ["GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K", "GGML_TYPE_Q6_K"]
        ordered = [t for t in canon if t in merged] + sorted(t for t in merged if t not in canon)
        brs = [
            f"            {'if' if i == 0 else '} else if'} (type == {es} && !device->tunables.agx_tuning_disabled &&\n                device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n                device->architecture != vk_device_architecture::NVIDIA_PRE_TURING &&\n"
            f"                device->coopmat_m == {wt[7]}u && device->coopmat_n == {wt[8]}u && device->coopmat_k == {wt[9]}u &&\n                mm_warp_8 == {wt[10]}u && tc_mmq.size() > 2u) {{\n"
            f"                const std::vector<uint32_t> wt_nv_l_{i} = {{ {', '.join(f'{v}u' for v in wt)} }};\n                if (ggml_vk_matmul_shmem_support(device, wt_nv_l_{i}, false, {es})) {{\n"
            f"                    tc_mmq_nv_l = tc_mmq;\n                    {cmt}\n                    tc_mmq_nv_l[2] = {{ wt_nv_l_{i}, {{ {den[0]}u, {den[1]}u, {den[2]}u }}, {al}u }};\n                    tc_q = &tc_mmq_nv_l;\n                }}"
            for i, es in enumerate(ordered) for wt, den, al, cmt in (merged[es],)
        ] + ["            }"]
        nv_blk = "        for (const auto type : non_lut_quant_types) {\n            const std::vector<vk_tile_config> * tc_q = &tc_mmq;\n            std::vector<vk_tile_config> tc_mmq_nv_l;\n" + "\n".join(brs) + "\n" + (cm1_tail % (("*tc_q",) * n_tail_slots))
        src = _subn_or_replace(src, ex_nv_re, "        for (const auto type : non_lut_quant_types) {\n" + (cm1_tail % (("tc_mmq",) * n_tail_slots)), nv_blk, "cm1 non_lut_quant_types loop anchor in ggml-vulkan.cpp")

    mm_n32, mm_n16 = winners.get("mm_n32"), winners.get("mm_n16")
    if mm_n32 is not None or mm_n16 is not None:
        n_anc = "        const uint32_t wm = (agx_narrow && bn == 32u && bm == 128u) ? 32u\n                          : (bn == 8u) ? 16u\n                          : (subgroup_size > 32 ? 32u : 16u);\n        const uint32_t wn = std::min(bn, subgroup_size > 64 ? 32u : 16u);\n        const uint32_t subgroup_count = (bm / wm) * (bn / wn);\n        const uint32_t workgroup_size = subgroup_count * subgroup_size;"
        ovs = []
        for tbn, pair in ((32, mm_n32), (16, mm_n16)):
            if pair is None:
                continue
            src = re.sub(rf"        if \(bn == {tbn}u && type == GGML_TYPE_Q4_K && !device->tunables.agx_tuning_disabled &&\n            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n.*?            return;\n        \}}\n", "", src, flags=re.DOTALL)
            g, spd, _, _ = pair
            ws = f"{{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, tm, tn, tk, {g.warp_size} }}"
            ovs.append(
                f"        if (bn == {tbn}u && type == GGML_TYPE_Q4_K && !device->tunables.agx_tuning_disabled &&\n            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
                f"            subgroup_size == {g.warp_size}u && tm == {g.tm}u && tn == {g.tn}u && tk == {g.tk}u &&\n            ggml_vk_matmul_shmem_support(device, {ws}, false, type)) {{\n"
                f"            // Evolved narrow_n{tbn} by Sandrune-Evolve (ABBA +{spd:.2f}% on RTX 2060)\n            configs.push_back({{ {ws}, {{ {g.bm}, {g.bn}, 1 }}, {max(g.bk, 32)}u, {g.bn}u }});\n            return;\n        }}"
            )
        src = _replace_exact(src, n_anc, "\n".join(ovs) + "\n" + n_anc, 1, "add_narrow_n_cm1_tile anchor in ggml-vulkan.cpp")

    mv_q8, mv_q4k_n1, mv_q4k_n4 = winners.get("mv_q8"), winners.get("mv_q4k_n1"), winners.get("mv_q4k_n4")
    q8_r = mv_q8[0].num_rows if (mv_q8 and mv_q8[0].num_rows != 2) else None
    q4_1r = mv_q4k_n1[0].num_rows if (mv_q4k_n1 and mv_q4k_n1[0].num_rows != 4) else None
    q4_4r = mv_q4k_n4[0].num_rows if (mv_q4k_n4 and mv_q4k_n4[0].num_rows != 4) else None
    if q8_r is not None or q4_1r is not None or q4_4r is not None:
        old_rows = (
            "                    if (nv_turing_plus_dmmv) {\n                        // Empirically tuned on Turing (RTX 2060): amortizes Q8_1 loads across rows\n"
            "                        // (+13%..+58% n=1, +42% K=4096, 2.16x..2.17x n=4..8 batched decode).\n"
            "                        if (shader.type == GGML_TYPE_Q4_K || shader.type == GGML_TYPE_Q5_K ||\n                            shader.type == GGML_TYPE_Q3_K || shader.type == GGML_TYPE_Q6_K ||\n"
            "                            shader.type == GGML_TYPE_IQ3_XXS || shader.type == GGML_TYPE_IQ3_S ||\n                            shader.type == GGML_TYPE_IQ4_XS || shader.type == GGML_TYPE_MXFP4) {\n"
            "                            rows = 4u;\n                        } else if ((shader.type == GGML_TYPE_Q5_0 || shader.type == GGML_TYPE_IQ4_NL ||\n"
            "                                    shader.type == GGML_TYPE_Q2_K || shader.type == GGML_TYPE_Q8_0) && i > 0) {\n                            rows = 4u;\n"
            "                        } else if (shader.type == GGML_TYPE_Q4_0 || shader.type == GGML_TYPE_IQ4_NL ||\n                                   shader.type == GGML_TYPE_Q8_0) {\n                            rows = 2u;\n                        }\n                    }"
        )
        clauses = (
            ([("shader.type == GGML_TYPE_Q8_0 && i == 0", q8_r)] if q8_r is not None else [])
            + ([("shader.type == GGML_TYPE_Q4_K", q4_1r)] if (q4_1r is not None and q4_1r == q4_4r)
               else ([("shader.type == GGML_TYPE_Q4_K && i == 0", q4_1r)] if q4_1r is not None else []) + ([("shader.type == GGML_TYPE_Q4_K && i > 0", q4_4r)] if q4_4r is not None else []))
        )
        tr = old_rows + "\n                    if (nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING) {\n" + "".join(f"                        if ({c}) {{\n                            rows = {r}u;\n                        }}\n" for c, r in clauses) + "                    }"
        src = _subn_or_replace(src, re.compile(re.escape(old_rows) + r"\n                    if \(nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING\) \{.*?\n                    \}", re.DOTALL), old_rows, tr, "nv_turing_plus_dmmv rows anchor")

    ms_brs = []
    for es, pair, cc in (("GGML_TYPE_Q8_0", mv_q8, "i == 0"), ("GGML_TYPE_Q4_K", mv_q4k_n1, "i == 0"), ("GGML_TYPE_Q4_K", mv_q4k_n4, "i > 0")):
        if pair is None:
            continue
        g = pair[0]
        wm = "DMMV_WG_SIZE_SUBGROUP" if g.reduction == "subgroup_no_shmem" else "DMMV_WG_SIZE_LARGE"
        n_wg, n_q8 = g.reduction == "subgroup_no_shmem" and g.block_size != g.warp_size, g.quant_type == "q8_0" and g.use_hoist == 1
        n_sp = g.k_unroll != 4 or (g.use_hoist == 0 and g.quant_type == "q4_K") or n_q8
        if not n_wg and not n_sp:
            continue
        br = [f"                    {'if' if not ms_brs else '} else if'} (nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING &&", f"                        w == {wm} && {cc} && shader.type == {es}) {{"]
        if n_wg:
            br.extend([f"                        mmvq_spec[0] = {g.block_size}u;", f"                        den_rows = rows * {max(1, g.block_size // max(1, g.warp_size))}u;"])
        if n_sp:
            br.extend([f"                        mmvq_spec.push_back({g.k_unroll}u);", f"                        mmvq_spec.push_back({1 if g.use_hoist != 0 else 0}u);"] + (["                        mmvq_spec.push_back(1u);"] if n_q8 else []))
        ms_brs.append("\n".join(br))
    if ms_brs:
        ex_re = re.compile(r"                    if \(nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING &&.*?\n                    \}\n" + re.escape(_CREATE_Q8_1_MODERN), re.DOTALL)
        src = _apply_q8_1_mmvq_branches(src, ex_re, "\n".join(ms_brs) + "\n                    }\n", "q8_1 pipeline create anchor", legacy_req_sg=False)

    sg_ovs = [
        f"    if (b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&\n        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n        ctx->device->architecture == vk_device_architecture::NVIDIA_TURING &&\n        a_type == {es} && {cc}) {{\n        // Evolved by Sandrune-Evolve: {cmt} (+{p[1]:.2f}%)\n        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;\n    }}"
        for p, es, cc, cmt in ((mv_q8, "GGML_TYPE_Q8_0", "num_cols == 1u", "DMMV_WG_SIZE_SUBGROUP avoids shmem reduction"), (mv_q4k_n1, "GGML_TYPE_Q4_K", "num_cols == 1u", "DMMV_WG_SIZE_SUBGROUP avoids reg cliff"), (mv_q4k_n4, "GGML_TYPE_Q4_K", "num_cols > 1u", "DMMV_WG_SIZE_SUBGROUP for batched MMVQ"))
        if p is not None and p[0].reduction == "subgroup_no_shmem"
    ]
    if sg_ovs:
        wg_p = (
            "            if ((intel_gen9_q6_sb8_n1 ? (m <= 8192) : (m < 4096)) && k >= 1024) {\n                dmmv_wg = DMMV_WG_SIZE_LARGE;\n            }\n        } else {\n"
            "            // Intel Gen9 non-DP4A (24 EUs): DMMV_WG_SIZE_SUBGROUP already saturates all EUs above m=512\n            // for quantized n=1 decode and avoids shared-memory reduction barriers (+14.2% LFM2.5-1.2B Q8_0,\n"
            "            // +11.0% LFM3-1.7B Q4_K_M, +6.4% Qwen3.5-4B Q8_0, +1.5% Qwen3.5-4B Q4_K_M on Intel UHD CML GT2);\n            // keep non-quantized F16/F32/BF16 on LARGE (preserves intel_gen9_f16_n1 vec8-hybrid).\n"
            "            const uint32_t max_m = (!ctx->device->tunables.agx_tuning_disabled && num_cols == 1u &&\n                                    ggml_is_quantized(a_type) &&\n                                    ggml_vk_is_intel_gen9_non_dp4a(ctx->device)) ? 512u : 8192u;\n"
            "            if (m <= max_m && k >= 1024) {\n                dmmv_wg = DMMV_WG_SIZE_LARGE;\n            }\n        }\n    }\n\n"
        )
        wg_s = "    if (b_type == GGML_TYPE_Q8_1) {\n        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {\n            dmmv_wg = DMMV_WG_SIZE_SUBGROUP;\n        }"
        ex_sg = re.compile(re.escape(wg_p) + r"(?:    if \(b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&\n        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n        ctx->device->architecture == vk_device_architecture::NVIDIA_TURING &&.*?\n    \}\n)+" + re.escape("\n" + wg_s), re.DOTALL)
        src = _subn_or_replace(src, ex_sg, wg_p + wg_s, wg_p + "\n".join(sg_ovs) + "\n\n" + wg_s, "post-declaration ordinary dmmv_wg Q8_1 anchor")
    return src

def _patch_mul_mat_vecq_comp(mv_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
    mv_w = [winners[s] for s in ("mv_q8", "mv_q4k_n1", "mv_q4k_n4", "mv_q40_n1", "mv_q8_n1") if s in winners]
    mv_q8 = winners.get("mv_q8") or winners.get("mv_q8_n1")
    n_msg = any(w[0].reduction == "subgroup_no_shmem" and w[0].block_size > w[0].warp_size for w in mv_w)
    n_q8h = mv_q8 is not None and mv_q8[0].use_hoist == 1
    n_kup = any(w[0].k_unroll != 4 for w in mv_w) and "layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;" not in mv_src
    n_hst = n_q8h or any(w[0].use_hoist == 0 and w[0].quant_type == "q4_K" for w in mv_w)
    if not n_msg and not n_kup and not n_hst:
        return mv_src
    src = mv_src
    if n_msg:
        for old, new, lbl in (
            ("    const uint tid = gl_LocalInvocationID.x;", "#ifdef USE_SUBGROUP_ADD_NO_SHMEM\n    const uint tid = gl_SubgroupInvocationID;\n    const uint eff_bs = gl_SubgroupSize;\n#else\n    const uint tid = gl_LocalInvocationID.x;\n    const uint eff_bs = BLOCK_SIZE;\n#endif", "tid"),
            ("    const uint col_stride = K_PER_ITER * BLOCK_SIZE;", "    const uint col_stride = K_PER_ITER * eff_bs;", "col_stride"),
            ("    const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);", "#ifdef USE_SUBGROUP_ADD_NO_SHMEM\n    const uint first_row = NUM_ROWS * ((gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z) * gl_NumSubgroups + gl_SubgroupID);\n#else\n    const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);\n#endif", "first_row"),
        ):
            if new not in src:
                src = _replace_exact(src, old, new, 1, f"{lbl} in mul_mat_vecq.comp")
    if n_kup or n_hst:
        if n_q8h:
            oh = "#if (defined(DATA_A_QUANT_LEGACY) && !(defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8))) || defined(DATA_A_MXFP4) || (defined(DATA_A_IQ4_NL) && !(defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8)))"
            nh = oh.replace("defined(DATA_A_QUANT_LEGACY) &&", "defined(DATA_A_QUANT_LEGACY) && !defined(DATA_A_Q8_0) &&", 1)
            oh4, nh4 = oh[:-1] + " && !defined(IQ4_NL_SB4))", nh[:-1] + " && !defined(IQ4_NL_SB4))"
            if nh not in src and nh4 not in src:
                src = _replace_exact(src, *( (oh4, nh4) if oh4 in src else (oh, nh) ), 1, "MMVQ_USE_HOIST Q8_0 guard in mul_mat_vecq.comp")
        ls, ku, hd, qd = "layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;", "layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;", "layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;", "layout(constant_id = 5) const uint MMVQ_Q8_HOIST = 0u;"
        for cond, prev, decl, lbl in ((True, ls, ku, "local_size_x_id"), (n_hst, ku, hd, "MMVQ_ALLOW_HOIST"), (n_q8h, hd, qd, "MMVQ_Q8_HOIST")):
            if cond and decl not in src:
                src = _replace_exact(src, prev, prev + "\n" + decl, 1, f"{lbl} in mul_mat_vecq.comp")
        if n_hst:
            gp = "(defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8))"
            gs = gp + " || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB4))"
            def _mk_ih(q8: bool, g: str, alw: bool) -> str:
                q8_blk = "#elif defined(DATA_A_Q8_0) && !defined(Q8_0_SB8)\n    const bool hoist_a = (MMVQ_Q8_HOIST != 0u);\n" if q8 else ""
                cond_expr = "hoist_a && MMVQ_ALLOW_HOIST != 0u" if alw else "hoist_a"
                return (
                    f"#if MMVQ_USE_HOIST\n"
                    f"    // Load and unpack the weight block once per row, then reuse it for all columns.\n"
                    f"#if {g}\n"
                    f"    const bool hoist_a = (NUM_COLS > 1u);\n"
                    f"{q8_blk}#else\n"
                    f"    const bool hoist_a = true;\n"
                    f"#endif\n"
                    f"    a_tile a_tiles[NUM_ROWS];\n"
                    f"    if ({cond_expr}) {{\n"
                    f"        uint ibi = first_row*p.ncols;\n"
                    f"        [[unroll]] for (uint n = 0; n < num_rows; ++n) {{\n"
                    f"            const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n"
                    f"            ibi += p.ncols;\n"
                    f"            a_tiles[n] = load_a_tile(a_block_idx, b_qs_idx);\n"
                    f"        }}\n"
                    f"    }}\n#endif"
                )
            oi, ois, ai, ais, qi, qis = _mk_ih(False, gp, False), _mk_ih(False, gs, False), _mk_ih(False, gp, True), _mk_ih(False, gs, True), _mk_ih(True, gp, True), _mk_ih(True, gs, True)
            if n_q8h and qi not in src and qis not in src:
                src = _replace_exact(src, *next(((a, b) for a, b in ((ais, qis), (ai, qi), (ois, qis), (oi, qi)) if a in src), (oi, qi)), 1, "iter hoist block in mul_mat_vecq.comp")
            elif not n_q8h and not any(x in src for x in (ai, ais, qi, qis)):
                src = _replace_exact(src, *((ois, ais) if ois in src else (oi, ai)), 1, "iter hoist block in mul_mat_vecq.comp")
            odot = "#if MMVQ_USE_HOIST\n        if (hoist_a) {\n            [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n                temp[j][n] += dot_a_tile(a_tiles[n]);\n            }\n        } else {\n            uint ibi = first_row*p.ncols;\n            [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n                const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n                ibi += p.ncols;\n                temp[j][n] += dot_a_tile(load_a_tile(a_block_idx, b_qs_idx));\n            }\n        }\n#else\n        uint ibi = first_row*p.ncols;\n        [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n            const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n            ibi += p.ncols;\n            temp[j][n] += mmvq_dot_product(a_block_idx, b_qs_idx);\n        }\n#endif"
            ndot = odot.replace("if (hoist_a) {", "if (hoist_a && MMVQ_ALLOW_HOIST != 0u) {", 1)
            if ndot not in src:
                src = _replace_exact(src, odot, ndot, 1, "iter dot block in mul_mat_vecq.comp")
        if "if (MMVQ_K_UNROLL == 1u) {" not in src:
            olp = "    while (num_iters >= 4) {\n        // Manually partially unroll the loop\n        [[unroll]] for (uint k = 0; k < 4; ++k) {\n            iter(temp, first_row, num_rows, col, b_qs_idx);\n            col += col_stride;\n        }\n\n        num_iters -= 4;\n    }\n\n    if (num_iters >= 2) {\n        // Manually partially unroll the loop\n        iter(temp, first_row, num_rows, col, b_qs_idx);\n        col += col_stride;\n        iter(temp, first_row, num_rows, col, b_qs_idx);\n        col += col_stride;\n        num_iters -= 2;\n    }\n\n    if (num_iters > 0) {\n        iter(temp, first_row, num_rows, col, b_qs_idx);\n    }"
            ind = "\n".join(("    " + ln if ln else "") for ln in olp.splitlines())
            nlp = f"    if (MMVQ_K_UNROLL == 1u) {{\n        while (num_iters > 0u) {{\n            iter(temp, first_row, num_rows, col, b_qs_idx);\n            col += col_stride;\n            num_iters--;\n        }}\n    }} else if (MMVQ_K_UNROLL == 2u) {{\n        while (num_iters >= 2u) {{\n            [[unroll]] for (uint k = 0; k < 2; ++k) {{\n                iter(temp, first_row, num_rows, col, b_qs_idx);\n                col += col_stride;\n            }}\n            num_iters -= 2u;\n        }}\n        if (num_iters > 0u) {{\n            iter(temp, first_row, num_rows, col, b_qs_idx);\n        }}\n    }} else {{\n{ind}\n    }}"
            src = _replace_exact(src, olp, nlp, 1, "K loop in mul_mat_vecq.comp")
        if n_hst:
            ot = "#if MMVQ_USE_HOIST\n        // Pass the known tail size to allow unrolling.\n        if (NUM_ROWS == 2u) {"
            nt = ot.replace("if (NUM_ROWS == 2u)", "if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u)", 1)
            if nt not in src:
                src = _replace_exact(src, ot, nt, 1, "tail guard in mul_mat_vecq.comp")
    return src

def _export_device_patch(
    archive_path: Path, out_patch: Path, label: str, get_winners_fn: Callable[..., Dict[str, Tuple[KernelGenome, float, float, str]]],
    patchers: Sequence[Tuple[str, Callable[[str, Dict[str, Tuple[KernelGenome, float, float, str]]], str]]],
    min_speedup_pct: float, require_hardware: bool,
) -> Path:
    winners = get_winners_fn(ConstrainedMapElitesArchive.load(archive_path), min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)
    if not winners:
        raise RuntimeError(f"No verified {label} winners (>= {min_speedup_pct}% ABBA speedup & parity OK & > Random Search) in {archive_path}")
    diffs = [d for rel, fn in patchers for old in ((REPO_ROOT / rel).read_text(encoding="utf-8"),) if (d := _unified_diff(rel, old, fn(old, winners)))]
    full = "".join(diffs)
    _ensure_ascii(full, f"exported {label} patch")
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    out_patch.write_text(full, encoding="utf-8")
    return out_patch

def export_turing_patch(archive_path: Path = DEFAULT_ARCHIVE_PATH, out_patch: Path = DEFAULT_PATCH_PATH, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Path:
    return _export_device_patch(archive_path, out_patch, "NVIDIA Turing", get_verified_turing_winners, ((_CPP_REL, _patch_ggml_vulkan_cpp), (_MV_REL, _patch_mul_mat_vecq_comp)), min_speedup_pct, require_hardware)

def patch_sha256(patch_path: Path) -> str:
    return hashlib.sha256(patch_path.read_bytes()).hexdigest()

def exported_production_genome(genome: KernelGenome) -> KernelGenome:
    if genome.op == "mul_mm_cm1":
        return replace(genome, shmem_pad=4, k_loop_unroll=1, load_unroll=1, b_row_major=1, stage_alias_buf_a=1 if (genome.f16acc == 1 and genome.quant_type != "bf16") else 0, swizzle_a=None, swizzle_b=None)
    if genome.op == "mul_mm_scalar":
        return replace(genome, shmem_pad=1, load_unroll=1, b_row_major=0, stage_alias_buf_a=0, swizzle_a=None, swizzle_b=None)
    return replace(genome, lane_perm=None) if genome.op == "mul_mat_vecq" else genome

def _split_intel_warptile_sections(block_body: str) -> Tuple[List[str], List[str], List[str]]:
    buckets: Tuple[List[str], List[str], List[str]] = ([], [], [])
    prefixes = (("s_warptile", "s_mmq_wg_denoms", "s_align"), ("m_warptile ", "m_warptile=", "m_warptile_id", "m_wg_denoms"), ("m_warptile_mmq", "m_warptile_mmqid", "m_mmq_wg_denoms", "m_align"))
    pending: Optional[str] = None
    for raw_ln in block_body.splitlines():
        st = raw_ln.strip()
        if not st or "Evolved by Sandrune-Evolve:" in st:
            continue
        if st.startswith(("// Small tile", "// Medium F16", "// Medium quant")):
            pending = raw_ln
            continue
        for idx, pfx in enumerate(prefixes):
            if st.startswith(pfx):
                if pending is not None:
                    buckets[idx].append(pending)
                    pending = None
                buckets[idx].append(raw_ln)
                break
    return buckets

def _patch_intel_ggml_vulkan_cpp(cpp_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
    src = cpp_src
    mm_m_q4k, mm_s_q4k, mm_m_f16 = winners.get("mm_m_q4k"), winners.get("mm_s_q4k"), winners.get("mm_m_f16")
    ex_wt_re = re.compile(r"        if \(device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled\) \{\n(.*?)\n        \}", re.DOTALL)
    ex_m = list(ex_wt_re.finditer(src))
    ex_s, ex_mf, ex_mq = _split_intel_warptile_sections(ex_m[0].group(1)) if ex_m else ([], [], [])
    _require_anchor(len(ex_m) <= 1, f"Expected <=1 existing Intel non-coopmat tuning block, found {len(ex_m)}")

    def _wt(g: KernelGenome, bk: Optional[int] = None) -> str:
        return f"{{ {g.block_size}, {g.bm}, {g.bn}, {g.bk if bk is None else bk}, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }}"

    lines = ["        if (device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled) {", "            // Evolved by Sandrune-Evolve: eliminate Gen9 >128-GRF spills -> SIMD16"]
    sec_specs = (
        (mm_s_q4k, ex_s, lambda g, s: [f"            // Small tile (ABBA +{s:.2f}% on Intel UHD 630):", f"            s_warptile       = {_wt(g, 32)};", f"            s_warptile_mmq   = {_wt(g)};", f"            s_warptile_id    = {_wt(g, 32)};", f"            s_warptile_mmqid = {_wt(g, 32)};", f"            s_mmq_wg_denoms  = s_wg_denoms = {{ {g.bm}, {g.bn}, 1 }};", "            s_align          = 32;"]),
        (mm_m_f16, ex_mf, lambda g, s: [f"            // Medium F16 tile (ABBA +{s:.2f}% on Intel UHD 630):", f"            m_warptile       = {_wt(g, 32)};", f"            m_warptile_id    = {_wt(g, 32)};", f"            m_wg_denoms      = {{ {g.bm}, {g.bn}, 1 }};"]),
        (mm_m_q4k, ex_mq, lambda g, s: [f"            // Medium quant tile (ABBA +{s:.2f}% on Intel UHD 630):", f"            m_warptile_mmq   = {_wt(g)};", f"            m_warptile_mmqid = {_wt(g, 32)};", f"            m_mmq_wg_denoms  = {{ {g.bm}, {g.bn}, 1 }};", "            m_align          = 32;"]),
    )
    for pair, ex_l, fn in sec_specs:
        lines.extend(fn(pair[0], pair[1]) if pair is not None else ex_l)
    lines.append("        }")
    wt_blk = "\n".join(lines)
    anchor = "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support) {"
    src = _subn_or_replace(src, ex_wt_re, anchor, wt_blk if ex_m else (wt_blk + "\n\n" + anchor), "Intel coopmat tuning anchor in ggml-vulkan.cpp")

    if (mm_m_q4k and mm_m_q4k[0].bk == 64) or (mm_s_q4k and mm_s_q4k[0].bk == 64):
        bk64_g = "            if (device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled &&\n                tc.warptile.size() > 3 && tc.warptile[3] == 64) {"
        if bk64_g in src:
            _require_anchor(src.count(bk64_g) == 1 and "ggml_vk_agx_bk64_safe(key.type_a)" in src, "Existing Intel BK=64 guard missing or duplicated")
        else:
            old_hk = _find_first_anchor(src, (
                "            if (device->coopmat_support && ggml_vk_is_apple_agx_tuned(device->driver_id) &&\n                tc.warptile.size() > 3 && tc.warptile[3] == 64) {",
                "            if (device->coopmat_support && ggml_vk_is_honeykrisp(device->driver_id) &&\n                tc.warptile.size() > 3 && tc.warptile[3] == 64) {",
            ), "create_mm_pipelines BK=64 clamp anchor in ggml-vulkan.cpp")
            src = _replace_exact(src, old_hk, bk64_g + "\n                if (!ggml_vk_agx_bk64_safe(key.type_a)) {\n                    tc.warptile[3] = 32;\n                    tc.align = 32;\n                } else {\n                    tc.align = 64;\n                }\n            }\n" + old_hk, 1, "create_mm_pipelines BK=64 clamp anchor")

    q_wins = [winners[k][0] for k in ("mm_m_q4k", "mm_s_q4k") if k in winners]
    roll_q = any(g.k_loop_unroll == 0 for g in q_wins) if q_wins else False
    roll_f16 = (mm_m_f16[0].k_loop_unroll == 0) if mm_m_f16 is not None else roll_q
    decl = "    const bool intel_roll_scalar_k = device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled;"
    if decl in src:
        _require_anchor(src.count(decl) == 1, "Expected single intel_roll_scalar_k decl in ggml-vulkan.cpp")
        fv = "1u;  // constantID=14: ROLL_SCALAR_K = true" if roll_f16 else "0u;  // constantID=14: ROLL_SCALAR_K = false"
        pat_f = re.compile(r"        \} else if \(intel_roll_scalar_k\) \{\n            if \(spec\.size\(\) <= 14\) spec\.resize\(15, 0u\);\n            spec\[14\] = [01]u;  // constantID=14: ROLL_SCALAR_K = (?:true|false)\n        \}")
        nf = f"        }} else if (intel_roll_scalar_k) {{\n            if (spec.size() <= 14) spec.resize(15, 0u);\n            spec[14] = {fv}\n        }}"
        if pat_f.search(src):
            src = _subn_exact(pat_f, lambda _m: nf, src, 1, "ggml_vk_mul_mm_spec ROLL_SCALAR_K in ggml-vulkan.cpp")
        elif "        } else if (intel_roll_scalar_k ||\n" in src:
            src = _replace_exact(src, "        } else if (intel_roll_scalar_k ||\n", nf[:-1] + "} else if (\n", 1, "ggml_vk_mul_mm_spec ROLL_SCALAR_K in ggml-vulkan.cpp")
        else:
            _require_anchor(False, "Existing intel_roll_scalar_k decl missing ROLL_SCALAR_K spec wiring in ggml-vulkan.cpp")
        cw, cwo = "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp, intel_roll_scalar_k, mm_wide_p16]", "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp, mm_wide_p16]"
        if roll_q and cwo in src:
            src = _replace_exact(src, cwo, cw, 1, "ggml_vk_mul_mm_spec_quant capture")
        elif not roll_q and cw in src:
            src = _replace_exact(src, cw, cwo, 1, "ggml_vk_mul_mm_spec_quant capture")
        pat_q = re.compile(r"            spec\.push_back\((?:intel_roll_scalar_k \? 1u : 0u|0u|1u)\);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K(?: = (?:true|false))?")
        nq = "            spec.push_back(intel_roll_scalar_k ? 1u : 0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K" if roll_q else "            spec.push_back(0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K = false"
        src = _subn_exact(pat_q, lambda _m: nq, src, 1, "ggml_vk_mul_mm_spec_quant ROLL_SCALAR_K in ggml-vulkan.cpp")
    elif roll_f16 or roll_q:
        def _mk_sp(wr: bool) -> str:
            cap = "[&device, agx_pad0_sp, intel_roll_scalar_k]" if wr else "[&device, agx_pad0_sp]"
            el = lambda flg: (f"        }} else if (intel_roll_scalar_k) {{\n            if (spec.size() <= 14) spec.resize(15, 0u);\n            spec[14] = {'1u;  // constantID=14: ROLL_SCALAR_K = true' if flg else '0u;  // constantID=14: ROLL_SCALAR_K = false'}\n") if wr else ""
            return (
                (f"{decl}\n\n" if wr else "")
                + f"    auto const &ggml_vk_mul_mm_spec = {cap}(std::vector<uint32_t> spec, bool aligned) {{\n        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {{\n            spec.push_back(0u);  // constantID=12: SHMEM_STRIDE_PAD = 0\n            spec.push_back(1u);  // constantID=13: APPLY_SLM_A_RESHAPE = true\n        }} else if (agx_pad0_sp) {{\n            spec.push_back(0u);\n            spec.push_back(0u);\n{el(roll_f16)}        }}\n        return spec;\n    }};\n\n"
                + f"    auto const &ggml_vk_mul_mm_spec_quant = {cap}(std::vector<uint32_t> spec, bool aligned, uint32_t type) {{\n        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n        spec.push_back(type);               // constantID=12: MmTypeA\n        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {{\n            spec.push_back(0u);  // constantID=13: SHMEM_STRIDE_PAD = 0\n            spec.push_back(1u);  // constantID=14: APPLY_SLM_A_RESHAPE = true\n        }} else if (agx_pad0_sp) {{\n            spec.push_back(0u);\n            spec.push_back(0u);\n{el(roll_q)}        }}\n        return spec;\n    }};"
            )
        src = _replace_exact(src, _mk_sp(False), _mk_sp(True), 1, "ggml_vk_mul_mm_spec anchors in ggml-vulkan.cpp")
    return src

def _extract_intel_mut_group(ordered: Sequence[Tuple[KernelGenome, float, float, str]]) -> Tuple[Optional[Any], Optional[Any], bool, Optional[int]]:
    pads = [w[0].shmem_pad for w in ordered if w[0].shmem_pad != 1]
    return (next((w[0].swizzle_a for w in ordered if swizzle_is_active(w[0].swizzle_a)), None), next((w[0].swizzle_b for w in ordered if swizzle_is_active(w[0].swizzle_b)), None), any(w[0].load_unroll == 0 for w in ordered), pads[0] if pads else None)

def _select_intel_shader_mutations(winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> Tuple[Tuple[Optional[Any], Optional[Any], bool, Optional[int]], Tuple[Optional[Any], Optional[Any], bool, Optional[int]]]:
    return _extract_intel_mut_group([winners[k] for k in ("mm_m_q4k", "mm_s_q4k") if k in winners]), _extract_intel_mut_group([winners["mm_m_f16"]] if "mm_m_f16" in winners else [])

def _patch_mul_mm_funcs_intel(funcs_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
    (q4k_a, q4k_b, _, _), (f16_a, f16_b, _, _) = _select_intel_shader_mutations(winners)
    src = funcs_src
    if q4k_a is not None or f16_a is not None:
        old_fn = "uint a_shmem_index(uint m, uint k_pair) {\n    if (APPLY_SLM_A_RESHAPE) {\n        const uint tile_width = TK / 2;\n        return (k_pair / tile_width) * BM * tile_width\n             + m * tile_width\n             + k_pair % tile_width;\n    }\n    return m * SHMEM_STRIDE + k_pair;\n}"
        brs = [(c, s) for c, s in ((_INTEL_Q4K_SHADER_GUARD, q4k_a), ("defined(DATA_A_F16)", f16_a)) if swizzle_is_active(s)]
        fl = ["uint a_shmem_index(uint m, uint k_pair) {"]
        for i, (c, s) in enumerate(brs):
            fl.extend([f"{'#if' if i == 0 else '#elif'} !defined(COOPMAT) && {c}", f"    const uint skp = {s.to_glsl_col_expr('m', 'k_pair')};", "    return m * SHMEM_STRIDE + skp;"])
        src = _replace_exact(src, old_fn, "\n".join([*fl, "#else", *old_fn.splitlines()[1:-1], "#endif", "}"]), 1, "a_shmem_index in mul_mm_funcs.glsl")
    if q4k_b is not None or f16_b is not None:
        old_sb = "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n#ifdef COOPMAT_B_ROW_MAJOR\n    const uint k = k_pair * 2;\n    buf_b_rm[k * B_RM_STRIDE + n] = value.x;\n    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;\n#else\n    buf_b[n * SHMEM_STRIDE + k_pair] = value;\n#endif\n}"
        sbl = old_sb.splitlines()[:5]
        for c, s in ((_INTEL_Q4K_SHADER_GUARD, q4k_b), ("defined(DATA_A_F16)", f16_b)):
            if swizzle_is_active(s):
                sbl.extend([f"#elif !defined(COOPMAT) && {c}", f"    buf_b[n * SHMEM_STRIDE + {s.to_glsl_col_expr('n', 'k_pair')}] = value;"])
        src = _replace_exact(src, old_sb, "\n".join([*sbl, *old_sb.splitlines()[5:]]), 1, "store_b in mul_mm_funcs.glsl")
    return src

def _patch_scalar_cache_swizzle(src: str, buf: str, lhs: str, row_expr: str, swz_f16: Optional[Any], swz_q4k: Optional[Any], label: str) -> str:
    el, er = re.escape(lhs), re.escape(row_expr)
    if swizzle_is_active(swz_f16):
        c0, c1 = swz_f16.to_glsl_col_expr(row_expr, "(2u * i)"), swz_f16.to_glsl_col_expr(row_expr, "(2u * i + 1u)")
        pat = re.compile(rf"^([ \t]*)#if defined\(DATA_A_F32\) \|\| defined\(DATA_A_F16\)\n([ \t]*){el}\.xy = {buf}\[{er} \* SHMEM_STRIDE \+ 2 \* i\s*\];\n\2{el}\.zw = {buf}\[{er} \* SHMEM_STRIDE \+ 2 \* i \+ 1\];", re.MULTILINE)
        src = _subn_exact(pat, lambda m: f"{m.group(1)}#if defined(DATA_A_F32)\n{m.group(2)}{lhs}.xy = {buf}[{row_expr} * SHMEM_STRIDE + 2 * i    ];\n{m.group(2)}{lhs}.zw = {buf}[{row_expr} * SHMEM_STRIDE + 2 * i + 1];\n{m.group(1)}#elif defined(DATA_A_F16)\n{m.group(2)}{lhs}.xy = {buf}[{row_expr} * SHMEM_STRIDE + {c0}];\n{m.group(2)}{lhs}.zw = {buf}[{row_expr} * SHMEM_STRIDE + {c1}];", src, 2, f"scalar F16 {label} load in mul_mm.comp")
    if swizzle_is_active(swz_q4k):
        ce = swz_q4k.to_glsl_col_expr(row_expr, "i")
        pat = re.compile(rf"^([ \t]*)#else\n([ \t]*){el} = {buf}\[{er} \* SHMEM_STRIDE \+ i\];\n\1#endif", re.MULTILINE)
        src = _subn_exact(pat, lambda m: f"{m.group(1)}#elif {_INTEL_Q4K_SHADER_GUARD}\n{m.group(2)}{lhs} = {buf}[{row_expr} * SHMEM_STRIDE + {ce}];\n{m.group(1)}#else\n{m.group(2)}{lhs} = {buf}[{row_expr} * SHMEM_STRIDE + i];\n{m.group(1)}#endif", src, 2, f"scalar quant {label} load in mul_mm.comp")
    return src

def _patch_mul_mm_comp_intel(mm_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
    (q4k_a, q4k_b, q4k_rb, q4k_p), (f16_a, f16_b, f16_rb, f16_p) = _select_intel_shader_mutations(winners)
    src = mm_src
    if any(w[0].k_loop_unroll == 0 for w in winners.values()):
        if "layout(constant_id = 14) const bool ROLL_SCALAR_K = false;" in src:
            _require_anchor("if (ROLL_SCALAR_K) {" in src, "ROLL_SCALAR_K decl present without scalar branch in mul_mm.comp")
        else:
            src = _replace_exact(src, "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;\n#endif", "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;\nlayout(constant_id = 14) const bool ROLL_SCALAR_K = false;\n#endif", 1, "scalar decls in mul_mm.comp")
            old_lp = (
                "        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {\n            // Load from shared into cache\n"
                "            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n                [[unroll]] for (uint j = 0; j < TM; j++) {\n                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
                "                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];\n                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];\n                #else\n"
                "                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];\n                #endif\n                }\n            }\n\n"
                "            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {\n                [[unroll]] for (uint cc = 0; cc < TN; cc++) {\n                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
                "                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];\n                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];\n                #else\n"
                "                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];\n                #endif\n\n                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {\n"
                "                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]\n                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;\n                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);\n                        }\n                    }\n                }\n            }\n\n        }"
            )
            body = "\n".join(old_lp.splitlines()[1:-1])
            _require_anchor(old_lp in src, "Cannot locate scalar inner K loop in mul_mm.comp")
            src = src.replace(old_lp, f"        if (ROLL_SCALAR_K) {{\n            [[dont_unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {{\n{body}\n            }}\n        }} else {{\n            [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {{\n{body}\n            }}\n        }}", 1)
    pat_pad = re.compile(r"#else\n(?:#if [^\n]+\nconst uint SHMEM_STRIDE_PAD = \d+u?;\n(?:#elif [^\n]+\nconst uint SHMEM_STRIDE_PAD = \d+u?;\n)?#else\nconst uint SHMEM_STRIDE_PAD = 1u?;\n#endif\n|const uint SHMEM_STRIDE_PAD = \d+u?;\n)const bool APPLY_SLM_A_RESHAPE = false;")
    pbr = [(c, int(p)) for c, p in ((_INTEL_Q4K_SHADER_GUARD, q4k_p), ("defined(DATA_A_F16)", f16_p)) if p is not None and p != 1]
    if pbr:
        pl = ["#else"] + [ln for i, (c, p) in enumerate(pbr) for ln in (f"{'#if' if i == 0 else '#elif'} {c}", f"const uint SHMEM_STRIDE_PAD = {p}u;")] + ["#else", "const uint SHMEM_STRIDE_PAD = 1;", "#endif", "const bool APPLY_SLM_A_RESHAPE = false;"]
        src = _subn_exact(pat_pad, lambda _m: "\n".join(pl), src, 1, "scalar SHMEM_STRIDE_PAD in mul_mm.comp")
    elif pat_pad.search(src):
        src = _subn_exact(pat_pad, lambda _m: "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;", src, 1, "scalar SHMEM_STRIDE_PAD reset in mul_mm.comp")
    src = _patch_scalar_cache_swizzle(src, "buf_b", "cache_b", "(warp_c * WN + wsic * WSUBN + tiwc * TN + cc)", f16_b, q4k_b, "cache_b")
    src = _patch_scalar_cache_swizzle(src, "buf_a", "cache_a[wsir * TM + j]", "(warp_r * WM + wsir * WSUBM + tiwr * TM + j)", f16_a, q4k_a, "cache_a")
    if q4k_rb or f16_rb:
        cond = f"!defined(COOPMAT) && ({_INTEL_Q4K_SHADER_GUARD} || defined(DATA_A_F16))" if (q4k_rb and f16_rb) else (f"!defined(COOPMAT) && {_INTEL_Q4K_SHADER_GUARD}" if q4k_rb else "!defined(COOPMAT) && defined(DATA_A_F16)")
        for head, ind, gln, lbl in (("        if (gl_LocalInvocationID.x < required_work_items) {", "            ", "                if (loadc_b + l < _ne1) {", "load_b ID branch"), ("#else", "        ", "            if (loadc_b + l < BN) {", "load_b dense branch")):
            lp = f"{ind}[[unroll]] for (uint l = 0; l < BN; l += loadstride_b) {{"
            src = _replace_exact(src, f"{head}\n{lp}\n{gln}", f"{head}\n#if {cond}\n{lp.replace('[[unroll]]', '[[dont_unroll]]', 1)}\n#else\n{lp}\n#endif\n{gln}", 1, f"{lbl} in mul_mm.comp")
    return src

def export_intel_gen9_patch(archive_path: Path = DEFAULT_ARCHIVE_PATH, out_patch: Path = DEFAULT_INTEL_PATCH_PATH, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Path:
    return _export_device_patch(archive_path, out_patch, "Intel UHD Gen9", get_verified_intel_gen9_winners, ((_CPP_REL, _patch_intel_ggml_vulkan_cpp), (_MM_REL, _patch_mul_mm_comp_intel), (_FUNCS_REL, _patch_mul_mm_funcs_intel)), min_speedup_pct, require_hardware)

def _rdna2_sg_cond(dev: str, ws: int) -> str:
    return f"(({dev}->subgroup_size == {ws}u) || ({dev}->subgroup_size_control && {dev}->subgroup_min_size <= {ws}u && {dev}->subgroup_max_size >= {ws}u))"

def _rdna2_mmvq_body(g: KernelGenome, spd: float, ind: str, *, use_sg_mult: bool) -> str:
    sg_mult = max(1, g.block_size // max(1, g.warp_size)) if (use_sg_mult and g.reduction == "subgroup_no_shmem") else 1
    n_q8 = g.quant_type == "q8_0" and g.use_hoist == 1
    n_h = (g.use_hoist == 0 and g.quant_type == "q4_K") or n_q8
    lns = [f"{ind}// Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):", f"{ind}den_rows = {g.num_rows * sg_mult}u;", f"{ind}req_sg_int = {g.warp_size}u;", f"{ind}mmvq_spec = {{ {g.block_size}u, {g.num_rows}u, i + 1, {g.k_unroll}u }};"]
    if n_h:
        lns.extend([f"{ind}mmvq_spec.push_back({1 if g.use_hoist != 0 else 0}u);"] + ([f"{ind}mmvq_spec.push_back(1u);"] if n_q8 else []))
    return "\n".join(lns)

def _patch_amd_rdna2_ggml_vulkan_cpp(cpp_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
    src = cpp_src
    mm_q4k, mm_q8 = winners.get("mm_m_q4k"), winners.get("mm_m_q8")
    if mm_q4k is not None or mm_q8 is not None:
        brs = [
            f"                {'if' if i == 0 else '} else if'} (type == {es} && !device->tunables.agx_tuning_disabled &&\n                    device->vendor_id == VK_VENDOR_ID_AMD &&\n                    device->architecture == vk_device_architecture::AMD_RDNA2 &&\n                    !device->coopmat_support) {{\n"
            f"                    const std::vector<uint32_t> wt_rdna2_m = {{ {g.block_size}u, {g.bm}u, {g.bn}u, {g.bk}u, {g.wm}u, {g.wn}u, {g.wmiter}u, {g.tm}u, {g.tn}u, 1u, {g.warp_size}u }};\n"
            f"                    if (ggml_vk_matmul_shmem_support(device, wt_rdna2_m, false, type)) {{\n                        tc_mmq_rdna2 = tc_mmq;\n                        // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):\n"
            f"                        tc_mmq_rdna2[1] = {{ wt_rdna2_m, {{ {g.bm}u, {g.bn}u, 1u }}, {max(g.bk, 32)}u }};\n                        tc_q = &tc_mmq_rdna2;\n                    }}"
            for i, (es, (g, spd, _, _)) in enumerate([(e, p) for e, p in (("GGML_TYPE_Q4_K", mm_q4k), ("GGML_TYPE_Q8_0", mm_q8)) if p is not None])
        ]
        sgt = "                sg_create_quant({type, GGML_TYPE_F32, false, true},  %s, \"matmul_quant_f32_f16acc\", SPV_DOT2_F16ACC(matmul_quant_f32), sizeof(vk_mat_mat_push_constants), 3);\n                sg_create_quant({type, GGML_TYPE_F32, false, false}, %s, \"matmul_quant_f32\",        SPV_DOT2(matmul_quant_f32),        sizeof(vk_mat_mat_push_constants), 3);\n            }"
        rmm = "            for (const auto type : non_lut_quant_types) {\n                const std::vector<vk_tile_config> * tc_q = &tc_mmq;\n                std::vector<vk_tile_config> tc_mmq_rdna2;\n" + "\n".join(brs) + "\n                }\n" + (sgt % ("*tc_q", "*tc_q"))
        ex_mm = re.compile(r"            for \(const auto type : non_lut_quant_types\) \{\n                const std::vector<vk_tile_config> \* tc_q = &tc_mmq;\n                std::vector<vk_tile_config> tc_mmq_rdna2;.*?                sg_create_quant\(\{type, GGML_TYPE_F32, false, false\}, \*tc_q, \"matmul_quant_f32\",        SPV_DOT2\(matmul_quant_f32\),        sizeof\(vk_mat_mat_push_constants\), 3\);\n            \}", re.DOTALL)
        src = _subn_or_replace(src, ex_mm, "            for (const auto type : non_lut_quant_types) {\n" + (sgt % ("tc_mmq", "tc_mmq")), rmm, "sg_create_quant loop anchor in ggml-vulkan.cpp")

        rconds = [f"(type == (uint32_t){e} && spec[3] == {p[0].bk}u)" for e, p in (("GGML_TYPE_Q4_K", mm_q4k), ("GGML_TYPE_Q8_0", mm_q8)) if p is not None and p[0].k_loop_unroll == 0]
        ex_rl = re.compile(r"        if \(device->vendor_id == VK_VENDOR_ID_AMD &&\n            device->architecture == vk_device_architecture::AMD_RDNA2 &&\n            !device->coopmat_support && !device->tunables.agx_tuning_disabled &&.*?\n            spec\[14\] = 1u;  // constantID=14: RDNA2 ROLL_SCALAR_K\n        \}\n", re.DOTALL)
        if rconds:
            rb = f"        if (device->vendor_id == VK_VENDOR_ID_AMD &&\n            device->architecture == vk_device_architecture::AMD_RDNA2 &&\n            !device->coopmat_support && !device->tunables.agx_tuning_disabled &&\n            spec.size() > 14 && ({' || '.join(rconds)})) {{\n            // Evolved by Sandrune-Evolve on AMD RDNA2: rolled scalar K-loop\n            spec[14] = 1u;  // constantID=14: RDNA2 ROLL_SCALAR_K\n        }}\n"
            sa = "        spec.push_back(0u);                     // constantID=15: stream_k"
            src = _subn_or_replace(src, ex_rl, sa, rb if ex_rl.search(src) else rb + sa, "ggml_vk_mul_mm_spec_quant stream_k anchor")
        elif ex_rl.search(src):
            src = _subn_exact(ex_rl, "", src, 1, "existing RDNA2 ROLL_SCALAR_K block to remove")

    mv_act = [(e, winners[k]) for e, k in (("GGML_TYPE_Q4_K", "mv_q4k_n1"), ("GGML_TYPE_Q4_0", "mv_q40_n1"), ("GGML_TYPE_Q8_0", "mv_q8_n1")) if k in winners]
    if mv_act:
        pb_re = r" \(!device->tunables.agx_tuning_disabled &&\n                        device->vendor_id == VK_VENDOR_ID_AMD &&\n                        device->architecture == vk_device_architecture::AMD_RDNA2 &&\n                        \(\(device->subgroup_size == \d+u\) \|\| \(device->subgroup_size_control && device->subgroup_min_size <= \d+u && device->subgroup_max_size >= \d+u\)\) &&\n                        w == DMMV_WG_SIZE_(?:LARGE|SUBGROUP) && i == 0 && shader\.type == GGML_TYPE_[A-Z0-9_]+\) \{\n                        // Evolved by Sandrune-Evolve on AMD RDNA2[^\n]*\n                        den_rows = \d+u;\n                        req_sg_int = \d+u;\n                        mmvq_spec = \{[^}\n]+\};(?:\n                        mmvq_spec\.push_back\([^)]+\);)*\n"
        ex_pipe = re.compile(r"                    if" + pb_re + r"(?:                    \} else if" + pb_re + r")*                    \}\n" + re.escape(_CREATE_Q8_1_MODERN))
        rem_mv = []
        rblk_m = re.search(r"(?P<blk>                    if \(rdna2_mmvq_n1\) \{\n.*?\n                    \})(?: else if \(rdna2_mmvq_sg_n1\) \{|\n)", src, re.DOTALL)
        rblk = rblk_m.group("blk") if rblk_m else None
        bpat = r"(?P<orig_body>(?:                            //[^\n]*\n)*(?:                            mmvq_reduc = [^;\n]+;\n                            shader\.spv_size = [^;\n]+;\n                            shader\.spv_data = [^;\n]+;\n)?                            den_rows = [^;\n]+;\n                            req_sg_int = [^;\n]+;\n                            mmvq_spec = [^;\n]+;(?:\n                            mmvq_spec\.push_back\([^)]+\);)*\n)"
        for es, pair in mv_act:
            g, spd, _, _ = pair
            handled = False
            if rblk is not None and g.reduction != "subgroup_no_shmem":
                nb = _rdna2_mmvq_body(g, spd, "                            ", use_sg_mult=False) + "\n"
                ex_br = re.compile(r"(?P<head>                        (?:if|\} else if) \(shader\.type == " + re.escape(es) + r"\) \{\n)" + bpat)
                if ex_br.search(rblk):
                    rblk, ns = ex_br.subn(lambda m, b=nb: m.group("head") + b, rblk, count=1)
                    handled = ns == 1
                elif es == "GGML_TYPE_Q4_0":
                    sh_re = re.compile(r"(?P<kw>                        (?:if|\} else if)) \(shader\.type == GGML_TYPE_Q4_0 \|\| shader\.type == GGML_TYPE_IQ4_NL\) \{\n" + bpat)
                    if sh_re.search(rblk):
                        rblk, ns = sh_re.subn(lambda m, b=nb: f"{m.group('kw')} (shader.type == GGML_TYPE_Q4_0) {{\n{b}                        }} else if (shader.type == GGML_TYPE_IQ4_NL) {{\n{m.group('orig_body')}", rblk, count=1)
                        handled = ns == 1
            if not handled:
                rem_mv.append((es, pair))
        if rblk_m is not None and rblk is not None and rblk != rblk_m.group("blk"):
            src = src[:rblk_m.start("blk")] + rblk + src[rblk_m.end("blk"):]
        if rem_mv:
            rem_s = "\n".join(
                f"                    {'if' if i == 0 else '} else if'} (!device->tunables.agx_tuning_disabled &&\n                        device->vendor_id == VK_VENDOR_ID_AMD &&\n                        device->architecture == vk_device_architecture::AMD_RDNA2 &&\n                        {_rdna2_sg_cond('device', g.warp_size)} &&\n                        w == {'DMMV_WG_SIZE_SUBGROUP' if g.reduction == 'subgroup_no_shmem' else 'DMMV_WG_SIZE_LARGE'} && i == 0 && shader.type == {es}) {{\n{_rdna2_mmvq_body(g, spd, '                        ', use_sg_mult=True)}"
                for i, (es, (g, spd, _, _)) in enumerate(rem_mv)
            ) + "\n                    }\n"
            src = _apply_q8_1_mmvq_branches(src, ex_pipe, rem_s, "RDNA2 q8_1 pipeline create anchor", legacy_req_sg=True)
        elif ex_pipe.search(src):
            src = _subn_exact(ex_pipe, lambda _m: _CREATE_Q8_1_MODERN, src, 1, "stale RDNA2 q8_1 pipeline block to remove")

        wg_brs = [
            f"        if (!ctx->device->tunables.agx_tuning_disabled &&\n            ctx->device->vendor_id == VK_VENDOR_ID_AMD &&\n            ctx->device->architecture == vk_device_architecture::AMD_RDNA2 &&\n            {_rdna2_sg_cond('ctx->device', g.warp_size)} &&\n            a_type == {es} && num_cols == 1u &&\n            m <= 8192u && k >= 1024u) {{\n            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):\n            dmmv_wg = {'DMMV_WG_SIZE_SUBGROUP' if g.reduction == 'subgroup_no_shmem' else 'DMMV_WG_SIZE_LARGE'};\n        }}"
            for es, (g, spd, _, _) in mv_act
        ]
        ret_anc = "        return ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[dmmv_wg][a_type][num_cols-1];"
        ex_wg = re.compile(r"(?:        if \(!ctx->device->tunables.agx_tuning_disabled &&\n            ctx->device->vendor_id == VK_VENDOR_ID_AMD &&\n            ctx->device->architecture == vk_device_architecture::AMD_RDNA2 &&\n            \(\(ctx->device->subgroup_size == \d+u\) \|\| \(ctx->device->subgroup_size_control && ctx->device->subgroup_min_size <= \d+u && ctx->device->subgroup_max_size >= \d+u\)\) &&\n            a_type == GGML_TYPE_[A-Z0-9_]+ && num_cols == 1u &&\n            m <= 8192u && k >= 1024u\) \{\n            // Evolved by Sandrune-Evolve on AMD RDNA2[^\n]*\n            dmmv_wg = DMMV_WG_SIZE_(?:LARGE|SUBGROUP);\n        \}\n)+" + re.escape(ret_anc))
        src = _subn_or_replace(src, ex_wg, ret_anc, "\n".join(wg_brs) + "\n" + ret_anc, "RDNA2 dmmv_wg return anchor")
    return src

def export_amd_rdna2_patch(archive_path: Path = DEFAULT_ARCHIVE_PATH, out_patch: Path = DEFAULT_AMD_RDNA2_PATCH_PATH, min_speedup_pct: float = 5.0, *, require_hardware: bool = False) -> Path:
    def _mv_p(mv_src: str, winners: Dict[str, Tuple[KernelGenome, float, float, str]]) -> str:
        mv_w = {k: v for k, v in winners.items() if k.startswith("mv_")}
        return _patch_mul_mat_vecq_comp(mv_src, mv_w) if mv_w else mv_src
    return _export_device_patch(archive_path, out_patch, "AMD RDNA2", get_verified_amd_rdna2_winners, ((_CPP_REL, _patch_amd_rdna2_ggml_vulkan_cpp), (_MV_REL, _mv_p)), min_speedup_pct, require_hardware)

def record_e2e_kill_gate_feedback(archive: ConstrainedMapElitesArchive, e2e_entries: Sequence[Dict[str, Any]]) -> int:
    updated = 0
    for ent in e2e_entries:
        rk, gid = str(ent.get("regime", "")), str(ent.get("archive_winner_genome_id", ent.get("genome_id", "")))
        if not rk or not gid or rk not in archive.abba_receipts:
            continue
        raw_passed = ent["passed"] if "passed" in ent else ent.get("all_gates_passed", False)
        if not isinstance(raw_passed, bool):
            raise ValueError(f"e2e_kill_gate passed flag must be strict bool, got {raw_passed!r}")
        passed, spd = raw_passed, float(ent.get("e2e_abba_speedup_pct", 0.0))
        rec: Dict[str, Any] = {
            "genome_id": gid, "passed": passed, "e2e_abba_speedup_pct": round(spd, 2),
            "stock_us": round(float(ent.get("stock_us", 0.0)), 2), "patched_us": round(float(ent.get("patched_us", 0.0)), 2),
            "reason": str(ent.get("reason", "")) or f"E2E test-backend-ops KHR_coopmat speedup {spd:+.2f}% ({'PASS' if passed else 'FAIL'})",
        }
        if exp_gid := str(ent.get("exported_genome_id", "")):
            rec["exported_genome_id"] = exp_gid
        archive.abba_receipts[rk]["e2e_kill_gate"] = rec
        updated += 1
    return updated
