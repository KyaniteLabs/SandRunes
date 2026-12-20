"""Localized C++/GLSL patch exporter for verified Sandrune-Evolve winners."""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _require_anchor(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _replace_exact(src: str, old: str, new: str, expected_count: int, label: str) -> str:
    actual = src.count(old)
    if actual != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} match(es) for {label}, found {actual}"
        )
    return src.replace(old, new)

from .device_profiles import get_device_profile
from .gf2_layout import swizzle_is_active
from .kernel_space import KernelGenome, baseline_genome
from .map_elites import (
    DEFAULT_ARCHIVE_PATH,
    ConstrainedMapElitesArchive,
    regime_key,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATCH_PATH = Path(__file__).resolve().parent / "patches" / "rtx2060_evolved_winners.patch"
DEFAULT_INTEL_PATCH_PATH = Path(__file__).resolve().parent / "patches" / "intel_uhd_gen9_evolved_winners.patch"
DEFAULT_AMD_RDNA2_PATCH_PATH = Path(__file__).resolve().parent / "patches" / "amd_rdna2_evolved_winners.patch"


def _ensure_ascii(text: str, label: str) -> None:
    for idx, ch in enumerate(text):
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII char {ch!r} in {label} at offset {idx}")


def _unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    if old_text == new_text:
        return ""
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    return "".join(lines)


def _strict_finite_float(val: Any) -> Optional[float]:
    if type(val) not in (int, float):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return fval


_FORBIDDEN_EVAL_SOURCE_SUBSTRS = (
    "replay",
    "unit_test",
    "unittest",
    "self_test",
    "selftest",
    "mock",
    "stub",
    "fake",
    "dry_run",
    "dryrun",
    "synthetic",
    "simulated",
    "simulator",
)
_FORBIDDEN_EVAL_SOURCE_TOKENS = frozenset({
    "test",
    "tests",
    "testing",
    "sim",
    "mock",
    "stub",
    "fake",
    "replay",
    "unittest",
    "selftest",
    "synthetic",
    "dry",
})


def _is_valid_hardware_eval_source(eval_source: Any) -> bool:
    if not isinstance(eval_source, str) or not eval_source or not eval_source.isascii():
        return False
    if eval_source != eval_source.strip():
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in eval_source):
        return False
    if not eval_source.startswith(("remote_ssh:", "hardware:")):
        return False
    _, suffix = eval_source.split(":", 1)
    if not suffix or suffix != suffix.strip():
        return False
    low_src = eval_source.lower()
    if any(tok in low_src for tok in _FORBIDDEN_EVAL_SOURCE_SUBSTRS):
        return False
    tokens = [t for t in re.split(r"[^a-z0-9]+", suffix.lower()) if t]
    if not tokens:
        return False
    for tok in tokens:
        if tok in _FORBIDDEN_EVAL_SOURCE_TOKENS or re.fullmatch(r"(?:test|sim)\d*", tok):
            return False
    return True


def _matches_target_metadata(
    mapping: Mapping[str, Any],
    *,
    device_name: str,
    op: str,
    quant: str,
    rk: str,
) -> bool:
    if "regime" in mapping:
        rval = mapping["regime"]
        if not isinstance(rval, str) or rval != rk:
            return False
    for dkey in ("device", "target_device", "device_profile"):
        if dkey in mapping:
            dval = mapping[dkey]
            if not isinstance(dval, str) or dval != device_name:
                return False
    for qkey in ("quant", "quant_type"):
        if qkey in mapping:
            qval = mapping[qkey]
            if not isinstance(qval, str) or qval != quant:
                return False
    if "op" in mapping:
        oval = mapping["op"]
        if not isinstance(oval, str) or oval != op:
            return False
    return True


def _abba_has_strict_parity(abba: Mapping[str, Any]) -> bool:
    has_parity_field = False
    if "parity_ok" in abba:
        has_parity_field = True
        if abba.get("parity_ok") is not True:
            return False
    if "parity" in abba:
        has_parity_field = True
        if abba.get("parity") is not True:
            return False
    if any(k in abba for k in ("a_parity_ok", "b_parity_ok", "ab_parity_ok")):
        has_parity_field = True
        if not (
            abba.get("a_parity_ok") is True
            and abba.get("b_parity_ok") is True
            and abba.get("ab_parity_ok") is True
        ):
            return False
    return has_parity_field


def select_device_winner(
    archive: ConstrainedMapElitesArchive,
    device_name: str,
    op: str,
    quant: str,
    m: int,
    n: int,
    k: int,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Optional[Tuple[KernelGenome, float, float, str]]:
    """
    Strictly require an ABBA-verified receipt bound to the SAME genome ID, full differential
    parity (a_parity_ok && b_parity_ok && ab_parity_ok), real confidence bounds, completed
    equal-budget random search control, and finite speedup_pct >= min_speedup_pct beating random search.
    Returns (winner_genome, abba_speedup_pct, rnd_speedup_pct, regime_key) or None.
    """
    min_spd = _strict_finite_float(min_speedup_pct)
    if min_spd is None:
        return None

    rk = regime_key(device_name, op, quant, m, n, k)
    rcpt = archive.abba_receipts.get(rk)
    if not isinstance(rcpt, dict) or not rcpt:
        return None
    if not _matches_target_metadata(rcpt, device_name=device_name, op=op, quant=quant, rk=rk):
        return None

    rcpt_eval_kind = rcpt.get("eval_kind")
    if rcpt_eval_kind == "static":
        return None
    if require_hardware:
        if rcpt_eval_kind != "hardware":
            return None
        if not _is_valid_hardware_eval_source(rcpt.get("eval_source")):
            return None

    ma = rcpt.get("map_elites_abba")
    rnd = rcpt.get("random_search_control")
    if not isinstance(ma, dict) or not isinstance(rnd, dict):
        return None
    if rnd.get("completed") is not True:
        return None
    if not (
        ma.get("ok") is True
        and ma.get("a_parity_ok") is True
        and ma.get("b_parity_ok") is True
        and ma.get("ab_parity_ok") is True
    ):
        return None
    if "parity_ok" in ma and ma.get("parity_ok") is not True:
        return None

    me_best_dict = rcpt.get("map_elites_best")
    if not isinstance(me_best_dict, dict):
        return None
    if not _matches_target_metadata(me_best_dict, device_name=device_name, op=op, quant=quant, rk=rk):
        return None
    me_genome_dict = me_best_dict.get("genome")
    if not isinstance(me_genome_dict, dict) or not me_genome_dict:
        return None
    if not _matches_target_metadata(me_genome_dict, device_name=device_name, op=op, quant=quant, rk=rk):
        return None
    try:
        winner = KernelGenome.from_dict(me_genome_dict)
    except (KeyError, TypeError, ValueError):
        return None
    if winner.device_profile != device_name or winner.quant_type != quant or winner.op != op:
        return None

    prof = get_device_profile(device_name)
    base = baseline_genome(prof, op, quant, m, n, k)
    if winner.genome_id() == base.genome_id():
        return None

    e2e_kg = rcpt.get("e2e_kill_gate")
    if isinstance(e2e_kg, dict) and e2e_kg.get("genome_id") == winner.genome_id() and e2e_kg.get("passed") is False:
        return None

    # Bind archive elite ID cleanly; require matching non-empty hardware-verified archive regime when require_hardware=True
    regime_grid = archive.regimes.get(rk)
    arch_best = archive.best_entry(rk, feasible_only=True)
    if arch_best is not None:
        if (
            arch_best.genome.device_profile != device_name
            or arch_best.genome.quant_type != quant
            or arch_best.genome.op != op
        ):
            return None
        for d_attr in ("device", "target_device", "device_profile"):
            if hasattr(arch_best, d_attr) and getattr(arch_best, d_attr) != device_name:
                return None
        for q_attr in ("quant", "quant_type"):
            if hasattr(arch_best, q_attr) and getattr(arch_best, q_attr) != quant:
                return None
    if require_hardware:
        if not regime_grid or arch_best is None:
            return None
        if not arch_best.feasible or arch_best.eval_kind != "hardware" or arch_best.genome.genome_id() != winner.genome_id():
            return None
    elif arch_best is not None:
        if arch_best.eval_kind == "static":
            return None
        if arch_best.eval_kind in ("hardware", "replay") and arch_best.genome.genome_id() != winner.genome_id():
            return None

    spd = _strict_finite_float(ma.get("speedup_pct"))
    if spd is None:
        return None
    ci_lo = _strict_finite_float(ma.get("ci95_low_pct"))
    ci_hi = _strict_finite_float(ma.get("ci95_high_pct"))
    if ci_lo is None or ci_hi is None or ci_lo > ci_hi:
        return None

    rnd_abba = rnd.get("abba_vs_baseline")
    if require_hardware:
        if not isinstance(rnd_abba, dict):
            return None
        if rnd_abba.get("ok") is not True or not _abba_has_strict_parity(rnd_abba):
            return None
        rnd_spd = _strict_finite_float(rnd_abba.get("speedup_pct"))
        if rnd_spd is None:
            return None

        evals_vals: List[int] = []
        for ekey in ("evals_used", "n_evals"):
            if ekey in rnd:
                ev = rnd[ekey]
                if type(ev) is not int or ev <= 0:
                    return None
                evals_vals.append(ev)
        if not evals_vals or len(set(evals_vals)) != 1:
            return None
        rnd_evals = evals_vals[0]

        budget_vals: List[int] = []
        for container in (rnd, rcpt):
            for bkey in ("budget", "eval_budget", "evolve_evals"):
                if bkey in container:
                    bv = container[bkey]
                    if type(bv) is not int or bv <= 0:
                        return None
                    budget_vals.append(bv)
        for rkey in ("evals_used", "n_evals"):
            if rkey in rcpt:
                rv = rcpt[rkey]
                if type(rv) is not int or rv <= 0:
                    return None
                budget_vals.append(rv)
        if not budget_vals or len(set(budget_vals)) != 1:
            return None
        if rnd_evals != budget_vals[0]:
            return None

        if "candidates_sampled" in rnd:
            cs_val = rnd["candidates_sampled"]
            if type(cs_val) is not int or cs_val <= 0:
                return None
    elif isinstance(rnd_abba, dict) and "speedup_pct" in rnd_abba:
        rnd_spd = _strict_finite_float(rnd_abba.get("speedup_pct"))
        if rnd_spd is None:
            return None
    elif rnd_abba is None or rnd_abba == {}:
        rnd_spd = 0.0
    else:
        return None

    if spd < min_spd or spd <= rnd_spd:
        return None
    return winner, spd, rnd_spd, rk


def select_turing_winner(
    archive: ConstrainedMapElitesArchive,
    op: str,
    quant: str,
    m: int,
    n: int,
    k: int,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Optional[Tuple[KernelGenome, float, float, str]]:
    return select_device_winner(
        archive, "nvidia_turing", op, quant, m, n, k,
        min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
    )


def select_intel_gen9_winner(
    archive: ConstrainedMapElitesArchive,
    op: str,
    quant: str,
    m: int,
    n: int,
    k: int,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Optional[Tuple[KernelGenome, float, float, str]]:
    return select_device_winner(
        archive, "intel_uhd_gen9", op, quant, m, n, k,
        min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
    )


def get_verified_intel_gen9_winners(
    archive: ConstrainedMapElitesArchive,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    """Return all hardware-verified Intel UHD Gen9 winners across target regimes."""
    specs = [
        ("mm_m_q4k", "mul_mm_scalar", "q4_K", 4096, 64, 4096),
        ("mm_s_q4k", "mul_mm_scalar", "q4_K", 4096, 32, 4096),
        ("mm_m_f16", "mul_mm_scalar", "f16", 4096, 64, 4096),
    ]
    out: Dict[str, Tuple[KernelGenome, float, float, str]] = {}
    for slot, op, qt, m, n, k in specs:
        res = select_intel_gen9_winner(
            archive, op, qt, m, n, k,
            min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
        )
        if res is not None:
            out[slot] = res
    return out


def select_amd_rdna2_winner(
    archive: ConstrainedMapElitesArchive,
    op: str,
    quant: str,
    m: int,
    n: int,
    k: int,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Optional[Tuple[KernelGenome, float, float, str]]:
    return select_device_winner(
        archive, "amd_rdna2", op, quant, m, n, k,
        min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
    )


def get_verified_amd_rdna2_winners(
    archive: ConstrainedMapElitesArchive,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    """Return all hardware-verified AMD RDNA2 (Van Gogh / RADV) winners across target regimes."""
    specs = [
        ("mm_m_q4k", "mul_mm_scalar", "q4_K", 4096, 64, 4096),
        ("mm_m_q8", "mul_mm_scalar", "q8_0", 4096, 64, 4096),
        ("mv_q4k_n1", "mul_mat_vecq", "q4_K", 4096, 1, 14336),
        ("mv_q40_n1", "mul_mat_vecq", "q4_0", 4096, 1, 14336),
        ("mv_q8_n1", "mul_mat_vecq", "q8_0", 4096, 1, 14336),
    ]
    out: Dict[str, Tuple[KernelGenome, float, float, str]] = {}
    for slot, op, qt, m, n, k in specs:
        res = select_amd_rdna2_winner(
            archive, op, qt, m, n, k,
            min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
        )
        if res is not None:
            out[slot] = res
    return out


def get_verified_turing_winners(
    archive: ConstrainedMapElitesArchive,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Dict[str, Tuple[KernelGenome, float, float, str]]:
    """Return all hardware-verified NVIDIA Turing winners across target regimes."""
    specs = [
        ("mm_l", "mul_mm_cm1", "q4_K", 4096, 512, 14336),
        ("mm_l_q8", "mul_mm_cm1", "q8_0", 4096, 512, 14336),
        ("mm_l_q5_k", "mul_mm_cm1", "q5_K", 4096, 512, 14336),
        ("mm_l_q6_k", "mul_mm_cm1", "q6_K", 4096, 512, 14336),
        ("mm_m", "mul_mm_cm1", "q4_K", 4096, 64, 14336),
        ("mm_n32", "mul_mm_cm1", "q4_K", 4096, 32, 14336),
        ("mm_n16", "mul_mm_cm1", "q4_K", 4096, 16, 14336),
        ("mv_q8", "mul_mat_vecq", "q8_0", 4096, 1, 14336),
        ("mv_q4k_n1", "mul_mat_vecq", "q4_K", 4096, 1, 14336),
        ("mv_q4k_n4", "mul_mat_vecq", "q4_K", 4096, 4, 14336),
    ]
    out: Dict[str, Tuple[KernelGenome, float, float, str]] = {}
    for slot, op, qt, m, n, k in specs:
        res = select_turing_winner(
            archive, op, qt, m, n, k,
            min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
        )
        if res is not None:
            out[slot] = res
    return out


def _validate_turing_cm1_lowerable(slot: str, g: KernelGenome) -> None:
    """Fail closed if a mul_mm_cm1 winner uses mutations not lowered by production mul_mm.comp."""
    if g.op != "mul_mm_cm1":
        return
    bad: List[str] = []
    if g.k_loop_unroll != 1:
        bad.append(f"k_loop_unroll={g.k_loop_unroll} (expected 1)")
    if g.load_unroll != 1:
        bad.append(f"load_unroll={g.load_unroll} (expected 1)")
    if g.b_row_major != 1:
        bad.append(f"b_row_major={g.b_row_major} (expected 1)")
    if g.swizzle_a is not None:
        bad.append(f"swizzle_a={g.swizzle_a!r} (expected None)")
    if g.swizzle_b is not None:
        bad.append(f"swizzle_b={g.swizzle_b!r} (expected None)")
    if bad:
        raise ValueError(
            f"Unlowerable mul_mm_cm1 winner in slot {slot!r} ({g.quant_type}): "
            + ", ".join(bad)
        )


def _parse_existing_nv_l_overrides(
    existing_block: str,
) -> Dict[str, Tuple[Tuple[int, ...], Tuple[int, int, int], int, str]]:
    """Parse already-landed per-quant NVIDIA Turing+ cm1 large-tile overrides for non-destructive merge."""
    parsed: Dict[str, Tuple[Tuple[int, ...], Tuple[int, int, int], int, str]] = {}
    clause_re = re.compile(
        r"            (?:\} else )?if \((?P<cond>.*?)\) \{\n(?P<body>.*?)(?=\n            (?:\} else if |\}\n))",
        re.DOTALL,
    )
    for m in clause_re.finditer(existing_block):
        cond = m.group("cond")
        body = m.group("body")
        types = re.findall(r"type\s*==\s*(GGML_TYPE_[A-Z0-9_]+)", cond)
        if not types:
            continue
        wt_m = re.search(r"wt_[a-zA-Z0-9_]+\s*=\s*\{\s*([^}]+?)\s*\}", body)
        tc_m = re.search(
            r"tc_mmq_(?:q8_nv|nv_l)\[2\]\s*=\s*\{\s*wt_[a-zA-Z0-9_]+\s*,\s*\{\s*(\d+)u?\s*,\s*(\d+)u?\s*,\s*(\d+)u?\s*\}\s*,\s*(\d+)u?\s*\}",
            body,
        )
        if not wt_m or not tc_m:
            continue
        wt_vals = tuple(int(tok.rstrip("uU")) for tok in re.findall(r"\d+u?", wt_m.group(1)))
        if len(wt_vals) != 11:
            continue
        denoms = (int(tc_m.group(1)), int(tc_m.group(2)), int(tc_m.group(3)))
        align = int(tc_m.group(4))
        comment_lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("//")]
        comment = comment_lines[0] if len(comment_lines) == 1 else "// Preserved landed NVIDIA Turing+ coopmat1 large-tile override:"
        for enum_str in types:
            parsed[enum_str] = (wt_vals, denoms, align, comment)
    return parsed


def _patch_ggml_vulkan_cpp(
    cpp_src: str,
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> str:
    for slot, pair in winners.items():
        _validate_turing_cm1_lowerable(slot, pair[0])

    src = cpp_src

    # 1. Inject localized NVIDIA_TURING medium warptile override before Honeykrisp section
    #    (mm_l is routed into the per-quant non_lut_quant_types block below to avoid leaking onto Q4_0/IQ2_S).
    mm_m = winners.get("mm_m")
    if mm_m is not None:
        g, spd, _, _ = mm_m
        turing_tile_lines = [
            f"        // Evolved medium tile (+{spd:.2f}% on RTX 2060):",
            f"        m_warptile_mmq   = {{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, tm_m, tn_m, tk_m, {g.warp_size} }};",
            f"        m_mmq_wg_denoms  = {{ {g.bm}, {g.bn}, 1 }};",
        ]
        anchor = None
        for cand_anchor in (
            "        if (ggml_vk_is_apple_agx_tuned(device->driver_id) && !device->tunables.agx_tuning_disabled) {\n            if (!device->coopmat_support) {",
            "        if (ggml_vk_is_honeykrisp(device->driver_id) && !device->tunables.agx_tuning_disabled) {\n            if (!device->coopmat_support) {",
            "        if (ggml_vk_is_apple_agx_tuned(device->driver_id) && !device->tunables.agx_tuning_disabled) {",
            "        if (ggml_vk_is_honeykrisp(device->driver_id) && !device->tunables.agx_tuning_disabled) {",
        ):
            if cand_anchor in src:
                anchor = cand_anchor
                break
        _require_anchor(anchor is not None, "Cannot locate AGX tuning anchor in ggml-vulkan.cpp")
        block = (
            "        if (!device->tunables.agx_tuning_disabled &&\n"
            "            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            "            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
            "            device->coopmat_support) {\n"
            + "\n".join(turing_tile_lines)
            + "\n        }\n\n"
            + str(anchor)
        )
        existing_mm_m_re = re.compile(
            r"        if \(!device->tunables.agx_tuning_disabled &&\n"
            r"            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            r"            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
            r"            device->coopmat_support\) \{\n"
            r"        // Evolved medium tile .*?\n"
            r"        \}\n\n"
            + re.escape(str(anchor)),
            re.DOTALL,
        )
        if existing_mm_m_re.search(src):
            src, n_rep = existing_mm_m_re.subn(lambda _m: block, src)
            _require_anchor(n_rep == 1, f"Expected 1 existing Turing medium-tile block, found {n_rep}")
        else:
            src = _replace_exact(src, str(anchor), block, 1, "AGX tuning anchor in ggml-vulkan.cpp")

    # 1b. Non-destructive, per-quant NVIDIA Turing+ large coopmat1 tile overrides (Q8_0, Q4_K, Q5_K, Q6_K)
    incoming_nv_l: Dict[str, Tuple[Tuple[int, ...], Tuple[int, int, int], int, str]] = {}
    for slot_k, enum_str in (
        ("mm_l_q8", "GGML_TYPE_Q8_0"),
        ("mm_l", "GGML_TYPE_Q4_K"),
        ("mm_l_q5_k", "GGML_TYPE_Q5_K"),
        ("mm_l_q6_k", "GGML_TYPE_Q6_K"),
    ):
        pair = winners.get(slot_k)
        if pair is None:
            continue
        g, spd, _, _ = pair
        wt_vals = (g.block_size, g.bm, g.bn, g.bk, g.wm, g.wn, g.wmiter, g.tm, g.tn, g.tk, g.warp_size)
        incoming_nv_l[enum_str] = (
            wt_vals,
            (g.bm, g.bn, 1),
            max(g.bk, 32),
            f"// Evolved by Sandrune-Evolve (ABBA +{spd:.2f}% on RTX 2060):",
        )

    if incoming_nv_l:
        existing_nv_l_re = re.compile(
            r"        for \(const auto type : non_lut_quant_types\) \{\n"
            r"            const std::vector<vk_tile_config> \* tc_q = &tc_mmq;\n"
            r"            std::vector<vk_tile_config> tc_mmq_(?:q8_nv|nv_l);.*?"
            r"            if \(device->coopmat_acc_f32_support\) \{\n"
            r"                cm1_create_quant\(\{type, GGML_TYPE_F32, false, false\}, \*tc_q, \"matmul_quant_f32\",        matmul_quant_f32_cm1_len,        matmul_quant_f32_cm1_data,        sizeof\(vk_mat_mat_push_constants\), 3\);\n"
            r"                cm1_create_quant\(\{type, GGML_TYPE_F16, false, false\}, \*tc_q, \"matmul_quant_f16\",        matmul_quant_f16_cm1_len,        matmul_quant_f16_cm1_data,        sizeof\(vk_mat_mat_push_constants\), 3\);\n"
            r"            \}\n"
            r"        \}",
            re.DOTALL,
        )
        existing_match = existing_nv_l_re.search(src)
        merged_nv_l: Dict[str, Tuple[Tuple[int, ...], Tuple[int, int, int], int, str]] = {}
        if existing_match is not None:
            merged_nv_l.update(_parse_existing_nv_l_overrides(existing_match.group(0)))
        merged_nv_l.update(incoming_nv_l)

        canonical_order = ["GGML_TYPE_Q8_0", "GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K", "GGML_TYPE_Q6_K"]
        ordered_types = [t for t in canonical_order if t in merged_nv_l] + sorted(
            t for t in merged_nv_l if t not in canonical_order
        )
        branch_lines: List[str] = []
        for idx_e, enum_str in enumerate(ordered_types):
            wt_vals, denoms, align_v, comment = merged_nv_l[enum_str]
            kw = "if" if idx_e == 0 else "} else if"
            wt_var = f"wt_nv_l_{idx_e}"
            wt_csv = ", ".join(f"{v}u" for v in wt_vals)
            branch_lines.append(
                f"            {kw} (type == {enum_str} && !device->tunables.agx_tuning_disabled &&\n"
                "                device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
                "                device->architecture != vk_device_architecture::NVIDIA_PRE_TURING &&\n"
                f"                device->coopmat_m == {wt_vals[7]}u && device->coopmat_n == {wt_vals[8]}u && device->coopmat_k == {wt_vals[9]}u &&\n"
                f"                mm_warp_8 == {wt_vals[10]}u && tc_mmq.size() > 2u) {{\n"
                f"                const std::vector<uint32_t> {wt_var} = {{ {wt_csv} }};\n"
                f"                if (ggml_vk_matmul_shmem_support(device, {wt_var}, false, {enum_str})) {{\n"
                "                    tc_mmq_nv_l = tc_mmq;\n"
                f"                    {comment}\n"
                f"                    tc_mmq_nv_l[2] = {{ {wt_var}, {{ {denoms[0]}u, {denoms[1]}u, {denoms[2]}u }}, {align_v}u }};\n"
                "                    tc_q = &tc_mmq_nv_l;\n"
                "                }"
            )
        branch_lines.append("            }")
        nv_l_block = (
            "        for (const auto type : non_lut_quant_types) {\n"
            "            const std::vector<vk_tile_config> * tc_q = &tc_mmq;\n"
            "            std::vector<vk_tile_config> tc_mmq_nv_l;\n"
            + "\n".join(branch_lines)
            + "\n"
            "            if (device->coopmat_acc_f16_support) {\n"
            "                cm1_create_quant({type, GGML_TYPE_F32, false, true},  *tc_q, \"matmul_quant_f32_f16acc\", matmul_quant_f32_f16acc_cm1_len, matmul_quant_f32_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
            "                cm1_create_quant({type, GGML_TYPE_F16, false, true},  *tc_q, \"matmul_quant_f16_f16acc\", matmul_quant_f16_f16acc_cm1_len, matmul_quant_f16_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
            "            }\n"
            "            if (device->coopmat_acc_f32_support) {\n"
            "                cm1_create_quant({type, GGML_TYPE_F32, false, false}, *tc_q, \"matmul_quant_f32\",        matmul_quant_f32_cm1_len,        matmul_quant_f32_cm1_data,        sizeof(vk_mat_mat_push_constants), 3);\n"
            "                cm1_create_quant({type, GGML_TYPE_F16, false, false}, *tc_q, \"matmul_quant_f16\",        matmul_quant_f16_cm1_len,        matmul_quant_f16_cm1_data,        sizeof(vk_mat_mat_push_constants), 3);\n"
            "            }\n"
            "        }"
        )
        if existing_match is not None:
            src, n_rep = existing_nv_l_re.subn(lambda _m: nv_l_block, src)
            _require_anchor(n_rep == 1, f"Expected 1 existing Turing cm1 large-tile block, found {n_rep}")
        else:
            q8_anchor = (
                "        for (const auto type : non_lut_quant_types) {\n"
                "            if (device->coopmat_acc_f16_support) {\n"
                "                cm1_create_quant({type, GGML_TYPE_F32, false, true},  tc_mmq, \"matmul_quant_f32_f16acc\", matmul_quant_f32_f16acc_cm1_len, matmul_quant_f32_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "                cm1_create_quant({type, GGML_TYPE_F16, false, true},  tc_mmq, \"matmul_quant_f16_f16acc\", matmul_quant_f16_f16acc_cm1_len, matmul_quant_f16_f16acc_cm1_data, sizeof(vk_mat_mat_push_constants), 3);\n"
                "            }\n"
                "            if (device->coopmat_acc_f32_support) {\n"
                "                cm1_create_quant({type, GGML_TYPE_F32, false, false}, tc_mmq, \"matmul_quant_f32\",        matmul_quant_f32_cm1_len,        matmul_quant_f32_cm1_data,        sizeof(vk_mat_mat_push_constants), 3);\n"
                "                cm1_create_quant({type, GGML_TYPE_F16, false, false}, tc_mmq, \"matmul_quant_f16\",        matmul_quant_f16_cm1_len,        matmul_quant_f16_cm1_data,        sizeof(vk_mat_mat_push_constants), 3);\n"
                "            }\n"
                "        }"
            )
            src = _replace_exact(src, q8_anchor, nv_l_block, 1, "cm1 non_lut_quant_types loop anchor in ggml-vulkan.cpp")

    # 2. Inject narrow-N coopmat tile overrides strictly gated to NVIDIA_TURING Q4_K (idempotent)
    mm_n32 = winners.get("mm_n32")
    mm_n16 = winners.get("mm_n16")
    if mm_n32 is not None or mm_n16 is not None:
        n_anchor = (
            "        const uint32_t wm = (agx_narrow && bn == 32u && bm == 128u) ? 32u\n"
            "                          : (bn == 8u) ? 16u\n"
            "                          : (subgroup_size > 32 ? 32u : 16u);\n"
            "        const uint32_t wn = std::min(bn, subgroup_size > 64 ? 32u : 16u);\n"
            "        const uint32_t subgroup_count = (bm / wm) * (bn / wn);\n"
            "        const uint32_t workgroup_size = subgroup_count * subgroup_size;"
        )
        overrides: List[str] = []
        for target_bn, pair in ((32, mm_n32), (16, mm_n16)):
            if pair is None:
                continue
            existing_n_re = re.compile(
                rf"        if \(bn == {target_bn}u && type == GGML_TYPE_Q4_K && !device->tunables.agx_tuning_disabled &&\n"
                r"            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
                r"            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
                r".*?            return;\n        \}\n",
                re.DOTALL,
            )
            src = existing_n_re.sub("", src)
            g, spd, _, _ = pair
            overrides.append(
                f"        if (bn == {target_bn}u && type == GGML_TYPE_Q4_K && !device->tunables.agx_tuning_disabled &&\n"
                f"            device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
                f"            device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
                f"            subgroup_size == {g.warp_size}u && tm == {g.tm}u && tn == {g.tn}u && tk == {g.tk}u &&\n"
                f"            ggml_vk_matmul_shmem_support(device, {{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, tm, tn, tk, {g.warp_size} }}, false, type)) {{\n"
                f"            // Evolved narrow_n{target_bn} by Sandrune-Evolve (ABBA +{spd:.2f}% on RTX 2060)\n"
                f"            configs.push_back({{ {{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, tm, tn, tk, {g.warp_size} }}, {{ {g.bm}, {g.bn}, 1 }}, {max(g.bk, 32)}u, {g.bn}u }});\n"
                f"            return;\n"
                f"        }}"
            )
        src = _replace_exact(src, n_anchor, "\n".join(overrides) + "\n" + n_anchor, 1, "add_narrow_n_cm1_tile anchor in ggml-vulkan.cpp")

    # 3. Localized mul_mat_vecq rows override strictly scoped to NVIDIA_TURING
    mv_q8 = winners.get("mv_q8")
    mv_q4k_n1 = winners.get("mv_q4k_n1")
    mv_q4k_n4 = winners.get("mv_q4k_n4")

    q8_rows = mv_q8[0].num_rows if (mv_q8 is not None and mv_q8[0].num_rows != 2) else None
    q4k_n1_rows = mv_q4k_n1[0].num_rows if (mv_q4k_n1 is not None and mv_q4k_n1[0].num_rows != 4) else None
    q4k_n4_rows = mv_q4k_n4[0].num_rows if (mv_q4k_n4 is not None and mv_q4k_n4[0].num_rows != 4) else None

    if q8_rows is not None or q4k_n1_rows is not None or q4k_n4_rows is not None:
        old_rows = (
            "                    if (nv_turing_plus_dmmv) {\n"
            "                        // Empirically tuned on Turing (RTX 2060): amortizes Q8_1 loads across rows\n"
            "                        // (+13%..+58% n=1, +42% K=4096, 2.16x..2.17x n=4..8 batched decode).\n"
            "                        if (shader.type == GGML_TYPE_Q4_K || shader.type == GGML_TYPE_Q5_K ||\n"
            "                            shader.type == GGML_TYPE_Q3_K || shader.type == GGML_TYPE_Q6_K ||\n"
            "                            shader.type == GGML_TYPE_IQ3_XXS || shader.type == GGML_TYPE_IQ3_S ||\n"
            "                            shader.type == GGML_TYPE_IQ4_XS || shader.type == GGML_TYPE_MXFP4) {\n"
            "                            rows = 4u;\n"
            "                        } else if ((shader.type == GGML_TYPE_Q5_0 || shader.type == GGML_TYPE_IQ4_NL ||\n"
            "                                    shader.type == GGML_TYPE_Q2_K || shader.type == GGML_TYPE_Q8_0) && i > 0) {\n"
            "                            rows = 4u;\n"
            "                        } else if (shader.type == GGML_TYPE_Q4_0 || shader.type == GGML_TYPE_IQ4_NL ||\n"
            "                                   shader.type == GGML_TYPE_Q8_0) {\n"
            "                            rows = 2u;\n"
            "                        }\n"
            "                    }"
        )
        turing_lines = [
            old_rows,
            "                    if (nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING) {",
        ]
        if q8_rows is not None:
            turing_lines.append("                        if (shader.type == GGML_TYPE_Q8_0 && i == 0) {")
            turing_lines.append(f"                            rows = {q8_rows}u;")
            turing_lines.append("                        }")
        if q4k_n1_rows is not None and q4k_n4_rows is not None and q4k_n1_rows == q4k_n4_rows:
            turing_lines.append("                        if (shader.type == GGML_TYPE_Q4_K) {")
            turing_lines.append(f"                            rows = {q4k_n1_rows}u;")
            turing_lines.append("                        }")
        else:
            if q4k_n1_rows is not None:
                turing_lines.append("                        if (shader.type == GGML_TYPE_Q4_K && i == 0) {")
                turing_lines.append(f"                            rows = {q4k_n1_rows}u;")
                turing_lines.append("                        }")
            if q4k_n4_rows is not None:
                turing_lines.append("                        if (shader.type == GGML_TYPE_Q4_K && i > 0) {")
                turing_lines.append(f"                            rows = {q4k_n4_rows}u;")
                turing_lines.append("                        }")
        turing_lines.append("                    }")
        existing_rows_re = re.compile(
            re.escape(old_rows)
            + r"\n                    if \(nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING\) \{.*?\n                    \}",
            re.DOTALL,
        )
        if existing_rows_re.search(src):
            src, n_rep = existing_rows_re.subn(lambda _m: "\n".join(turing_lines), src)
            _require_anchor(n_rep == 1, f"Expected 1 existing Turing rows override block, found {n_rep}")
        else:
            src = _replace_exact(src, old_rows, "\n".join(turing_lines), 1, "nv_turing_plus_dmmv rows anchor")

    # 4. Consolidated WG size & spec-constant override in pipeline_dequant_mul_mat_vec_q8_1_f32 creation
    multisg_branches: List[str] = []
    for enum_str, pair, cond_cols in (
        ("GGML_TYPE_Q8_0", mv_q8, "i == 0"),
        ("GGML_TYPE_Q4_K", mv_q4k_n1, "i == 0"),
        ("GGML_TYPE_Q4_K", mv_q4k_n4, "i > 0"),
    ):
        if pair is None:
            continue
        g = pair[0]
        w_macro = "DMMV_WG_SIZE_SUBGROUP" if g.reduction == "subgroup_no_shmem" else "DMMV_WG_SIZE_LARGE"
        needs_wg = (g.reduction == "subgroup_no_shmem" and g.block_size != g.warp_size)
        needs_q8_hoist = (g.quant_type == "q8_0" and g.use_hoist == 1)
        needs_spec = (g.k_unroll != 4 or (g.use_hoist == 0 and g.quant_type == "q4_K") or needs_q8_hoist)
        if not needs_wg and not needs_spec:
            continue
        kw = "if" if not multisg_branches else "} else if"
        branch = [
            f"                    {kw} (nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING &&",
            f"                        w == {w_macro} && {cond_cols} && shader.type == {enum_str}) {{",
        ]
        if needs_wg:
            sg_mult = max(1, g.block_size // max(1, g.warp_size))
            branch.append(f"                        mmvq_spec[0] = {g.block_size}u;")
            branch.append(f"                        den_rows = rows * {sg_mult}u;")
        if needs_spec:
            allow_hoist = 1 if g.use_hoist != 0 else 0
            branch.append(f"                        mmvq_spec.push_back({g.k_unroll}u);")
            branch.append(f"                        mmvq_spec.push_back({allow_hoist}u);")
            if needs_q8_hoist:
                branch.append("                        mmvq_spec.push_back(1u);")
        multisg_branches.append("\n".join(branch))
    if multisg_branches:
        create_anchor_modern = (
            "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
            "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
            "                                            sizeof(vk_mat_vec_push_constants), {den_rows, 1, 1}, mmvq_spec,\n"
            "                                            1, true, use_subgroups, req_sg_int);"
        )
        create_anchor_legacy = (
            "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
            "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
            "                                            sizeof(vk_mat_vec_push_constants), {rows, 1, 1}, {wg_size_subgroup_int, rows, i+1},\n"
            "                                            1, true, use_subgroups, subgroup_size_int);"
        )
        if create_anchor_modern in src:
            existing_multisg_re = re.compile(
                r"                    if \(nv_turing_plus_dmmv && device->architecture == vk_device_architecture::NVIDIA_TURING &&.*?\n                    \}\n"
                + re.escape(create_anchor_modern),
                re.DOTALL,
            )
            replacement = (
                "\n".join(multisg_branches)
                + "\n                    }\n"
                + create_anchor_modern
            )
            if existing_multisg_re.search(src):
                src, n_rep = existing_multisg_re.subn(lambda _m: replacement, src)
                _require_anchor(n_rep == 1, f"Expected 1 existing Turing q8_1 pipeline block, found {n_rep}")
            else:
                src = _replace_exact(src, create_anchor_modern, replacement, 1, "q8_1 pipeline create anchor")
        else:
            replacement = (
                "                    uint32_t den_rows = rows;\n"
                "                    std::vector<uint32_t> mmvq_spec = { wg_size_subgroup_int, rows, i + 1 };\n"
                + "\n".join(multisg_branches)
                + "\n                    }\n"
                "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
                "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
                "                                            sizeof(vk_mat_vec_push_constants), {den_rows, 1, 1}, mmvq_spec,\n"
                "                                            1, true, use_subgroups, subgroup_size_int);"
            )
            src = _replace_exact(src, create_anchor_legacy, replacement, 1, "q8_1 pipeline create anchor")

    # 5. Subgroup no-shmem workgroup selector strictly AFTER dmmv_wg assignment (NVIDIA_TURING only)
    sg_overrides: List[str] = []
    if mv_q8 is not None and mv_q8[0].reduction == "subgroup_no_shmem":
        sg_overrides.append(
            f"    if (b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&\n"
            f"        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            f"        ctx->device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
            f"        a_type == GGML_TYPE_Q8_0 && num_cols == 1u) {{\n"
            f"        // Evolved by Sandrune-Evolve: DMMV_WG_SIZE_SUBGROUP avoids shmem reduction (+{mv_q8[1]:.2f}%)\n"
            f"        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;\n"
            f"    }}"
        )
    if mv_q4k_n1 is not None and mv_q4k_n1[0].reduction == "subgroup_no_shmem":
        sg_overrides.append(
            f"    if (b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&\n"
            f"        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            f"        ctx->device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
            f"        a_type == GGML_TYPE_Q4_K && num_cols == 1u) {{\n"
            f"        // Evolved by Sandrune-Evolve: DMMV_WG_SIZE_SUBGROUP avoids reg cliff (+{mv_q4k_n1[1]:.2f}%)\n"
            f"        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;\n"
            f"    }}"
        )
    if mv_q4k_n4 is not None and mv_q4k_n4[0].reduction == "subgroup_no_shmem":
        sg_overrides.append(
            f"    if (b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&\n"
            f"        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            f"        ctx->device->architecture == vk_device_architecture::NVIDIA_TURING &&\n"
            f"        a_type == GGML_TYPE_Q4_K && num_cols > 1u) {{\n"
            f"        // Evolved by Sandrune-Evolve: DMMV_WG_SIZE_SUBGROUP for batched MMVQ (+{mv_q4k_n4[1]:.2f}%)\n"
            f"        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;\n"
            f"    }}"
        )
    if sg_overrides:
        wg_prefix = (
            "            if ((intel_gen9_q6_sb8_n1 ? (m <= 8192) : (m < 4096)) && k >= 1024) {\n"
            "                dmmv_wg = DMMV_WG_SIZE_LARGE;\n"
            "            }\n"
            "        } else {\n"
            "            // Intel Gen9 non-DP4A (24 EUs): DMMV_WG_SIZE_SUBGROUP already saturates all EUs above m=512\n"
            "            // for quantized n=1 decode and avoids shared-memory reduction barriers (+14.2% LFM2.5-1.2B Q8_0,\n"
            "            // +11.0% LFM3-1.7B Q4_K_M, +6.4% Qwen3.5-4B Q8_0, +1.5% Qwen3.5-4B Q4_K_M on Intel UHD CML GT2);\n"
            "            // keep non-quantized F16/F32/BF16 on LARGE (preserves intel_gen9_f16_n1 vec8-hybrid).\n"
            "            const uint32_t max_m = (!ctx->device->tunables.agx_tuning_disabled && num_cols == 1u &&\n"
            "                                    ggml_is_quantized(a_type) &&\n"
            "                                    ggml_vk_is_intel_gen9_non_dp4a(ctx->device)) ? 512u : 8192u;\n"
            "            if (m <= max_m && k >= 1024) {\n"
            "                dmmv_wg = DMMV_WG_SIZE_LARGE;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "\n"
        )
        wg_suffix = (
            "    if (b_type == GGML_TYPE_Q8_1) {\n"
            "        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {\n"
            "            dmmv_wg = DMMV_WG_SIZE_SUBGROUP;\n"
            "        }"
        )
        wg_anchor = wg_prefix + wg_suffix
        wg_replacement = wg_prefix + "\n".join(sg_overrides) + "\n\n" + wg_suffix
        existing_sg_re = re.compile(
            re.escape(wg_prefix)
            + r"(?:    if \(b_type == GGML_TYPE_Q8_1 && !ctx->device->tunables.agx_tuning_disabled &&\n"
            r"        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&\n"
            r"        ctx->device->architecture == vk_device_architecture::NVIDIA_TURING &&.*?\n    \}\n)+"
            + re.escape("\n" + wg_suffix),
            re.DOTALL,
        )
        if existing_sg_re.search(src):
            src, n_rep = existing_sg_re.subn(lambda _m: wg_replacement, src)
            _require_anchor(n_rep == 1, f"Expected 1 existing Turing dmmv_wg selector block, found {n_rep}")
        else:
            src = _replace_exact(src, wg_anchor, wg_replacement, 1, "post-declaration ordinary dmmv_wg Q8_1 anchor")

    return src


def _patch_mul_mat_vecq_comp(
    mv_src: str,
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> str:
    """
    Safely update mul_mat_vecq.comp with:
      1) Multi-subgroup USE_SUBGROUP_ADD_NO_SHMEM support (identical when 1 subgroup/WG).
      2) Optional Vulkan SPIR-V specialization constants MMVQ_K_UNROLL (default 4u) and
         MMVQ_ALLOW_HOIST (default 1u) so non-Turing GPUs retain identical 3-constant defaults.
    """
    mv_winners = [
        winners.get(s)
        for s in ("mv_q8", "mv_q4k_n1", "mv_q4k_n4", "mv_q40_n1", "mv_q8_n1")
        if winners.get(s) is not None
    ]
    mv_q8 = winners.get("mv_q8") or winners.get("mv_q8_n1")
    needs_multisg = any(
        w[0].reduction == "subgroup_no_shmem" and w[0].block_size > w[0].warp_size
        for w in mv_winners  # type: ignore[union-attr]
    )
    needs_q8_hoist = (mv_q8 is not None and mv_q8[0].use_hoist == 1)
    needs_ku_spec = any(w[0].k_unroll != 4 for w in mv_winners)  # type: ignore[union-attr]
    needs_hoist_spec = needs_q8_hoist or any(
        w[0].use_hoist == 0 and w[0].quant_type == "q4_K"
        for w in mv_winners  # type: ignore[union-attr]
    )
    has_ku_decl = "layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;" in mv_src
    needs_ku_patch = needs_ku_spec and not has_ku_decl
    if not needs_multisg and not needs_ku_patch and not needs_hoist_spec:
        return mv_src

    src = mv_src
    if needs_multisg:
        old_tid = "    const uint tid = gl_LocalInvocationID.x;"
        new_tid = (
            "#ifdef USE_SUBGROUP_ADD_NO_SHMEM\n"
            "    const uint tid = gl_SubgroupInvocationID;\n"
            "    const uint eff_bs = gl_SubgroupSize;\n"
            "#else\n"
            "    const uint tid = gl_LocalInvocationID.x;\n"
            "    const uint eff_bs = BLOCK_SIZE;\n"
            "#endif"
        )
        if new_tid not in src:
            src = _replace_exact(src, old_tid, new_tid, 1, "tid in mul_mat_vecq.comp")

        old_stride = "    const uint col_stride = K_PER_ITER * BLOCK_SIZE;"
        new_stride = "    const uint col_stride = K_PER_ITER * eff_bs;"
        if new_stride not in src:
            src = _replace_exact(src, old_stride, new_stride, 1, "col_stride in mul_mat_vecq.comp")

        old_first_row = "    const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);"
        new_first_row = (
            "#ifdef USE_SUBGROUP_ADD_NO_SHMEM\n"
            "    const uint first_row = NUM_ROWS * ((gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z) * gl_NumSubgroups + gl_SubgroupID);\n"
            "#else\n"
            "    const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);\n"
            "#endif"
        )
        if new_first_row not in src:
            src = _replace_exact(src, old_first_row, new_first_row, 1, "first_row in mul_mat_vecq.comp")

    if needs_ku_patch or needs_hoist_spec:
        if needs_q8_hoist:
            # The live shader gained an ``&& !defined(IQ4_NL_SB4)`` clause inside the
            # DATA_A_IQ4_NL branch; match whichever form is present (SB4-aware or pre-SB4)
            # and preserve that clause in the rewritten guard.
            old_hoist_if = "#if (defined(DATA_A_QUANT_LEGACY) && !(defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8))) || defined(DATA_A_MXFP4) || (defined(DATA_A_IQ4_NL) && !(defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8)))"
            new_hoist_if = "#if (defined(DATA_A_QUANT_LEGACY) && !defined(DATA_A_Q8_0) && !(defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8))) || defined(DATA_A_MXFP4) || (defined(DATA_A_IQ4_NL) && !(defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8)))"
            old_hoist_if_sb4 = old_hoist_if[:-1] + " && !defined(IQ4_NL_SB4))"
            new_hoist_if_sb4 = new_hoist_if[:-1] + " && !defined(IQ4_NL_SB4))"
            if new_hoist_if not in src and new_hoist_if_sb4 not in src:
                if old_hoist_if_sb4 in src:
                    src = _replace_exact(src, old_hoist_if_sb4, new_hoist_if_sb4, 1, "MMVQ_USE_HOIST Q8_0 guard in mul_mat_vecq.comp")
                else:
                    src = _replace_exact(src, old_hoist_if, new_hoist_if, 1, "MMVQ_USE_HOIST Q8_0 guard in mul_mat_vecq.comp")

        ls_decl = "layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;"
        ku_decl = "layout(constant_id = 3) const uint MMVQ_K_UNROLL = 4u;"
        hoist_decl = "layout(constant_id = 4) const uint MMVQ_ALLOW_HOIST = 1u;"
        q8_hoist_decl = "layout(constant_id = 5) const uint MMVQ_Q8_HOIST = 0u;"

        if ku_decl not in src:
            src = _replace_exact(src, ls_decl, ls_decl + "\n" + ku_decl, 1, "local_size_x_id in mul_mat_vecq.comp")
        if needs_hoist_spec and hoist_decl not in src:
            src = _replace_exact(src, ku_decl, ku_decl + "\n" + hoist_decl, 1, "MMVQ_ALLOW_HOIST in mul_mat_vecq.comp")
        if needs_q8_hoist and q8_hoist_decl not in src:
            src = _replace_exact(src, hoist_decl, hoist_decl + "\n" + q8_hoist_decl, 1, "MMVQ_Q8_HOIST in mul_mat_vecq.comp")

        if needs_hoist_spec:
            # The live shader gained an ``|| (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB4))``
            # clause on this per-row hoist guard. Match whichever guard form is present
            # (SB4-aware or pre-SB4) and preserve that clause, so the export stays exact
            # and idempotent on both the live shader and pre-SB4 fixture strings.
            iter_guard_sb4 = (
                "(defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB4))"
            )
            iter_guard_pre = (
                "(defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8))"
            )
            q8_hoist_branch = (
                "#elif defined(DATA_A_Q8_0) && !defined(Q8_0_SB8)\n"
                "    const bool hoist_a = (MMVQ_Q8_HOIST != 0u);\n"
            )

            def _mk_iter_hoist(with_q8: bool, guard: str = iter_guard_pre, allow: bool = True) -> str:
                return (
                    "#if MMVQ_USE_HOIST\n"
                    "    // Load and unpack the weight block once per row, then reuse it for all columns.\n"
                    "#if " + guard + "\n"
                    "    const bool hoist_a = (NUM_COLS > 1u);\n"
                    + (q8_hoist_branch if with_q8 else "")
                    + "#else\n"
                    "    const bool hoist_a = true;\n"
                    "#endif\n"
                    "    a_tile a_tiles[NUM_ROWS];\n"
                    + ("    if (hoist_a && MMVQ_ALLOW_HOIST != 0u) {\n" if allow else "    if (hoist_a) {\n")
                    + "        uint ibi = first_row*p.ncols;\n"
                    "        [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                    "            const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n"
                    "            ibi += p.ncols;\n"
                    "            a_tiles[n] = load_a_tile(a_block_idx, b_qs_idx);\n"
                    "        }\n"
                    "    }\n"
                    "#endif"
                )

            old_iter_hoist = _mk_iter_hoist(False, iter_guard_pre, False)
            old_iter_hoist_sb4 = _mk_iter_hoist(False, iter_guard_sb4, False)
            iter_hoist_allow = _mk_iter_hoist(False, iter_guard_pre, True)
            iter_hoist_allow_sb4 = _mk_iter_hoist(False, iter_guard_sb4, True)
            iter_hoist_q8 = _mk_iter_hoist(True, iter_guard_pre, True)
            iter_hoist_q8_sb4 = _mk_iter_hoist(True, iter_guard_sb4, True)
            if needs_q8_hoist:
                if iter_hoist_q8 not in src and iter_hoist_q8_sb4 not in src:
                    if iter_hoist_allow_sb4 in src:
                        src = _replace_exact(src, iter_hoist_allow_sb4, iter_hoist_q8_sb4, 1, "iter hoist block Q8_0 upgrade in mul_mat_vecq.comp")
                    elif iter_hoist_allow in src:
                        src = _replace_exact(src, iter_hoist_allow, iter_hoist_q8, 1, "iter hoist block Q8_0 upgrade in mul_mat_vecq.comp")
                    elif old_iter_hoist_sb4 in src:
                        src = _replace_exact(src, old_iter_hoist_sb4, iter_hoist_q8_sb4, 1, "iter hoist block in mul_mat_vecq.comp")
                    else:
                        src = _replace_exact(src, old_iter_hoist, iter_hoist_q8, 1, "iter hoist block in mul_mat_vecq.comp")
            elif (
                iter_hoist_allow not in src
                and iter_hoist_allow_sb4 not in src
                and iter_hoist_q8 not in src
                and iter_hoist_q8_sb4 not in src
            ):
                if old_iter_hoist_sb4 in src:
                    src = _replace_exact(src, old_iter_hoist_sb4, iter_hoist_allow_sb4, 1, "iter hoist block in mul_mat_vecq.comp")
                else:
                    src = _replace_exact(src, old_iter_hoist, iter_hoist_allow, 1, "iter hoist block in mul_mat_vecq.comp")

            old_iter_dot = (
                "#if MMVQ_USE_HOIST\n"
                "        if (hoist_a) {\n"
                "            [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                "                temp[j][n] += dot_a_tile(a_tiles[n]);\n"
                "            }\n"
                "        } else {\n"
                "            uint ibi = first_row*p.ncols;\n"
                "            [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                "                const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n"
                "                ibi += p.ncols;\n"
                "                temp[j][n] += dot_a_tile(load_a_tile(a_block_idx, b_qs_idx));\n"
                "            }\n"
                "        }\n"
                "#else\n"
                "        uint ibi = first_row*p.ncols;\n"
                "        [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                "            const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n"
                "            ibi += p.ncols;\n"
                "            temp[j][n] += mmvq_dot_product(a_block_idx, b_qs_idx);\n"
                "        }\n"
                "#endif"
            )
            new_iter_dot = (
                "#if MMVQ_USE_HOIST\n"
                "        if (hoist_a && MMVQ_ALLOW_HOIST != 0u) {\n"
                "            [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                "                temp[j][n] += dot_a_tile(a_tiles[n]);\n"
                "            }\n"
                "        } else {\n"
                "            uint ibi = first_row*p.ncols;\n"
                "            [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                "                const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n"
                "                ibi += p.ncols;\n"
                "                temp[j][n] += dot_a_tile(load_a_tile(a_block_idx, b_qs_idx));\n"
                "            }\n"
                "        }\n"
                "#else\n"
                "        uint ibi = first_row*p.ncols;\n"
                "        [[unroll]] for (uint n = 0; n < num_rows; ++n) {\n"
                "            const uint a_block_idx = (ibi + col)/QUANT_K_Q8_1 + a_offset;\n"
                "            ibi += p.ncols;\n"
                "            temp[j][n] += mmvq_dot_product(a_block_idx, b_qs_idx);\n"
                "        }\n"
                "#endif"
            )
            if new_iter_dot not in src:
                src = _replace_exact(src, old_iter_dot, new_iter_dot, 1, "iter dot block in mul_mat_vecq.comp")

        if "if (MMVQ_K_UNROLL == 1u) {" not in src:
            old_loop = (
                "    while (num_iters >= 4) {\n"
                "        // Manually partially unroll the loop\n"
                "        [[unroll]] for (uint k = 0; k < 4; ++k) {\n"
                "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "            col += col_stride;\n"
                "        }\n"
                "\n"
                "        num_iters -= 4;\n"
                "    }\n"
                "\n"
                "    if (num_iters >= 2) {\n"
                "        // Manually partially unroll the loop\n"
                "        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "        col += col_stride;\n"
                "        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "        col += col_stride;\n"
                "        num_iters -= 2;\n"
                "    }\n"
                "\n"
                "    if (num_iters > 0) {\n"
                "        iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "    }"
            )
            new_loop = (
                "    if (MMVQ_K_UNROLL == 1u) {\n"
                "        while (num_iters > 0u) {\n"
                "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "            col += col_stride;\n"
                "            num_iters--;\n"
                "        }\n"
                "    } else if (MMVQ_K_UNROLL == 2u) {\n"
                "        while (num_iters >= 2u) {\n"
                "            [[unroll]] for (uint k = 0; k < 2; ++k) {\n"
                "                iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "                col += col_stride;\n"
                "            }\n"
                "            num_iters -= 2u;\n"
                "        }\n"
                "        if (num_iters > 0u) {\n"
                "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "        }\n"
                "    } else {\n"
                "        while (num_iters >= 4) {\n"
                "            // Manually partially unroll the loop\n"
                "            [[unroll]] for (uint k = 0; k < 4; ++k) {\n"
                "                iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "                col += col_stride;\n"
                "            }\n"
                "\n"
                "            num_iters -= 4;\n"
                "        }\n"
                "\n"
                "        if (num_iters >= 2) {\n"
                "            // Manually partially unroll the loop\n"
                "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "            col += col_stride;\n"
                "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "            col += col_stride;\n"
                "            num_iters -= 2;\n"
                "        }\n"
                "\n"
                "        if (num_iters > 0) {\n"
                "            iter(temp, first_row, num_rows, col, b_qs_idx);\n"
                "        }\n"
                "    }"
            )
            src = _replace_exact(src, old_loop, new_loop, 1, "K loop in mul_mat_vecq.comp")

        if needs_hoist_spec:
            old_tail = (
                "#if MMVQ_USE_HOIST\n"
                "        // Pass the known tail size to allow unrolling.\n"
                "        if (NUM_ROWS == 2u) {"
            )
            new_tail = (
                "#if MMVQ_USE_HOIST\n"
                "        // Pass the known tail size to allow unrolling.\n"
                "        if (MMVQ_ALLOW_HOIST != 0u && NUM_ROWS == 2u) {"
            )
            if new_tail not in src:
                src = _replace_exact(src, old_tail, new_tail, 1, "tail guard in mul_mat_vecq.comp")

    return src


def export_turing_patch(
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    out_patch: Path = DEFAULT_PATCH_PATH,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Path:
    """Inspect hardware-verified archive entries and emit a per-device localized unified diff."""
    archive = ConstrainedMapElitesArchive.load(archive_path)
    winners = get_verified_turing_winners(
        archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
    )
    if not winners:
        raise RuntimeError(f"No verified NVIDIA Turing winners (>= {min_speedup_pct}% ABBA speedup & parity OK & > Random Search) in {archive_path}")

    diffs: List[str] = []

    cpp_rel = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    cpp_path = REPO_ROOT / cpp_rel
    old_cpp = cpp_path.read_text(encoding="utf-8")
    new_cpp = _patch_ggml_vulkan_cpp(old_cpp, winners)
    cpp_diff = _unified_diff(cpp_rel, old_cpp, new_cpp)
    if cpp_diff:
        diffs.append(cpp_diff)

    mv_rel = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp"
    mv_path = REPO_ROOT / mv_rel
    old_mv = mv_path.read_text(encoding="utf-8")
    new_mv = _patch_mul_mat_vecq_comp(old_mv, winners)
    mv_diff = _unified_diff(mv_rel, old_mv, new_mv)
    if mv_diff:
        diffs.append(mv_diff)

    full_patch = "".join(diffs)
    _ensure_ascii(full_patch, "exported patch")
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    out_patch.write_text(full_patch, encoding="utf-8")
    return out_patch


def patch_sha256(patch_path: Path) -> str:
    return hashlib.sha256(patch_path.read_bytes()).hexdigest()


def exported_production_genome(genome: KernelGenome) -> KernelGenome:
    """Project an archive genome onto the exact specialization parameters lowered by mul_mm.comp / ggml-vulkan.cpp."""
    if genome.op == "mul_mm_cm1":
        return replace(
            genome,
            shmem_pad=4,
            k_loop_unroll=1,
            load_unroll=1,
            b_row_major=1,
            stage_alias_buf_a=1 if (genome.f16acc == 1 and genome.quant_type != "bf16") else 0,
            swizzle_a=None,
            swizzle_b=None,
        )
    if genome.op == "mul_mm_scalar":
        return replace(
            genome,
            shmem_pad=1,
            load_unroll=1,
            b_row_major=0,
            stage_alias_buf_a=0,
            swizzle_a=None,
            swizzle_b=None,
        )
    if genome.op == "mul_mat_vecq":
        return replace(genome, lane_perm=None)
    return genome


def _split_intel_warptile_sections(block_body: str) -> Tuple[List[str], List[str], List[str]]:
    """Partition an existing Intel non-coopmat warptile block into (small, medium_f16, medium_q4k) lines."""
    small_lines: List[str] = []
    med_f16_lines: List[str] = []
    med_q_lines: List[str] = []
    pending_comment: Optional[str] = None
    for raw_ln in block_body.splitlines():
        stripped = raw_ln.strip()
        if not stripped or "Evolved by Sandrune-Evolve:" in stripped:
            continue
        if stripped.startswith("// Small tile"):
            pending_comment = raw_ln
            continue
        if stripped.startswith("// Medium F16"):
            pending_comment = raw_ln
            continue
        if stripped.startswith("// Medium quant"):
            pending_comment = raw_ln
            continue
        if stripped.startswith(("s_warptile", "s_mmq_wg_denoms", "s_align")):
            if pending_comment is not None:
                small_lines.append(pending_comment)
                pending_comment = None
            small_lines.append(raw_ln)
        elif stripped.startswith(("m_warptile ", "m_warptile=", "m_warptile_id", "m_wg_denoms")):
            if pending_comment is not None:
                med_f16_lines.append(pending_comment)
                pending_comment = None
            med_f16_lines.append(raw_ln)
        elif stripped.startswith(("m_warptile_mmq", "m_warptile_mmqid", "m_mmq_wg_denoms", "m_align")):
            if pending_comment is not None:
                med_q_lines.append(pending_comment)
                pending_comment = None
            med_q_lines.append(raw_ln)
    return small_lines, med_f16_lines, med_q_lines


def _patch_intel_ggml_vulkan_cpp(
    cpp_src: str,
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> str:
    src = cpp_src
    mm_m_q4k = winners.get("mm_m_q4k")
    mm_s_q4k = winners.get("mm_s_q4k")
    mm_m_f16 = winners.get("mm_m_f16")

    existing_warptile_re = re.compile(
        r"        if \(device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled\) \{\n(.*?)\n        \}",
        re.DOTALL,
    )
    existing_matches = list(existing_warptile_re.finditer(src))
    existing_s: List[str] = []
    existing_m_f16: List[str] = []
    existing_m_q: List[str] = []
    if existing_matches:
        _require_anchor(len(existing_matches) == 1, f"Expected 1 existing Intel non-coopmat tuning block, found {len(existing_matches)}")
        existing_s, existing_m_f16, existing_m_q = _split_intel_warptile_sections(existing_matches[0].group(1))

    lines: List[str] = [
        "        if (device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled) {",
        "            // Evolved by Sandrune-Evolve: eliminate Gen9 >128-GRF spills -> SIMD16",
    ]
    needs_roll = False
    if mm_s_q4k is not None:
        g, spd, _, _ = mm_s_q4k
        needs_roll = needs_roll or (g.k_loop_unroll == 0)
        lines.extend([
            f"            // Small tile (ABBA +{spd:.2f}% on Intel UHD 630):",
            f"            s_warptile       = {{ {g.block_size}, {g.bm}, {g.bn}, 32, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            s_warptile_mmq   = {{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            s_warptile_id    = {{ {g.block_size}, {g.bm}, {g.bn}, 32, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            s_warptile_mmqid = {{ {g.block_size}, {g.bm}, {g.bn}, 32, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            s_mmq_wg_denoms  = s_wg_denoms = {{ {g.bm}, {g.bn}, 1 }};",
            "            s_align          = 32;",
        ])
    elif existing_s:
        lines.extend(existing_s)

    if mm_m_f16 is not None:
        g, spd, _, _ = mm_m_f16
        needs_roll = needs_roll or (g.k_loop_unroll == 0)
        lines.extend([
            f"            // Medium F16 tile (ABBA +{spd:.2f}% on Intel UHD 630):",
            f"            m_warptile       = {{ {g.block_size}, {g.bm}, {g.bn}, 32, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            m_warptile_id    = {{ {g.block_size}, {g.bm}, {g.bn}, 32, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            m_wg_denoms      = {{ {g.bm}, {g.bn}, 1 }};",
        ])
    elif existing_m_f16:
        lines.extend(existing_m_f16)

    if mm_m_q4k is not None:
        g, spd, _, _ = mm_m_q4k
        needs_roll = needs_roll or (g.k_loop_unroll == 0)
        lines.extend([
            f"            // Medium quant tile (ABBA +{spd:.2f}% on Intel UHD 630):",
            f"            m_warptile_mmq   = {{ {g.block_size}, {g.bm}, {g.bn}, {g.bk}, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            m_warptile_mmqid = {{ {g.block_size}, {g.bm}, {g.bn}, 32, {g.wm}, {g.wn}, {g.wmiter}, {g.tm}, {g.tn}, 1, {g.warp_size} }};",
            f"            m_mmq_wg_denoms  = {{ {g.bm}, {g.bn}, 1 }};",
            "            m_align          = 32;",
        ])
    elif existing_m_q:
        lines.extend(existing_m_q)

    lines.append("        }")

    warptile_block = "\n".join(lines)
    if existing_matches:
        src, n_rep = existing_warptile_re.subn(lambda _m: warptile_block, src)
        _require_anchor(n_rep == 1, "Failed to update existing Intel non-coopmat tuning block in ggml-vulkan.cpp")
    else:
        anchor = "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support) {"
        src = _replace_exact(src, anchor, warptile_block + "\n\n" + anchor, 1, "Intel coopmat tuning anchor in ggml-vulkan.cpp")

    if (mm_m_q4k is not None and mm_m_q4k[0].bk == 64) or (mm_s_q4k is not None and mm_s_q4k[0].bk == 64):
        # Clamp BK=64 -> 32 for non-bk64-safe LUT quants (block_k constraints) and keep align=64 for BK=64 quants.
        intel_bk64_guard = (
            "            if (device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled &&\n"
            "                tc.warptile.size() > 3 && tc.warptile[3] == 64) {"
        )
        if intel_bk64_guard in src:
            _require_anchor(
                src.count(intel_bk64_guard) == 1 and "ggml_vk_agx_bk64_safe(key.type_a)" in src,
                "Existing Intel BK=64 guard missing or duplicated",
            )
        else:
            old_hk_clamp = None
            for cand_clamp in (
                "            if (device->coopmat_support && ggml_vk_is_apple_agx_tuned(device->driver_id) &&\n"
                "                tc.warptile.size() > 3 && tc.warptile[3] == 64) {",
                "            if (device->coopmat_support && ggml_vk_is_honeykrisp(device->driver_id) &&\n"
                "                tc.warptile.size() > 3 && tc.warptile[3] == 64) {",
            ):
                if cand_clamp in src:
                    old_hk_clamp = cand_clamp
                    break
            _require_anchor(old_hk_clamp is not None, "Cannot locate create_mm_pipelines BK=64 clamp anchor in ggml-vulkan.cpp")
            new_hk_clamp = (
                "            if (device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled &&\n"
                "                tc.warptile.size() > 3 && tc.warptile[3] == 64) {\n"
                "                if (!ggml_vk_agx_bk64_safe(key.type_a)) {\n"
                "                    tc.warptile[3] = 32;\n"
                "                    tc.align = 32;\n"
                "                } else {\n"
                "                    tc.align = 64;\n"
                "                }\n"
                "            }\n"
                + str(old_hk_clamp)
            )
            src = _replace_exact(src, str(old_hk_clamp), new_hk_clamp, 1, "create_mm_pipelines BK=64 clamp anchor")

    quant_wins = [w[0] for k, w in winners.items() if k in ("mm_m_q4k", "mm_s_q4k")]
    roll_quant = any(g.k_loop_unroll == 0 for g in quant_wins) if quant_wins else False
    roll_f16 = (mm_m_f16[0].k_loop_unroll == 0) if mm_m_f16 is not None else roll_quant

    intel_roll_decl = (
        "    const bool intel_roll_scalar_k = device->vendor_id == VK_VENDOR_ID_INTEL && "
        "!device->coopmat_support && !device->integer_dot_product && !device->tunables.agx_tuning_disabled;"
    )
    if intel_roll_decl in src:
        _require_anchor(
            src.count(intel_roll_decl) == 1,
            "Expected single intel_roll_scalar_k decl in ggml-vulkan.cpp",
        )
        # Idempotently set ROLL_SCALAR_K for non-quant (f16) mul_mm spec (handles 1u->0u, 0u->1u, or combined `||` branch)
        f16_target_val = "1u;  // constantID=14: ROLL_SCALAR_K = true" if roll_f16 else "0u;  // constantID=14: ROLL_SCALAR_K = false"
        pat_f16_roll = re.compile(
            r"        \} else if \(intel_roll_scalar_k\) \{\n"
            r"            if \(spec\.size\(\) <= 14\) spec\.resize\(15, 0u\);\n"
            r"            spec\[14\] = [01]u;  // constantID=14: ROLL_SCALAR_K = (?:true|false)\n"
            r"        \}"
        )
        old_f16_roll_or = "        } else if (intel_roll_scalar_k ||\n"
        if pat_f16_roll.search(src):
            new_f16_roll = (
                "        } else if (intel_roll_scalar_k) {\n"
                "            if (spec.size() <= 14) spec.resize(15, 0u);\n"
                f"            spec[14] = {f16_target_val}\n"
                "        }"
            )
            src = _subn_exact(pat_f16_roll, lambda _m: new_f16_roll, src, 1, "ggml_vk_mul_mm_spec ROLL_SCALAR_K in ggml-vulkan.cpp")
        elif old_f16_roll_or in src:
            new_f16_roll_or = (
                "        } else if (intel_roll_scalar_k) {\n"
                "            if (spec.size() <= 14) spec.resize(15, 0u);\n"
                f"            spec[14] = {f16_target_val}\n"
                "        } else if (\n"
            )
            src = _replace_exact(src, old_f16_roll_or, new_f16_roll_or, 1, "ggml_vk_mul_mm_spec ROLL_SCALAR_K in ggml-vulkan.cpp")
        else:
            _require_anchor(False, "Existing intel_roll_scalar_k decl missing ROLL_SCALAR_K spec wiring in ggml-vulkan.cpp")

        # Idempotently set ROLL_SCALAR_K for quant mul_mm spec (supports toggling 1u <-> 0u across repeated exports)
        q_cap_with = "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp, intel_roll_scalar_k, mm_wide_p16]"
        q_cap_without = "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp, mm_wide_p16]"
        if roll_quant:
            if q_cap_without in src:
                src = _replace_exact(src, q_cap_without, q_cap_with, 1, "ggml_vk_mul_mm_spec_quant capture in ggml-vulkan.cpp")
        else:
            if q_cap_with in src:
                src = _replace_exact(src, q_cap_with, q_cap_without, 1, "ggml_vk_mul_mm_spec_quant capture in ggml-vulkan.cpp")
        pat_q_roll = re.compile(
            r"            spec\.push_back\((?:intel_roll_scalar_k \? 1u : 0u|0u|1u)\);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K(?: = (?:true|false))?"
        )
        new_q_roll = (
            "            spec.push_back(intel_roll_scalar_k ? 1u : 0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K"
            if roll_quant
            else "            spec.push_back(0u);  // constantID=14: APPLY_SLM_A_RESHAPE / ROLL_SCALAR_K = false"
        )
        if pat_q_roll.search(src):
            src = _subn_exact(pat_q_roll, lambda _m: new_q_roll, src, 1, "ggml_vk_mul_mm_spec_quant ROLL_SCALAR_K in ggml-vulkan.cpp")
        else:
            _require_anchor(False, "Existing intel_roll_scalar_k decl missing quant ROLL_SCALAR_K spec line in ggml-vulkan.cpp")
    elif roll_f16 or roll_quant:
        f16_val = "1u;  // constantID=14: ROLL_SCALAR_K = true" if roll_f16 else "0u;  // constantID=14: ROLL_SCALAR_K = false"
        q_val = "1u;  // constantID=14: ROLL_SCALAR_K = true" if roll_quant else "0u;  // constantID=14: ROLL_SCALAR_K = false"
        old_spec = (
            "    auto const &ggml_vk_mul_mm_spec = [&device, agx_pad0_sp](std::vector<uint32_t> spec, bool aligned) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=12: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=13: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n"
            "            spec.push_back(0u);\n"
            "            spec.push_back(0u);\n"
            "        }\n"
            "        return spec;\n"
            "    };\n"
            "\n"
            "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp](std::vector<uint32_t> spec, bool aligned, uint32_t type) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        spec.push_back(type);               // constantID=12: MmTypeA\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=13: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=14: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n"
            "            spec.push_back(0u);\n"
            "            spec.push_back(0u);\n"
            "        }\n"
            "        return spec;\n"
            "    };"
        )
        new_spec = (
            f"{intel_roll_decl}\n\n"
            "    auto const &ggml_vk_mul_mm_spec = [&device, agx_pad0_sp, intel_roll_scalar_k](std::vector<uint32_t> spec, bool aligned) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=12: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=13: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n"
            "            spec.push_back(0u);\n"
            "            spec.push_back(0u);\n"
            "        } else if (intel_roll_scalar_k) {\n"
            "            if (spec.size() <= 14) spec.resize(15, 0u);\n"
            f"            spec[14] = {f16_val}\n"
            "        }\n"
            "        return spec;\n"
            "    };\n"
            "\n"
            "    auto const &ggml_vk_mul_mm_spec_quant = [&device, agx_pad0_sp, intel_roll_scalar_k](std::vector<uint32_t> spec, bool aligned, uint32_t type) {\n"
            "        spec.push_back(aligned ? 1u : 0u);  // constantID=11: ALIGNED\n"
            "        spec.push_back(type);               // constantID=12: MmTypeA\n"
            "        if (device->vendor_id == VK_VENDOR_ID_INTEL && device->coopmat_support &&\n"
            "            device->driver_id == vk::DriverId::eIntelProprietaryWindows) {\n"
            "            spec.push_back(0u);  // constantID=13: SHMEM_STRIDE_PAD = 0\n"
            "            spec.push_back(1u);  // constantID=14: APPLY_SLM_A_RESHAPE = true\n"
            "        } else if (agx_pad0_sp) {\n"
            "            spec.push_back(0u);\n"
            "            spec.push_back(0u);\n"
            "        } else if (intel_roll_scalar_k) {\n"
            "            if (spec.size() <= 14) spec.resize(15, 0u);\n"
            f"            spec[14] = {q_val}\n"
            "        }\n"
            "        return spec;\n"
            "    };"
        )
        src = _replace_exact(src, old_spec, new_spec, 1, "ggml_vk_mul_mm_spec anchors in ggml-vulkan.cpp")

    return src


def _subn_exact(
    pattern: re.Pattern[str],
    repl: Any,
    src: str,
    expected_count: int,
    label: str,
) -> str:
    out, actual = pattern.subn(repl, src)
    if actual != expected_count:
        raise RuntimeError(f"Expected {expected_count} regex match(es) for {label}, found {actual}")
    return out


_INTEL_Q4K_SHADER_GUARD = "(defined(MULMAT_QUANT) || defined(DATA_A_Q4_K))"


def _extract_intel_mut_group(
    ordered: Sequence[Tuple[KernelGenome, float, float, str]],
) -> Tuple[Optional[Any], Optional[Any], bool, Optional[int]]:
    swz_a = next((w[0].swizzle_a for w in ordered if swizzle_is_active(w[0].swizzle_a)), None)
    swz_b = next((w[0].swizzle_b for w in ordered if swizzle_is_active(w[0].swizzle_b)), None)
    needs_roll_b_load = any(w[0].load_unroll == 0 for w in ordered)
    pad_vals = [w[0].shmem_pad for w in ordered if w[0].shmem_pad != 1]
    target_pad = pad_vals[0] if pad_vals else None
    return swz_a, swz_b, needs_roll_b_load, target_pad


def _select_intel_shader_mutations(
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> Tuple[
    Tuple[Optional[Any], Optional[Any], bool, Optional[int]],
    Tuple[Optional[Any], Optional[Any], bool, Optional[int]],
]:
    q4k_ordered = [winners[k] for k in ("mm_m_q4k", "mm_s_q4k") if k in winners]
    f16_ordered = [winners["mm_m_f16"]] if "mm_m_f16" in winners else []
    return _extract_intel_mut_group(q4k_ordered), _extract_intel_mut_group(f16_ordered)


def _patch_mul_mm_funcs_intel(
    funcs_src: str,
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> str:
    (q4k_swz_a, q4k_swz_b, _, _), (f16_swz_a, f16_swz_b, _, _) = _select_intel_shader_mutations(winners)
    src = funcs_src

    if q4k_swz_a is not None or f16_swz_a is not None:
        old_fn = (
            "uint a_shmem_index(uint m, uint k_pair) {\n"
            "    if (APPLY_SLM_A_RESHAPE) {\n"
            "        const uint tile_width = TK / 2;\n"
            "        return (k_pair / tile_width) * BM * tile_width\n"
            "             + m * tile_width\n"
            "             + k_pair % tile_width;\n"
            "    }\n"
            "    return m * SHMEM_STRIDE + k_pair;\n"
            "}"
        )
        fn_lines = ["uint a_shmem_index(uint m, uint k_pair) {"]
        first_branch = True
        if swizzle_is_active(q4k_swz_a):
            fn_lines.extend([
                f"#if !defined(COOPMAT) && {_INTEL_Q4K_SHADER_GUARD}",
                f"    const uint skp = {q4k_swz_a.to_glsl_col_expr('m', 'k_pair')};",
                "    return m * SHMEM_STRIDE + skp;",
            ])
            first_branch = False
        if swizzle_is_active(f16_swz_a):
            directive = "#if" if first_branch else "#elif"
            fn_lines.extend([
                f"{directive} !defined(COOPMAT) && defined(DATA_A_F16)",
                f"    const uint skp = {f16_swz_a.to_glsl_col_expr('m', 'k_pair')};",
                "    return m * SHMEM_STRIDE + skp;",
            ])
        fn_lines.extend([
            "#else",
            "    if (APPLY_SLM_A_RESHAPE) {",
            "        const uint tile_width = TK / 2;",
            "        return (k_pair / tile_width) * BM * tile_width",
            "             + m * tile_width",
            "             + k_pair % tile_width;",
            "    }",
            "    return m * SHMEM_STRIDE + k_pair;",
            "#endif",
            "}",
        ])
        src = _replace_exact(src, old_fn, "\n".join(fn_lines), 1, "a_shmem_index in mul_mm_funcs.glsl")

    if q4k_swz_b is not None or f16_swz_b is not None:
        old_sb = (
            "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
            "#ifdef COOPMAT_B_ROW_MAJOR\n"
            "    const uint k = k_pair * 2;\n"
            "    buf_b_rm[k * B_RM_STRIDE + n] = value.x;\n"
            "    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;\n"
            "#else\n"
            "    buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
            "#endif\n"
            "}"
        )
        sb_lines = [
            "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {",
            "#ifdef COOPMAT_B_ROW_MAJOR",
            "    const uint k = k_pair * 2;",
            "    buf_b_rm[k * B_RM_STRIDE + n] = value.x;",
            "    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;",
        ]
        if swizzle_is_active(q4k_swz_b):
            sb_lines.extend([
                f"#elif !defined(COOPMAT) && {_INTEL_Q4K_SHADER_GUARD}",
                f"    buf_b[n * SHMEM_STRIDE + {q4k_swz_b.to_glsl_col_expr('n', 'k_pair')}] = value;",
            ])
        if swizzle_is_active(f16_swz_b):
            sb_lines.extend([
                "#elif !defined(COOPMAT) && defined(DATA_A_F16)",
                f"    buf_b[n * SHMEM_STRIDE + {f16_swz_b.to_glsl_col_expr('n', 'k_pair')}] = value;",
            ])
        sb_lines.extend([
            "#else",
            "    buf_b[n * SHMEM_STRIDE + k_pair] = value;",
            "#endif",
            "}",
        ])
        src = _replace_exact(src, old_sb, "\n".join(sb_lines), 1, "store_b in mul_mm_funcs.glsl")

    return src


def _patch_mul_mm_comp_intel(
    mm_src: str,
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> str:
    needs_roll = any(w[0].k_loop_unroll == 0 for w in winners.values())
    (q4k_swz_a, q4k_swz_b, q4k_roll_b_load, q4k_pad), (f16_swz_a, f16_swz_b, f16_roll_b_load, f16_pad) = (
        _select_intel_shader_mutations(winners)
    )

    src = mm_src
    roll_decl = "layout(constant_id = 14) const bool ROLL_SCALAR_K = false;"
    if needs_roll:
        if roll_decl in src:
            _require_anchor("if (ROLL_SCALAR_K) {" in src, "ROLL_SCALAR_K decl present without scalar branch in mul_mm.comp")
        else:
            old_decls = (
                "#else\n"
                "const uint SHMEM_STRIDE_PAD = 1;\n"
                "const bool APPLY_SLM_A_RESHAPE = false;\n"
                "#endif"
            )
            new_decls = (
                "#else\n"
                "const uint SHMEM_STRIDE_PAD = 1;\n"
                "const bool APPLY_SLM_A_RESHAPE = false;\n"
                "layout(constant_id = 14) const bool ROLL_SCALAR_K = false;\n"
                "#endif"
            )
            src = _replace_exact(src, old_decls, new_decls, 1, "scalar decls in mul_mm.comp")

            old_loop = (
                "        [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {\n"
                "            // Load from shared into cache\n"
                "            [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n"
                "                [[unroll]] for (uint j = 0; j < TM; j++) {\n"
                "                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
                "                    cache_a[wsir * TM + j].xy = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i    ];\n"
                "                    cache_a[wsir * TM + j].zw = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + 2 * i + 1];\n"
                "                #else\n"
                "                    cache_a[wsir * TM + j] = buf_a[(warp_r * WM + wsir * WSUBM + tiwr * TM + j) * SHMEM_STRIDE + i];\n"
                "                #endif\n"
                "                }\n"
                "            }\n"
                "\n"
                "            [[unroll]] for (uint wsic = 0; wsic < WNITER; wsic++) {\n"
                "                [[unroll]] for (uint cc = 0; cc < TN; cc++) {\n"
                "                #if defined(DATA_A_F32) || defined(DATA_A_F16)\n"
                "                    cache_b.xy = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i    ];\n"
                "                    cache_b.zw = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + 2 * i + 1];\n"
                "                #else\n"
                "                    cache_b = buf_b[(warp_c * WN + wsic * WSUBN + tiwc * TN + cc) * SHMEM_STRIDE + i];\n"
                "                #endif\n"
                "\n"
                "                    [[unroll]] for (uint wsir = 0; wsir < WMITER; wsir++) {\n"
                "                        [[unroll]] for (uint cr = 0; cr < TM / 2; cr++) {\n"
                "                            // [WNITER][TN][WMITER][TM / 2] -> [wsic][cc][wsir][cr]\n"
                "                            const uint sums_idx = (wsic * TN + cc) * WMITER * (TM / 2) + wsir * (TM / 2) + cr;\n"
                "                            sums[sums_idx] = dot_product_v2(cache_a[wsir * TM + 2 * cr], cache_a[wsir * TM + 2 * cr + 1], cache_b, sums[sums_idx]);\n"
                "                        }\n"
                "                    }\n"
                "                }\n"
                "            }\n"
                "\n"
                "        }"
            )
            body_lines = "\n".join(old_loop.splitlines()[1:-1])
            new_loop = (
                "        if (ROLL_SCALAR_K) {\n"
                "            [[dont_unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {\n"
                f"{body_lines}\n"
                "            }\n"
                "        } else {\n"
                "            [[unroll]] for (uint i = 0; i < BK / BK_STEP; i++) {\n"
                f"{body_lines}\n"
                "            }\n"
                "        }"
            )
            _require_anchor(old_loop in src, "Cannot locate scalar inner K loop in mul_mm.comp")
            src = src.replace(old_loop, new_loop, 1)

    has_q4k_pad = q4k_pad is not None and q4k_pad != 1
    has_f16_pad = f16_pad is not None and f16_pad != 1
    pat_scalar_pad = re.compile(
        r"#else\n"
        r"(?:#if [^\n]+\nconst uint SHMEM_STRIDE_PAD = \d+u?;\n"
        r"(?:#elif [^\n]+\nconst uint SHMEM_STRIDE_PAD = \d+u?;\n)?"
        r"#else\nconst uint SHMEM_STRIDE_PAD = 1u?;\n#endif\n"
        r"|const uint SHMEM_STRIDE_PAD = \d+u?;\n)"
        r"const bool APPLY_SLM_A_RESHAPE = false;"
    )
    if has_q4k_pad or has_f16_pad:
        pad_lines = ["#else"]
        first_p = True
        if has_q4k_pad:
            pad_lines.extend([
                f"#if {_INTEL_Q4K_SHADER_GUARD}",
                f"const uint SHMEM_STRIDE_PAD = {int(q4k_pad)}u;",
            ])
            first_p = False
        if has_f16_pad:
            directive = "#if" if first_p else "#elif"
            pad_lines.extend([
                f"{directive} defined(DATA_A_F16)",
                f"const uint SHMEM_STRIDE_PAD = {int(f16_pad)}u;",
            ])
        pad_lines.extend([
            "#else",
            "const uint SHMEM_STRIDE_PAD = 1;",
            "#endif",
            "const bool APPLY_SLM_A_RESHAPE = false;",
        ])
        src = _subn_exact(pat_scalar_pad, lambda _m: "\n".join(pad_lines), src, 1, "scalar SHMEM_STRIDE_PAD in mul_mm.comp")
    elif pat_scalar_pad.search(src):
        default_pad_block = "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;"
        src = _subn_exact(pat_scalar_pad, lambda _m: default_pad_block, src, 1, "scalar SHMEM_STRIDE_PAD reset in mul_mm.comp")

    if swizzle_is_active(f16_swz_b):
        b_row = "(warp_c * WN + wsic * WSUBN + tiwc * TN + cc)"
        col_b_0 = f16_swz_b.to_glsl_col_expr(b_row, "(2u * i)")
        col_b_1 = f16_swz_b.to_glsl_col_expr(b_row, "(2u * i + 1u)")
        pat_sc_b_fp = re.compile(
            r"^([ \t]*)#if defined\(DATA_A_F32\) \|\| defined\(DATA_A_F16\)\n"
            r"([ \t]*)cache_b\.xy = buf_b\[\(warp_c \* WN \+ wsic \* WSUBN \+ tiwc \* TN \+ cc\) \* SHMEM_STRIDE \+ 2 \* i\s*\];\n"
            r"\2cache_b\.zw = buf_b\[\(warp_c \* WN \+ wsic \* WSUBN \+ tiwc \* TN \+ cc\) \* SHMEM_STRIDE \+ 2 \* i \+ 1\];",
            re.MULTILINE,
        )
        src = _subn_exact(
            pat_sc_b_fp,
            lambda m: (
                f"{m.group(1)}#if defined(DATA_A_F32)\n"
                f"{m.group(2)}cache_b.xy = buf_b[{b_row} * SHMEM_STRIDE + 2 * i    ];\n"
                f"{m.group(2)}cache_b.zw = buf_b[{b_row} * SHMEM_STRIDE + 2 * i + 1];\n"
                f"{m.group(1)}#elif defined(DATA_A_F16)\n"
                f"{m.group(2)}cache_b.xy = buf_b[{b_row} * SHMEM_STRIDE + {col_b_0}];\n"
                f"{m.group(2)}cache_b.zw = buf_b[{b_row} * SHMEM_STRIDE + {col_b_1}];"
            ),
            src,
            2,
            "scalar F16 cache_b load (both ROLL_SCALAR_K branches) in mul_mm.comp",
        )

    if swizzle_is_active(q4k_swz_b):
        b_row = "(warp_c * WN + wsic * WSUBN + tiwc * TN + cc)"
        col_expr = q4k_swz_b.to_glsl_col_expr(b_row, "i")
        pat_sc_b = re.compile(
            r"^([ \t]*)#else\n"
            r"([ \t]*)cache_b = buf_b\[\(warp_c \* WN \+ wsic \* WSUBN \+ tiwc \* TN \+ cc\) \* SHMEM_STRIDE \+ i\];\n"
            r"\1#endif",
            re.MULTILINE,
        )
        src = _subn_exact(
            pat_sc_b,
            lambda m: (
                f"{m.group(1)}#elif {_INTEL_Q4K_SHADER_GUARD}\n"
                f"{m.group(2)}cache_b = buf_b[{b_row} * SHMEM_STRIDE + {col_expr}];\n"
                f"{m.group(1)}#else\n"
                f"{m.group(2)}cache_b = buf_b[{b_row} * SHMEM_STRIDE + i];\n"
                f"{m.group(1)}#endif"
            ),
            src,
            2,
            "scalar quant cache_b load (both ROLL_SCALAR_K branches) in mul_mm.comp",
        )

    if swizzle_is_active(f16_swz_a):
        a_row = "(warp_r * WM + wsir * WSUBM + tiwr * TM + j)"
        col_a_0 = f16_swz_a.to_glsl_col_expr(a_row, "(2u * i)")
        col_a_1 = f16_swz_a.to_glsl_col_expr(a_row, "(2u * i + 1u)")
        pat_sc_a_fp = re.compile(
            r"^([ \t]*)#if defined\(DATA_A_F32\) \|\| defined\(DATA_A_F16\)\n"
            r"([ \t]*)cache_a\[wsir \* TM \+ j\]\.xy = buf_a\[\(warp_r \* WM \+ wsir \* WSUBM \+ tiwr \* TM \+ j\) \* SHMEM_STRIDE \+ 2 \* i\s*\];\n"
            r"\2cache_a\[wsir \* TM \+ j\]\.zw = buf_a\[\(warp_r \* WM \+ wsir \* WSUBM \+ tiwr \* TM \+ j\) \* SHMEM_STRIDE \+ 2 \* i \+ 1\];",
            re.MULTILINE,
        )
        src = _subn_exact(
            pat_sc_a_fp,
            lambda m: (
                f"{m.group(1)}#if defined(DATA_A_F32)\n"
                f"{m.group(2)}cache_a[wsir * TM + j].xy = buf_a[{a_row} * SHMEM_STRIDE + 2 * i    ];\n"
                f"{m.group(2)}cache_a[wsir * TM + j].zw = buf_a[{a_row} * SHMEM_STRIDE + 2 * i + 1];\n"
                f"{m.group(1)}#elif defined(DATA_A_F16)\n"
                f"{m.group(2)}cache_a[wsir * TM + j].xy = buf_a[{a_row} * SHMEM_STRIDE + {col_a_0}];\n"
                f"{m.group(2)}cache_a[wsir * TM + j].zw = buf_a[{a_row} * SHMEM_STRIDE + {col_a_1}];"
            ),
            src,
            2,
            "scalar F16 cache_a load (both ROLL_SCALAR_K branches) in mul_mm.comp",
        )

    if swizzle_is_active(q4k_swz_a):
        a_row = "(warp_r * WM + wsir * WSUBM + tiwr * TM + j)"
        col_expr = q4k_swz_a.to_glsl_col_expr(a_row, "i")
        pat_sc_a = re.compile(
            r"^([ \t]*)#else\n"
            r"([ \t]*)cache_a\[wsir \* TM \+ j\] = buf_a\[\(warp_r \* WM \+ wsir \* WSUBM \+ tiwr \* TM \+ j\) \* SHMEM_STRIDE \+ i\];\n"
            r"\1#endif",
            re.MULTILINE,
        )
        src = _subn_exact(
            pat_sc_a,
            lambda m: (
                f"{m.group(1)}#elif {_INTEL_Q4K_SHADER_GUARD}\n"
                f"{m.group(2)}cache_a[wsir * TM + j] = buf_a[{a_row} * SHMEM_STRIDE + {col_expr}];\n"
                f"{m.group(1)}#else\n"
                f"{m.group(2)}cache_a[wsir * TM + j] = buf_a[{a_row} * SHMEM_STRIDE + i];\n"
                f"{m.group(1)}#endif"
            ),
            src,
            2,
            "scalar quant cache_a load (both ROLL_SCALAR_K branches) in mul_mm.comp",
        )

    if q4k_roll_b_load or f16_roll_b_load:
        if q4k_roll_b_load and f16_roll_b_load:
            roll_b_cond = f"!defined(COOPMAT) && ({_INTEL_Q4K_SHADER_GUARD} || defined(DATA_A_F16))"
        elif q4k_roll_b_load:
            roll_b_cond = f"!defined(COOPMAT) && {_INTEL_Q4K_SHADER_GUARD}"
        else:
            roll_b_cond = "!defined(COOPMAT) && defined(DATA_A_F16)"

        old_b_id = (
            "        if (gl_LocalInvocationID.x < required_work_items) {\n"
            "            [[unroll]] for (uint l = 0; l < BN; l += loadstride_b) {\n"
            "                if (loadc_b + l < _ne1) {"
        )
        new_b_id = (
            "        if (gl_LocalInvocationID.x < required_work_items) {\n"
            f"#if {roll_b_cond}\n"
            "            [[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b) {\n"
            "#else\n"
            "            [[unroll]] for (uint l = 0; l < BN; l += loadstride_b) {\n"
            "#endif\n"
            "                if (loadc_b + l < _ne1) {"
        )
        src = _replace_exact(src, old_b_id, new_b_id, 1, "load_b ID branch in mul_mm.comp")

        old_b_dense = (
            "#else\n"
            "        [[unroll]] for (uint l = 0; l < BN; l += loadstride_b) {\n"
            "            if (loadc_b + l < BN) {"
        )
        new_b_dense = (
            "#else\n"
            f"#if {roll_b_cond}\n"
            "        [[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b) {\n"
            "#else\n"
            "        [[unroll]] for (uint l = 0; l < BN; l += loadstride_b) {\n"
            "#endif\n"
            "            if (loadc_b + l < BN) {"
        )
        src = _replace_exact(src, old_b_dense, new_b_dense, 1, "load_b dense branch in mul_mm.comp")

    return src


def export_intel_gen9_patch(
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    out_patch: Path = DEFAULT_INTEL_PATCH_PATH,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Path:
    """Inspect hardware-verified Intel UHD Gen9 archive entries and emit a localized unified diff."""
    archive = ConstrainedMapElitesArchive.load(archive_path)
    winners = get_verified_intel_gen9_winners(
        archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
    )
    if not winners:
        raise RuntimeError(f"No verified Intel UHD Gen9 winners (>= {min_speedup_pct}% ABBA & > Random Search) in {archive_path}")

    diffs: List[str] = []

    cpp_rel = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    cpp_path = REPO_ROOT / cpp_rel
    old_cpp = cpp_path.read_text(encoding="utf-8")
    new_cpp = _patch_intel_ggml_vulkan_cpp(old_cpp, winners)
    cpp_diff = _unified_diff(cpp_rel, old_cpp, new_cpp)
    if cpp_diff:
        diffs.append(cpp_diff)

    mm_rel = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp"
    mm_path = REPO_ROOT / mm_rel
    old_mm = mm_path.read_text(encoding="utf-8")
    new_mm = _patch_mul_mm_comp_intel(old_mm, winners)
    mm_diff = _unified_diff(mm_rel, old_mm, new_mm)
    if mm_diff:
        diffs.append(mm_diff)

    funcs_rel = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl"
    funcs_path = REPO_ROOT / funcs_rel
    old_funcs = funcs_path.read_text(encoding="utf-8")
    new_funcs = _patch_mul_mm_funcs_intel(old_funcs, winners)
    funcs_diff = _unified_diff(funcs_rel, old_funcs, new_funcs)
    if funcs_diff:
        diffs.append(funcs_diff)

    full_patch = "".join(diffs)
    _ensure_ascii(full_patch, "exported Intel Gen9 patch")
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    out_patch.write_text(full_patch, encoding="utf-8")
    return out_patch


def _patch_amd_rdna2_ggml_vulkan_cpp(
    cpp_src: str,
    winners: Dict[str, Tuple[KernelGenome, float, float, str]],
) -> str:
    """Emit localized AMD RDNA2 (Van Gogh / RADV) overrides in ggml-vulkan.cpp."""
    src = cpp_src
    mm_m_q4k = winners.get("mm_m_q4k")
    mm_m_q8 = winners.get("mm_m_q8")
    mv_q4k = winners.get("mv_q4k_n1")
    mv_q40 = winners.get("mv_q40_n1")
    mv_q8 = winners.get("mv_q8_n1")

    # 1. AMD RDNA2 non-coopmat scalar mul_mm medium tile override (Q4_K / Q8_0)
    if mm_m_q4k is not None or mm_m_q8 is not None:
        mm_branches: List[str] = []
        for enum_str, pair in (("GGML_TYPE_Q4_K", mm_m_q4k), ("GGML_TYPE_Q8_0", mm_m_q8)):
            if pair is None:
                continue
            g, spd, _, _ = pair
            kw = "if" if not mm_branches else "} else if"
            mm_branches.append(
                f"                {kw} (type == {enum_str} && !device->tunables.agx_tuning_disabled &&\n"
                "                    device->vendor_id == VK_VENDOR_ID_AMD &&\n"
                "                    device->architecture == vk_device_architecture::AMD_RDNA2 &&\n"
                "                    !device->coopmat_support) {\n"
                f"                    const std::vector<uint32_t> wt_rdna2_m = {{ {g.block_size}u, {g.bm}u, {g.bn}u, {g.bk}u, {g.wm}u, {g.wn}u, {g.wmiter}u, {g.tm}u, {g.tn}u, 1u, {g.warp_size}u }};\n"
                "                    if (ggml_vk_matmul_shmem_support(device, wt_rdna2_m, false, type)) {\n"
                "                        tc_mmq_rdna2 = tc_mmq;\n"
                f"                        // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):\n"
                f"                        tc_mmq_rdna2[1] = {{ wt_rdna2_m, {{ {g.bm}u, {g.bn}u, 1u }}, {max(g.bk, 32)}u }};\n"
                "                        tc_q = &tc_mmq_rdna2;\n"
                "                    }"
            )
        rdna2_mm_block = (
            "            for (const auto type : non_lut_quant_types) {\n"
            "                const std::vector<vk_tile_config> * tc_q = &tc_mmq;\n"
            "                std::vector<vk_tile_config> tc_mmq_rdna2;\n"
            + "\n".join(mm_branches)
            + "\n                }\n"
            "                sg_create_quant({type, GGML_TYPE_F32, false, true},  *tc_q, \"matmul_quant_f32_f16acc\", SPV_DOT2_F16ACC(matmul_quant_f32), sizeof(vk_mat_mat_push_constants), 3);\n"
            "                sg_create_quant({type, GGML_TYPE_F32, false, false}, *tc_q, \"matmul_quant_f32\",        SPV_DOT2(matmul_quant_f32),        sizeof(vk_mat_mat_push_constants), 3);\n"
            "            }"
        )
        existing_rdna2_mm_re = re.compile(
            r"            for \(const auto type : non_lut_quant_types\) \{\n"
            r"                const std::vector<vk_tile_config> \* tc_q = &tc_mmq;\n"
            r"                std::vector<vk_tile_config> tc_mmq_rdna2;.*?"
            r"                sg_create_quant\(\{type, GGML_TYPE_F32, false, false\}, \*tc_q, \"matmul_quant_f32\",        SPV_DOT2\(matmul_quant_f32\),        sizeof\(vk_mat_mat_push_constants\), 3\);\n"
            r"            \}",
            re.DOTALL,
        )
        if existing_rdna2_mm_re.search(src):
            src, n_rep = existing_rdna2_mm_re.subn(lambda _m: rdna2_mm_block, src)
            _require_anchor(n_rep == 1, f"Expected 1 existing RDNA2 scalar mul_mm block, found {n_rep}")
        else:
            legacy_mm_anchor = (
                "            for (const auto type : non_lut_quant_types) {\n"
                "                sg_create_quant({type, GGML_TYPE_F32, false, true},  tc_mmq, \"matmul_quant_f32_f16acc\", SPV_DOT2_F16ACC(matmul_quant_f32), sizeof(vk_mat_mat_push_constants), 3);\n"
                "                sg_create_quant({type, GGML_TYPE_F32, false, false}, tc_mmq, \"matmul_quant_f32\",        SPV_DOT2(matmul_quant_f32),        sizeof(vk_mat_mat_push_constants), 3);\n"
                "            }"
            )
            src = _replace_exact(src, legacy_mm_anchor, rdna2_mm_block, 1, "sg_create_quant loop anchor in ggml-vulkan.cpp")

        # Update ROLL_SCALAR_K spec constant wiring for RDNA2 scalar quant types that rolled K
        roll_conds: List[str] = []
        for enum_str, pair in (("GGML_TYPE_Q4_K", mm_m_q4k), ("GGML_TYPE_Q8_0", mm_m_q8)):
            if pair is not None and pair[0].k_loop_unroll == 0:
                roll_conds.append(f"(type == (uint32_t){enum_str} && spec[3] == {pair[0].bk}u)")
        existing_roll_re = re.compile(
            r"        if \(device->vendor_id == VK_VENDOR_ID_AMD &&\n"
            r"            device->architecture == vk_device_architecture::AMD_RDNA2 &&\n"
            r"            !device->coopmat_support && !device->tunables.agx_tuning_disabled &&.*?\n"
            r"            spec\[14\] = 1u;  // constantID=14: RDNA2 ROLL_SCALAR_K\n"
            r"        \}\n",
            re.DOTALL,
        )
        if roll_conds:
            roll_block = (
                "        if (device->vendor_id == VK_VENDOR_ID_AMD &&\n"
                "            device->architecture == vk_device_architecture::AMD_RDNA2 &&\n"
                "            !device->coopmat_support && !device->tunables.agx_tuning_disabled &&\n"
                f"            spec.size() > 14 && ({' || '.join(roll_conds)})) {{\n"
                "            // Evolved by Sandrune-Evolve on AMD RDNA2: rolled scalar K-loop\n"
                "            spec[14] = 1u;  // constantID=14: RDNA2 ROLL_SCALAR_K\n"
                "        }\n"
            )
            if existing_roll_re.search(src):
                src, n_rep = existing_roll_re.subn(lambda _m: roll_block, src)
                _require_anchor(n_rep == 1, f"Expected 1 existing RDNA2 ROLL_SCALAR_K block, found {n_rep}")
            else:
                spec_anchor = "        spec.push_back(0u);                     // constantID=15: stream_k"
                src = _replace_exact(src, spec_anchor, roll_block + spec_anchor, 1, "ggml_vk_mul_mm_spec_quant stream_k anchor")
        elif existing_roll_re.search(src):
            src, n_rep = existing_roll_re.subn("", src)
            _require_anchor(n_rep == 1, f"Expected 1 existing RDNA2 ROLL_SCALAR_K block to remove, found {n_rep}")

    # 2. AMD RDNA2 mul_mat_vecq overrides (rows, block_size, MMVQ_K_UNROLL, dmmv_wg)
    mv_items = [
        ("GGML_TYPE_Q4_K", mv_q4k),
        ("GGML_TYPE_Q4_0", mv_q40),
        ("GGML_TYPE_Q8_0", mv_q8),
    ]
    mv_active = [(e, p) for e, p in mv_items if p is not None]
    if mv_active:
        def _build_pipe_branch(kw: str, enum_str: str, pair: Tuple[KernelGenome, float, float, str]) -> str:
            g, spd, _, _ = pair
            w_macro = "DMMV_WG_SIZE_SUBGROUP" if g.reduction == "subgroup_no_shmem" else "DMMV_WG_SIZE_LARGE"
            allow_hoist = 1 if g.use_hoist != 0 else 0
            needs_q8_hoist = (g.quant_type == "q8_0" and g.use_hoist == 1)
            needs_hoist_spec = (g.use_hoist == 0 and g.quant_type == "q4_K") or needs_q8_hoist
            sg_mult = max(1, g.block_size // max(1, g.warp_size)) if g.reduction == "subgroup_no_shmem" else 1
            b_lines = [
                f"                    {kw} (!device->tunables.agx_tuning_disabled &&",
                "                        device->vendor_id == VK_VENDOR_ID_AMD &&",
                "                        device->architecture == vk_device_architecture::AMD_RDNA2 &&",
                f"                        ((device->subgroup_size == {g.warp_size}u) || (device->subgroup_size_control && device->subgroup_min_size <= {g.warp_size}u && device->subgroup_max_size >= {g.warp_size}u)) &&",
                f"                        w == {w_macro} && i == 0 && shader.type == {enum_str}) {{",
                f"                        // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):",
                f"                        den_rows = {g.num_rows * sg_mult}u;",
                f"                        req_sg_int = {g.warp_size}u;",
                f"                        mmvq_spec = {{ {g.block_size}u, {g.num_rows}u, i + 1, {g.k_unroll}u }};",
            ]
            if needs_hoist_spec:
                b_lines.append(f"                        mmvq_spec.push_back({allow_hoist}u);")
                if needs_q8_hoist:
                    b_lines.append("                        mmvq_spec.push_back(1u);")
            return "\n".join(b_lines)

        wg_branches: List[str] = []
        for enum_str, pair in mv_active:
            g, spd, _, _ = pair
            w_macro = "DMMV_WG_SIZE_SUBGROUP" if g.reduction == "subgroup_no_shmem" else "DMMV_WG_SIZE_LARGE"
            wg_branches.append(
                "        if (!ctx->device->tunables.agx_tuning_disabled &&\n"
                "            ctx->device->vendor_id == VK_VENDOR_ID_AMD &&\n"
                "            ctx->device->architecture == vk_device_architecture::AMD_RDNA2 &&\n"
                f"            ((ctx->device->subgroup_size == {g.warp_size}u) || (ctx->device->subgroup_size_control && ctx->device->subgroup_min_size <= {g.warp_size}u && ctx->device->subgroup_max_size >= {g.warp_size}u)) &&\n"
                f"            a_type == {enum_str} && num_cols == 1u &&\n"
                "            m <= 8192u && k >= 1024u) {\n"
                f"            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):\n"
                f"            dmmv_wg = {w_macro};\n"
                "        }"
            )

        create_anchor_modern = (
            "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
            "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
            "                                            sizeof(vk_mat_vec_push_constants), {den_rows, 1, 1}, mmvq_spec,\n"
            "                                            1, true, use_subgroups, req_sg_int);"
        )
        pipe_branch_body = (
            r" \(!device->tunables.agx_tuning_disabled &&\n"
            r"                        device->vendor_id == VK_VENDOR_ID_AMD &&\n"
            r"                        device->architecture == vk_device_architecture::AMD_RDNA2 &&\n"
            r"                        \(\(device->subgroup_size == \d+u\) \|\| \(device->subgroup_size_control && device->subgroup_min_size <= \d+u && device->subgroup_max_size >= \d+u\)\) &&\n"
            r"                        w == DMMV_WG_SIZE_(?:LARGE|SUBGROUP) && i == 0 && shader\.type == GGML_TYPE_[A-Z0-9_]+\) \{\n"
            r"                        // Evolved by Sandrune-Evolve on AMD RDNA2[^\n]*\n"
            r"                        den_rows = \d+u;\n"
            r"                        req_sg_int = \d+u;\n"
            r"                        mmvq_spec = \{[^}\n]+\};(?:\n                        mmvq_spec\.push_back\([^)]+\);)*\n"
        )
        existing_rdna2_pipe_re = re.compile(
            r"                    if"
            + pipe_branch_body
            + r"(?:                    \} else if"
            + pipe_branch_body
            + r")*                    \}\n"
            + re.escape(create_anchor_modern),
        )
        create_anchor_legacy = (
            "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
            "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
            "                                            sizeof(vk_mat_vec_push_constants), {rows, 1, 1}, {wg_size_subgroup_int, rows, i+1},\n"
            "                                            1, true, use_subgroups, subgroup_size_int);"
        )
        remaining_mv: List[Tuple[str, Tuple[KernelGenome, float, float, str]]] = []
        rdna2_blk_re = re.compile(
            r"(?P<blk>                    if \(rdna2_mmvq_n1\) \{\n.*?\n                    \})(?: else if \(rdna2_mmvq_sg_n1\) \{|\n)",
            re.DOTALL,
        )
        rdna2_blk_m = rdna2_blk_re.search(src)
        rdna2_blk = rdna2_blk_m.group("blk") if rdna2_blk_m is not None else None
        for enum_str, pair in mv_active:
            g, spd, _, _ = pair
            handled_inline = False
            if rdna2_blk is not None and g.reduction != "subgroup_no_shmem":
                allow_hoist = 1 if g.use_hoist != 0 else 0
                needs_q8_hoist = (g.quant_type == "q8_0" and g.use_hoist == 1)
                needs_hoist_spec = (g.use_hoist == 0 and g.quant_type == "q4_K") or needs_q8_hoist
                new_body = [
                    f"                            // Evolved by Sandrune-Evolve on AMD RDNA2 (ABBA +{spd:.2f}%):",
                    f"                            den_rows = {g.num_rows}u;",
                    f"                            req_sg_int = {g.warp_size}u;",
                    f"                            mmvq_spec = {{ {g.block_size}u, {g.num_rows}u, i + 1, {g.k_unroll}u }};",
                ]
                if needs_hoist_spec:
                    new_body.append(f"                            mmvq_spec.push_back({allow_hoist}u);")
                    if needs_q8_hoist:
                        new_body.append("                            mmvq_spec.push_back(1u);")
                new_body_str = "\n".join(new_body) + "\n"
                body_pat = (
                    r"(?P<orig_body>"
                    r"(?:                            //[^\n]*\n)*"
                    r"(?:                            mmvq_reduc = [^;\n]+;\n"
                    r"                            shader\.spv_size = [^;\n]+;\n"
                    r"                            shader\.spv_data = [^;\n]+;\n)?"
                    r"                            den_rows = [^;\n]+;\n"
                    r"                            req_sg_int = [^;\n]+;\n"
                    r"                            mmvq_spec = [^;\n]+;(?:\n                            mmvq_spec\.push_back\([^)]+\);)*\n"
                    r")"
                )
                exact_br_re = re.compile(
                    r"(?P<head>                        (?:if|\} else if) \(shader\.type == "
                    + re.escape(enum_str)
                    + r"\) \{\n)"
                    + body_pat,
                )
                if exact_br_re.search(rdna2_blk):
                    rdna2_blk, n_sub = exact_br_re.subn(
                        lambda m, nb=new_body_str: m.group("head") + nb,
                        rdna2_blk,
                        count=1,
                    )
                    handled_inline = (n_sub == 1)
                elif enum_str == "GGML_TYPE_Q4_0":
                    # Split combined Q4_0 || IQ4_NL branch so IQ4_NL retains its untouched baseline settings.
                    shared_q40_re = re.compile(
                        r"(?P<kw>                        (?:if|\} else if)) \(shader\.type == GGML_TYPE_Q4_0 \|\| shader\.type == GGML_TYPE_IQ4_NL\) \{\n"
                        + body_pat,
                    )
                    if shared_q40_re.search(rdna2_blk):
                        rdna2_blk, n_sub = shared_q40_re.subn(
                            lambda m, nb=new_body_str: (
                                f"{m.group('kw')} (shader.type == GGML_TYPE_Q4_0) {{\n"
                                f"{nb}"
                                "                        } else if (shader.type == GGML_TYPE_IQ4_NL) {\n"
                                f"{m.group('orig_body')}"
                            ),
                            rdna2_blk,
                            count=1,
                        )
                        handled_inline = (n_sub == 1)
            if not handled_inline:
                remaining_mv.append((enum_str, pair))
        if rdna2_blk_m is not None and rdna2_blk is not None and rdna2_blk != rdna2_blk_m.group("blk"):
            src = src[:rdna2_blk_m.start("blk")] + rdna2_blk + src[rdna2_blk_m.end("blk"):]

        if remaining_mv:
            rem_branches: List[str] = []
            for enum_str, pair in remaining_mv:
                kw = "if" if not rem_branches else "} else if"
                rem_branches.append(_build_pipe_branch(kw, enum_str, pair))
            pipe_replacement = "\n".join(rem_branches) + "\n                    }\n" + create_anchor_modern
            if existing_rdna2_pipe_re.search(src):
                src, n_rep = existing_rdna2_pipe_re.subn(lambda _m: pipe_replacement, src)
                _require_anchor(n_rep == 1, f"Expected 1 existing RDNA2 q8_1 pipeline block, found {n_rep}")
            elif create_anchor_modern in src:
                src = _replace_exact(
                    src,
                    create_anchor_modern,
                    pipe_replacement,
                    1,
                    "RDNA2 q8_1 pipeline create anchor",
                )
            else:
                rep = (
                    "                    uint32_t den_rows = rows;\n"
                    "                    uint32_t req_sg_int = subgroup_size_int;\n"
                    "                    std::vector<uint32_t> mmvq_spec = { wg_size_subgroup_int, rows, i + 1 };\n"
                    + "\n".join(rem_branches)
                    + "\n                    }\n"
                    "                    ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][i],\n"
                    "                                            shader.name, shader.spv_size, shader.spv_data, \"main\", mul_mat_vec_num_bindings,\n"
                    "                                            sizeof(vk_mat_vec_push_constants), {den_rows, 1, 1}, mmvq_spec,\n"
                    "                                            1, true, use_subgroups, req_sg_int);"
                )
                src = _replace_exact(src, create_anchor_legacy, rep, 1, "RDNA2 q8_1 legacy pipeline create anchor")
        elif existing_rdna2_pipe_re.search(src):
            src, n_rep = existing_rdna2_pipe_re.subn(lambda _m: create_anchor_modern, src)
            _require_anchor(n_rep == 1, f"Expected 1 stale RDNA2 q8_1 pipeline block to remove, found {n_rep}")

        ret_anchor = "        return ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[dmmv_wg][a_type][num_cols-1];"
        single_rdna2_wg_block = (
            r"        if \(!ctx->device->tunables.agx_tuning_disabled &&\n"
            r"            ctx->device->vendor_id == VK_VENDOR_ID_AMD &&\n"
            r"            ctx->device->architecture == vk_device_architecture::AMD_RDNA2 &&\n"
            r"            \(\(ctx->device->subgroup_size == \d+u\) \|\| \(ctx->device->subgroup_size_control && ctx->device->subgroup_min_size <= \d+u && ctx->device->subgroup_max_size >= \d+u\)\) &&\n"
            r"            a_type == GGML_TYPE_[A-Z0-9_]+ && num_cols == 1u &&\n"
            r"            m <= 8192u && k >= 1024u\) \{\n"
            r"            // Evolved by Sandrune-Evolve on AMD RDNA2[^\n]*\n"
            r"            dmmv_wg = DMMV_WG_SIZE_(?:LARGE|SUBGROUP);\n"
            r"        \}\n"
        )
        existing_rdna2_wg_re = re.compile(
            f"(?:{single_rdna2_wg_block})+" + re.escape(ret_anchor),
        )
        wg_replacement = "\n".join(wg_branches) + "\n" + ret_anchor
        if existing_rdna2_wg_re.search(src):
            src, n_rep = existing_rdna2_wg_re.subn(lambda _m: wg_replacement, src)
            _require_anchor(n_rep == 1, f"Expected 1 existing RDNA2 dmmv_wg block, found {n_rep}")
        else:
            src = _replace_exact(src, ret_anchor, wg_replacement, 1, "RDNA2 dmmv_wg return anchor")

    return src


def export_amd_rdna2_patch(
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    out_patch: Path = DEFAULT_AMD_RDNA2_PATCH_PATH,
    min_speedup_pct: float = 5.0,
    *,
    require_hardware: bool = False,
) -> Path:
    """Inspect hardware-verified AMD RDNA2 archive entries and emit a localized unified diff."""
    archive = ConstrainedMapElitesArchive.load(archive_path)
    winners = get_verified_amd_rdna2_winners(
        archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware,
    )
    if not winners:
        raise RuntimeError(
            f"No verified AMD RDNA2 winners (>= {min_speedup_pct}% ABBA speedup & parity OK & > Random Search) in {archive_path}"
        )

    diffs: List[str] = []

    cpp_rel = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    cpp_path = REPO_ROOT / cpp_rel
    old_cpp = cpp_path.read_text(encoding="utf-8")
    new_cpp = _patch_amd_rdna2_ggml_vulkan_cpp(old_cpp, winners)
    cpp_diff = _unified_diff(cpp_rel, old_cpp, new_cpp)
    if cpp_diff:
        diffs.append(cpp_diff)

    mv_winners = {k: v for k, v in winners.items() if k.startswith("mv_")}
    if mv_winners:
        mv_rel = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp"
        mv_path = REPO_ROOT / mv_rel
        old_mv = mv_path.read_text(encoding="utf-8")
        new_mv = _patch_mul_mat_vecq_comp(old_mv, mv_winners)
        mv_diff = _unified_diff(mv_rel, old_mv, new_mv)
        if mv_diff:
            diffs.append(mv_diff)

    full_patch = "".join(diffs)
    _ensure_ascii(full_patch, "exported AMD RDNA2 patch")
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    out_patch.write_text(full_patch, encoding="utf-8")
    return out_patch


def record_e2e_kill_gate_feedback(
    archive: ConstrainedMapElitesArchive,
    e2e_entries: Sequence[Dict[str, Any]],
) -> int:
    """Record real test-backend-ops E2E Kill-Gate verdicts on archive.abba_receipts."""
    updated = 0
    for ent in e2e_entries:
        rk = str(ent.get("regime", ""))
        gid = str(ent.get("archive_winner_genome_id", ent.get("genome_id", "")))
        exp_gid = str(ent.get("exported_genome_id", ""))
        if not rk or not gid or rk not in archive.abba_receipts:
            continue
        passed = bool(ent.get("passed", ent.get("all_gates_passed", False)))
        spd = float(ent.get("e2e_abba_speedup_pct", 0.0))
        stock_us = float(ent.get("stock_us", 0.0))
        patched_us = float(ent.get("patched_us", 0.0))
        reason = str(ent.get("reason", ""))
        if not reason:
            status = "PASS" if passed else "FAIL"
            reason = f"E2E test-backend-ops KHR_coopmat speedup {spd:+.2f}% ({status})"
        rec: Dict[str, Any] = {
            "genome_id": gid,
            "passed": passed,
            "e2e_abba_speedup_pct": round(spd, 2),
            "stock_us": round(stock_us, 2),
            "patched_us": round(patched_us, 2),
            "reason": reason,
        }
        if exp_gid:
            rec["exported_genome_id"] = exp_gid
        archive.abba_receipts[rk]["e2e_kill_gate"] = rec
        updated += 1
    return updated
