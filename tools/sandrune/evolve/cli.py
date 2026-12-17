"""Command-line interface for Sandrune-Evolve GF(2) & Constrained MAP-Elites engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..bench_memory_roof import (
    DEFAULT_MAX_RECEIPT_AGE_HOURS, has_small_vulkan_cold_evidence, load_independent_roof, validate_generated_at,
)
from .bootstrap import (
    REFERENCE_PROBES,
    _reject_json_constant,
    canonical_json_dumps,
    discover_evolve_target,
    load_sealed_profile,
    run_bootstrap,
)
from .device_profiles import (
    DEVICE_PROFILES, get_device_profile, matches_roof_device, normalize_device_name, normalize_device_uuid,
)
from .gf2_layout import (
    CuTeSwizzle,
    GeneralShearGF2,
    GF2Matrix,
    WarpLanePermGF2,
    simulate_shmem_bank_conflicts,
    verify_layout_bijection_and_bounds,
)
from .glsl_emitter import emit_and_compile
from .hardware_eval import assert_safe_target, estimate_vram_mib, run_remote_z3_proofs
from .kernel_space import KernelGenome, baseline_genome, is_falsified_on_device
from .map_elites import (
    DEFAULT_ARCHIVE_PATH,
    ConstrainedMapElitesArchive,
    run_evolution_campaign,
    run_static_prefilter_sweep,
)
from .static_prefilter import static_prefilter
from .unified_gate import AdmissionVerdict, admit_evolved_candidate, unified_gate_json

DEFAULT_RECEIPTS_DIR = Path(__file__).resolve().parent / "receipts"
DEFAULT_Z3_RECEIPT_PATH = DEFAULT_RECEIPTS_DIR / "z3_gf2_proofs.json"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _collect_archive_gf2_specs(archive: ConstrainedMapElitesArchive) -> List[Dict[str, Any]]:
    """Collect unique physical-bounded GF(2) layouts referenced across an archive for Z3 verification."""
    specs_by_key: Dict[str, Dict[str, Any]] = {}

    def _add_mat(
        name: str,
        mat: GF2Matrix,
        max_rows: Optional[int] = None,
        max_cols: Optional[int] = None,
        col_bits: Optional[int] = None,
        frag_elems: int = 1,
    ) -> None:
        key = f"{mat.n_bits}:{','.join(str(x) for x in mat.rows)}:{max_rows}:{max_cols}:{col_bits}:{frag_elems}"
        if key in specs_by_key:
            return
        inv = mat.inverse()
        specs_by_key[key] = {
            "name": name,
            "n_bits": mat.n_bits,
            "rows": list(mat.rows),
            "inv_rows": list(inv.rows),
            "max_rows": max_rows,
            "max_cols": max_cols,
            "col_bits": col_bits,
            "frag_elems": frag_elems,
        }

    # Include canonical reference swizzles and permutations with exact physical tile bounds
    _add_mat("cute_swizzle_3_0_1_64x32", CuTeSwizzle(3, 0, 1, 6, 4).to_matrix(), max_rows=64, max_cols=16, col_bits=4, frag_elems=1)
    _add_mat("cute_swizzle_coopmat_a_1_3_4_128x64", CuTeSwizzle(1, 3, 4, 7, 5).to_matrix(), max_rows=128, max_cols=32, col_bits=5, frag_elems=8)
    _add_mat("cute_swizzle_coopmat_b_1_4_4_64x128", CuTeSwizzle(1, 4, 4, 6, 7).to_matrix(), max_rows=64, max_cols=128, col_bits=7, frag_elems=16)
    _add_mat("lane_perm_xor_0_2_w32", WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2).matrix, max_rows=1, max_cols=32, col_bits=5, frag_elems=1)
    _add_mat("lane_perm_xor_1_3_w32", WarpLanePermGF2.xor_swap_groups(5, 1, 1, 3).matrix, max_rows=1, max_cols=32, col_bits=5, frag_elems=1)

    def _collect_genome(g: KernelGenome, source_tag: str = "") -> None:
        pfx = f"{g.device_profile}_{source_tag}" if source_tag else g.device_profile
        if g.swizzle_a is not None and (isinstance(g.swizzle_a, GeneralShearGF2) or g.swizzle_a.b_bits > 0):
            mat_a = g.swizzle_a.to_matrix()
            if not mat_a.is_identity():
                frag_a = max(1, g.tk // 2) if g.op == "mul_mm_cm1" else 1
                nm = f"{pfx}_{g.op}_swz_a_{g.swizzle_a.b_bits}_{g.swizzle_a.m_base}_{g.swizzle_a.s_shift}_{g.bm}x{g.bk}" if isinstance(g.swizzle_a, CuTeSwizzle) else f"{pfx}_shear_a_{g.bm}x{g.bk}"
                _add_mat(nm, mat_a, max_rows=g.bm, max_cols=g.bk // 2, col_bits=g.swizzle_a.col_bits, frag_elems=frag_a)
        if g.swizzle_b is not None and (isinstance(g.swizzle_b, GeneralShearGF2) or g.swizzle_b.b_bits > 0):
            mat_b = g.swizzle_b.to_matrix()
            if not mat_b.is_identity():
                is_rm = (g.op == "mul_mm_cm1" and g.b_row_major == 1)
                max_rb = g.bk if is_rm else g.bn
                max_cb = g.bn if is_rm else (g.bk // 2)
                frag_b = max(1, g.tn) if is_rm else 1
                nm = f"{pfx}_{g.op}_swz_b_{g.swizzle_b.b_bits}_{g.swizzle_b.m_base}_{g.swizzle_b.s_shift}_{max_rb}x{max_cb}" if isinstance(g.swizzle_b, CuTeSwizzle) else f"{pfx}_shear_b_{max_rb}x{max_cb}"
                _add_mat(nm, mat_b, max_rows=max_rb, max_cols=max_cb, col_bits=g.swizzle_b.col_bits, frag_elems=frag_b)
        if g.lane_perm is not None and not g.lane_perm.matrix.is_identity():
            rmask = "_".join(str(x) for x in g.lane_perm.matrix.rows)
            _add_mat(f"{pfx}_lane_perm_w{g.warp_size}_r{rmask}", g.lane_perm.matrix, max_rows=1, max_cols=g.warp_size, col_bits=g.lane_perm.lane_bits, frag_elems=1)

    for grid in archive.regimes.values():
        for ent in grid.values():
            _collect_genome(ent.genome)

    for rcpt in archive.abba_receipts.values():
        for lbl, gd in (
            ("base", (rcpt.get("baseline") or {}).get("genome")),
            ("me", (rcpt.get("map_elites_best") or {}).get("genome")),
            ("rnd", (rcpt.get("random_search_control") or {}).get("best_genome")),
        ):
            if gd:
                _collect_genome(KernelGenome.from_dict(gd), source_tag=lbl)

    return list(specs_by_key.values())


def _cmd_self_test(_args: argparse.Namespace) -> int:
    # 1. GF(2) algebra & bank conflict simulation
    tur = get_device_profile("nvidia_turing")
    agx = get_device_profile("apple_agx_m1")

    lin = CuTeSwizzle(0, 0, 0, 5, 5)
    swz = CuTeSwizzle(5, 0, 0, 5, 5)
    swz3 = CuTeSwizzle(3, 0, 1, 5, 5)
    rep_lin = simulate_shmem_bank_conflicts(lin, tur, 32, 32, 32, 4, vec_elems=1)
    rep_swz = simulate_shmem_bank_conflicts(swz, tur, 32, 32, 32, 4, vec_elems=1)
    rep_swz3 = simulate_shmem_bank_conflicts(swz3, tur, 32, 32, 32, 4, vec_elems=1)
    _require(rep_lin.read_conflicts > 0, "Expected linear PAD=0 bank conflicts on NVIDIA Turing")
    _require(rep_swz.read_conflicts == 0 and rep_swz.write_conflicts == 0, "Expected CuTeSwizzle(5,0,0) to eliminate conflicts")
    _require(rep_swz3.read_conflicts < rep_lin.read_conflicts, "Expected CuTeSwizzle(3,0,1) to reduce conflicts")
    _require(verify_layout_bijection_and_bounds(swz, use_z3=False).passed, "CuTeSwizzle(5,0,0) bijection check failed")
    _require(verify_layout_bijection_and_bounds(swz3, use_z3=False).passed, "CuTeSwizzle(3,0,1) bijection check failed")

    # Confirm AGX known-falsified SLM swizzle is rejected
    bad_agx = baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
    from dataclasses import replace

    bad_agx_swz = replace(bad_agx, swizzle_a=CuTeSwizzle(1, 3, 4, 7, 5), origin="bad_agx_test")
    _require(is_falsified_on_device(bad_agx_swz, agx) is not None, "AGX swizzle falsification rule failed")

    # 2. Target safety & <150 MiB VRAM guard
    for bad_host in ("blocked-host", "localhost", "127.0.0.1", ""):
        try:
            assert_safe_target(bad_host, 1)
            raise RuntimeError(f"Expected target guard failure for {bad_host}")
        except RuntimeError:
            pass
    _require(estimate_vram_mib("mul_mm_cm1", "q4_K", 4096, 512, 14336) < 150.0, "Q4_K VRAM estimate exceeded 150 MiB")
    _require(estimate_vram_mib("mul_mm_cm1", "f16", 4096, 512, 14336) > 150.0, "F16 VRAM estimate unexpectedly below 150 MiB")

    # 3. Multi-vendor static prefilter + GLSL compilation and native Metal emission smoke tests
    smoke_ok = 0
    for name, prof in DEVICE_PROFILES.items():
        if prof.driver_backend == "apple_metal":
            from .msl_emitter import emit_msl
            for op in ("mul_mm_scalar", "mul_mat_vec_fp"):
                emit_msl(KernelGenome(op, "f16", name))
            continue
        if prof.coopmat_support:
            pairs = [("mul_mm_cm1", "q4_K", 4096, 512, 14336), ("mul_mat_vecq", "q8_0", 4096, 1, 14336)]
        elif prof.is_cpu:
            pairs = [("mul_mm_scalar", "q4_K", 4096, 512, 14336), ("mul_mat_vec_fp", "f16", 4096, 1, 14336)]
        else:
            pairs = [("mul_mm_scalar", "q4_K", 4096, 512, 14336), ("mul_mat_vecq", "q8_0", 4096, 1, 14336)]
        for op, qt, m, n, k in pairs:
            g = baseline_genome(prof, op, qt, m, n, k)
            req_zero = not (prof.is_intel and not prof.coopmat_support and op == "mul_mm_scalar")
            v = static_prefilter(g, prof, m, n, k, compile_spirv=True, require_zero_spills=req_zero)
            _require(v.passed, f"Prefilter failed on {name}/{op}/{qt}: {v.reason}")
            em = v.emitted if v.emitted is not None else emit_and_compile(g, prof)
            _require(em.spirv_valid, f"SPIR-V invalid on {name}/{op}/{qt}: {em.validation_msg}")
            smoke_ok += 1

    print(
        f"SELF-TEST PASS: bank_conflicts(lin={rep_lin.read_conflicts} -> swz={rep_swz.read_conflicts}), "
        f"agx_guard=OK, fleet_guard=OK, profiles={len(DEVICE_PROFILES)}/{len(DEVICE_PROFILES)}, "
        f"spirv_validated={smoke_ok}"
    )
    return 0


def _cmd_prefilter_sweep(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive)
    archive = ConstrainedMapElitesArchive.load(archive_path) if archive_path.is_file() and not args.fresh else ConstrainedMapElitesArchive()

    dev_names = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else [
        name for name, p in DEVICE_PROFILES.items() if p.driver_backend != "apple_metal"
    ]
    results: List[Dict[str, Any]] = []

    for dev_name in dev_names:
        prof = get_device_profile(dev_name)
        if prof.driver_backend == "apple_metal":
            raise ValueError("SPIR-V sweep requires Vulkan. Use evolve --backend metal for MSL")
        regimes: List[tuple[str, str, int, int, int]] = []
        if prof.coopmat_support:
            regimes.extend([
                ("mul_mm_cm1", "q4_K", 4096, 512, 14336),
                ("mul_mm_cm1", "q4_K", 4096, 32, 14336),
                ("mul_mm_cm1", "q8_0", 4096, 512, 14336),
                ("mul_mat_vecq", "q4_K", 4096, 1, 14336),
                ("mul_mat_vecq", "q8_0", 4096, 1, 14336),
            ])
        elif prof.is_cpu:
            regimes.extend([
                ("mul_mm_scalar", "q4_K", 4096, 512, 14336),
                ("mul_mat_vec_fp", "q4_0", 4096, 1, 14336),
                ("mul_mat_vec_fp", "f16", 4096, 1, 14336),
            ])
        else:
            regimes.extend([
                ("mul_mm_scalar", "q4_K", 4096, 64, 4096),
                ("mul_mat_vecq", "q4_K", 4096, 1, 14336),
                ("mul_mat_vecq", "q8_0", 4096, 1, 14336),
            ])
        if not prof.is_cpu:
            regimes.append(("mul_mat_vec_fp", "f16", 4096, 1, 14336))

        for op, qt, m, n, k in regimes:
            res = run_static_prefilter_sweep(
                archive, prof, op, qt, m=m, n=n, k=k, compile_spirv=(not args.no_spirv)
            )
            results.append(res)
            print(
                f"SWEEP {res['regime']}: cands={res['total_candidates']} "
                f"passed={res['prefilter_passed']} cells={res['archive_cells']}"
            )

    archive.save(archive_path)

    z3_summary: Optional[Dict[str, Any]] = None
    if args.z3_remote:
        specs = _collect_archive_gf2_specs(archive)
        z3_summary = run_remote_z3_proofs(specs)
        DEFAULT_RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
        DEFAULT_Z3_RECEIPT_PATH.write_text(json.dumps(z3_summary, indent=2, allow_nan=False), encoding="utf-8")
        passed_cnt = sum(
            1 for r in z3_summary["results"]
            if r["bijection_unsat"] and r["inverse_unsat"] and r.get("bounds_unsat", True) and r.get("frag_contiguity_unsat", True)
        )
        print(f"REMOTE Z3 GF(2) PROOFS: {passed_cnt}/{len(z3_summary['results'])} all_passed={z3_summary['all_passed']} -> {DEFAULT_Z3_RECEIPT_PATH}")
        if not z3_summary["all_passed"]:
            return 1

    print(f"Saved multi-vendor archive ({len(archive.regimes)} regimes) to {archive_path}")
    return 0


def _ceiling_report(receipt: Dict[str, Any], roof: Optional[Dict[str, Any]], backend: str,
                    max_receipt_age_hours: float = DEFAULT_MAX_RECEIPT_AGE_HOURS) -> Dict[str, Any]:
    from .flywheel import diagnose_ceiling_gap
    from .glsl_emitter import mul_mm_b_type

    result: Dict[str, Any] = {"ceiling_proven": False, "calibration_status": "uncalibrated_no_independent_roof",
              "roof_verdict": "uncalibrated", "floor_met": False, "goal_met": False}
    if roof is None:
        return result
    if receipt.get("admitted") is False:
        result["calibration_status"] = "uncalibrated_candidate_not_admitted"
        return result
    validate_generated_at(roof, max_receipt_age_hours)
    result["roof_sha256"] = hashlib.sha256(canonical_json_dumps(roof).encode("ascii")).hexdigest()
    result["calibration_status"] = "uncalibrated_missing_candidate_evidence"
    pair = receipt.get("map_elites_abba") or {}
    best = receipt.get("map_elites_best") or {}
    if receipt.get("eval_kind") != "hardware" or best.get("feasible") is not True or best.get("eval_kind") != "hardware" or any(
        pair.get(key) is not True for key in ("ok", "a_parity_ok", "b_parity_ok", "ab_parity_ok")
    ):
        return result
    device = roof["device"]
    try:
        profile = get_device_profile(receipt["device"])
    except KeyError:
        result["calibration_status"] = "uncalibrated_unknown_profile"
        return result
    if (receipt.get("backend") != backend or roof.get("backend") != backend
            or (profile.driver_backend == "apple_metal") != (backend == "metal")):
        result["calibration_status"] = "uncalibrated_backend_mismatch"
        return result
    if not matches_roof_device(profile, device):
        result["calibration_status"] = "uncalibrated_profile_device_mismatch"
        return result
    pair_name = pair.get("device_name")
    pair_uuid = pair.get("device_uuid")
    metal = backend == "metal"
    if (not isinstance(pair_name, str) or not isinstance(pair_uuid, str)
            or normalize_device_name(pair_name, metal=metal) != normalize_device_name(device["name"], metal=metal)
            or normalize_device_uuid(pair_uuid) != normalize_device_uuid(device["device_uuid"])
            or pair.get("timing_source") != "gpu_timestamp"):
        result["calibration_status"] = "uncalibrated_device_mismatch"
        return result
    validate_generated_at(pair, max_receipt_age_hours)
    g = KernelGenome.from_dict(best["genome"])
    m, n, k = map(int, receipt["regime"].split("|")[-1].split("x"))
    if (g.device_profile, g.op, g.quant_type) != (profile.name, receipt["op"], receipt["quant"]):
        raise ValueError("campaign genome mismatch")
    pool = pair.get("candidate_cold_pool_bytes")
    if backend == "metal":
        from .metal_campaign import baseline_metal_genome, invocation_fields, verify_binding
        base = baseline_metal_genome(profile, g.op, g.quant_type)
        verify_binding(pair, invocation_fields(base, g, m, n, k, receipt["seed"]))
        if pair.get("throttled") is not False or pair.get("low_power") is not False:
            return result
        pool = pair.get("cold_pool_bytes")
    measured_cold = pair.get("cache_assisted") is False or (
        backend == "vulkan" and has_small_vulkan_cold_evidence(roof)
    )
    diag = diagnose_ceiling_gap(
        profile, g.op, g.quant_type, m, n, k, pair["b_median_us"],
        roof_receipt=roof, max_receipt_age_hours=max_receipt_age_hours, samples_us=pair.get("samples_b_us", ()),
        cold_pool_bytes=pool if measured_cold else None,
        fp16_accumulation=bool(g.f16acc), activation_type=mul_mm_b_type(g, profile),
    )
    for key in ("ceiling_proven", "calibration_status", "roof_verdict", "floor_met", "goal_met"):
        result[key] = getattr(diag, key)
    result["ceiling_diagnosis"] = diag.to_dict()
    return result


def _native_archive_path() -> Path:
    root = os.environ.get("XDG_STATE_HOME")
    return (Path(root) if root else Path.home() / ".local" / "state") / "sandrune" / "evolve.json"


def _cmd_evolve(args: argparse.Namespace) -> int:
    if args.profile:
        target = load_sealed_profile(args.profile)[0]
        backend = {"apple_metal": "metal", "cuda": "cuda", "cpu": "cpu"}.get(target.driver_backend, "vulkan")
        if args.backend not in ("auto", backend):
            raise ValueError("Backend does not match the sealed profile")
        index = args.gpu_index
    elif args.device and args.backend == "metal":
        backend, index, target = "metal", args.gpu_index, get_device_profile(args.device)
    else:
        backend, index, target = discover_evolve_target(
            args.backend, device_name=args.device, gpu_index=args.gpu_index,
        )
    if backend == "cpu" and args.roof_receipt:
        raise ValueError("CPU campaigns measure their own STREAM roof")
    roof = load_independent_roof(args.roof_receipt, backend, args.max_receipt_age_hours) if args.roof_receipt else None
    if index is None:
        index = roof["device"]["index"] if roof else 0
    args.gpu_index = index
    args.op = args.op or ("mul_mat_vecq" if backend != "metal" else "mul_mat_vec_fp")
    args.quant = args.quant or ("f16" if backend == "metal" else "q8_0")
    vector = args.op in ("mul_mat_vecq", "mul_mat_vec_fp")
    if backend != "cuda":
        args.m = args.m if args.m is not None else (512 if backend == "cpu" else 4096)
        args.n = args.n if args.n is not None else (1 if vector else 512)
        args.k = args.k if args.k is not None else (4096 if vector else 14336)

    if backend == "cpu":
        from .baremetal_cpu_eval import search_baremetal_cpu_kernels

        if not vector or args.n != 1:
            raise ValueError("The native CPU campaign requires matvec with n=1")
        receipt = search_baremetal_cpu_kernels(
            args.quant, m=args.m, k=args.k, budget=args.budget, rounds=max(7, args.rounds),
            iters_per_sample=args.iters, seed=args.seed, cold_pool_mib=args.cold_pool_mib or 0,
            stream_rounds=max(7, args.rounds),
        )
        print(json.dumps({**receipt, "backend": "cpu"}, indent=2, allow_nan=False))
        return 0

    archive_path = (Path(args.archive) if args.archive else
                    DEFAULT_ARCHIVE_PATH if args.device else _native_archive_path())
    archive = ConstrainedMapElitesArchive.load(archive_path)
    if backend == "cuda":
        from .cuda_campaign import run_cuda_campaign

        if args.profile:
            from ..bench_cuda_roof import discover_device

            selected = discover_device(index)
            if not matches_roof_device(target, {**selected, "vendor_id": 0x10DE, "driver_name": "cuda"}):
                raise ValueError("Live CUDA device does not match the sealed profile")
            target = selected
        receipt = run_cuda_campaign(archive, target, args, roof=roof)
    elif backend == "metal":
        from .metal_campaign import run_metal_campaign

        if args.profile or not isinstance(target, tuple):
            profile = target
        else:
            profile, measured_roof = target
            roof = roof or measured_roof
        if args.cold_pool_mib is None:
            args.cold_pool_mib = 128
        receipt = run_metal_campaign(archive, profile, args, roof["device"]["device_uuid"] if roof else None)
        if roof:
            receipt["roof"] = roof
    else:
        with tempfile.TemporaryDirectory(prefix="sandrune-vulkan-") as temp:
            binary = None
            if args.device is None and (not args.profile or not os.environ.get("SANDRUNE_EVOLVE_HOST")):
                compiler = shutil.which("c++")
                if compiler is None:
                    raise RuntimeError("Local Vulkan evaluation requires a C++ compiler")
                binary = Path(temp) / "vk_runner"
                subprocess.run([compiler, "-O2", "-std=c++17", str(Path(__file__).with_name("vk_runner.cpp")),
                                "-ldl", "-o", str(binary)], check=True, timeout=180)
            receipt = run_evolution_campaign(
                archive=archive, profile=target, op=args.op, quant_type=args.quant,
                m=args.m, n=args.n, k=args.k, budget=args.budget, gpu_index=index,
                seed=args.seed, compare_random=not args.no_random, iters=args.iters,
                rounds=args.rounds, abba_rounds=args.abba_rounds, archive_path=archive_path,
                local_runner=binary, max_vram_mib=args.max_vram_mib,
                cold_pool_mib=args.cold_pool_mib if args.cold_pool_mib is not None else (roof["config"]["size_mib"] if roof else 0),
                certify=roof is not None or binary is not None,
            )
    receipt["backend"] = backend
    if backend in ("metal", "vulkan"):
        receipt.update(_ceiling_report(receipt, roof, backend, args.max_receipt_age_hours))
    archive.save(archive_path)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0


def _cmd_archive_report(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive) if args.archive else _native_archive_path()
    if args.archive is None and not archive_path.is_file():
        archive_path = DEFAULT_ARCHIVE_PATH
    archive = ConstrainedMapElitesArchive.load(archive_path)
    roof = load_independent_roof(args.roof_receipt, args.backend, args.max_receipt_age_hours) if args.roof_receipt else None
    if args.profile:
        load_sealed_profile(args.profile)
    if not archive.regimes:
        print(json.dumps(_ceiling_report({}, roof, args.backend, args.max_receipt_age_hours), sort_keys=True))
        print(f"Archive empty at {archive_path}")
        return 0
    print(f"Sandrune-Evolve Archive: {archive_path} ({len(archive.regimes)} regimes, {len(archive.abba_receipts)} ABBA campaigns)")
    for rkey in sorted(archive.regimes):
        best = archive.best_entry(rkey)
        campaign = archive.abba_receipts.get(rkey, {})
        if (best is None or campaign.get("regime") != rkey or
                (campaign.get("map_elites_best") or {}).get("genome") != best.to_dict()["genome"]):
            campaign = {}
        print(json.dumps({"regime": rkey, **_ceiling_report(campaign, roof, args.backend, args.max_receipt_age_hours)}, sort_keys=True))
        cells = len(archive.populated_entries(rkey))
        if best is None:
            print(f"  {rkey}: cells={cells} no feasible elite")
            continue
        g = best.genome
        geom = f"bm={g.bm} bn={g.bn} bk={g.bk} wm={g.wm} wn={g.wn} pad={g.shmem_pad} u4={g.use_uvec4_q4k_a}" if g.op.startswith("mul_mm") else f"bs={g.block_size} rows={g.num_rows} red={g.reduction} ku={g.k_unroll} hoist={g.use_hoist}"
        print(
            f"  {rkey}: kind={best.eval_kind} cells={cells} occ={best.occupancy:.2f} "
            f"regs={best.reg_count} shmem={best.shmem_bytes} fit={best.fitness:.2f} ({geom})"
        )
        rcpt = archive.abba_receipts.get(rkey)
        if rcpt:
            me_abba = rcpt.get("map_elites_abba")
            rnd = rcpt.get("random_search_control") or {}
            rnd_abba = rnd.get("abba_vs_baseline") or {}
            spd = me_abba["speedup_pct"] if me_abba else 0.0
            ci = f"[{me_abba['ci95_low_pct']:.1f}%, {me_abba['ci95_high_pct']:.1f}%]" if me_abba else "N/A"
            rnd_spd = rnd_abba.get("speedup_pct", 0.0) if rnd_abba else 0.0
            print(f"     ABBA vs baseline: {spd:+.2f}% CI95={ci} | Random Search best: {rnd_spd:+.2f}%")
    return 0


def _cmd_verify_z3(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive)
    archive = ConstrainedMapElitesArchive.load(archive_path)
    specs = _collect_archive_gf2_specs(archive)
    z3_summary = run_remote_z3_proofs(specs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(z3_summary, indent=2, allow_nan=False), encoding="utf-8")
    passed_cnt = sum(
        1 for r in z3_summary["results"]
        if r["bijection_unsat"] and r["inverse_unsat"] and r.get("bounds_unsat", True) and r.get("frag_contiguity_unsat", True)
    )
    print(f"REMOTE Z3 GF(2) PROOFS: {passed_cnt}/{len(z3_summary['results'])} all_passed={z3_summary['all_passed']} -> {out_path}")
    return 0 if z3_summary.get("all_passed", False) else 1


def _cmd_export_patch(args: argparse.Namespace) -> int:
    from .export_patch import (
        DEFAULT_INTEL_PATCH_PATH,
        DEFAULT_PATCH_PATH,
        export_intel_gen9_patch,
        export_turing_patch,
    )

    if args.device == "intel_uhd_gen9":
        out_p = Path(args.out) if args.out else DEFAULT_INTEL_PATCH_PATH
        out_path = export_intel_gen9_patch(archive_path=Path(args.archive), out_patch=out_p)
    else:
        out_p = Path(args.out) if args.out else DEFAULT_PATCH_PATH
        out_path = export_turing_patch(archive_path=Path(args.archive), out_patch=out_p)
    print(f"Exported localized patch to {out_path}")
    return 0


def _cmd_verify_kill_gate(args: argparse.Namespace) -> int:
    from .verify_kill_gate import (
        DEFAULT_INTEL_PATCH_PATH,
        DEFAULT_INTEL_RECEIPT_PATH,
        DEFAULT_PATCH_PATH,
        DEFAULT_RECEIPT_PATH,
        run_intel_kill_gate_verification,
        run_kill_gate_verification,
    )

    if args.device == "intel_uhd_gen9":
        receipt = run_intel_kill_gate_verification(
            patch_path=Path(args.patch) if args.patch else DEFAULT_INTEL_PATCH_PATH,
            receipt_path=Path(args.receipt) if args.receipt else DEFAULT_INTEL_RECEIPT_PATH,
            skip_build=args.skip_build,
        )
    else:
        receipt = run_kill_gate_verification(
            patch_path=Path(args.patch) if args.patch else DEFAULT_PATCH_PATH,
            receipt_path=Path(args.receipt) if args.receipt else DEFAULT_RECEIPT_PATH,
            skip_build=args.skip_build,
        )
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt.get("kill_gate_passed", False) else 1


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    try:
        res = run_bootstrap(
            probe_json=args.probe_json,
            backend=args.backend,
            fixture=args.fixture,
            out_profile=args.out_profile,
            verify_profile=args.verify_profile,
            cpu_arch=args.cpu_arch,
        )
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        if args.json:
            print(canonical_json_dumps({"verified": False, "error": str(exc)}, indent=2))
        else:
            print(f"BOOTSTRAP ERROR: {exc}")
        return 1

    if args.json:
        out_obj = dict(res)
        if not args.include_sealed:
            out_obj.pop("sealed_payload", None)
        print(canonical_json_dumps(out_obj, indent=2))
        return 0

    if res["mode"] == "verify":
        print(
            f"VERIFIED {res['profile_path']} | version={res['profile_version']} "
            f"| sha256={res['profile_sha256'][:16]}... | gpu={res['gpu_profile']} "
            f"| cpu={res['cpu_island']} | winner={res['overall_winner']}"
        )
        return 0

    gpu_p = res["gpu_profile"]
    cpu_p = res["cpu_fallback_profile"]
    arb = res["arbitration"]
    print(f"=== SANDRUNES ZERO-KNOWLEDGE BOOTSTRAP ({res['source']}) ===")
    print(f"Profile Name   : {gpu_p['name']} (vendor={gpu_p['vendor']}, arch={gpu_p['arch']})")
    print(f"CPU Fallback   : {cpu_p['name']} (bw={cpu_p['peak_bw_gbs']:.1f} GB/s, fp16={cpu_p['peak_fp16_tflops']:.3f} TFLOPS)")
    print(f"Overall Winner : {arb['overall_winner']} (cpu_fallback_active={arb['cpu_fallback_active']})")
    for rname, rdata in arb["regimes"].items():
        print(
            f"  {rname:14s}: winner={rdata['winner']} "
            f"(gpu={rdata['gpu_score']:.3f}, cpu={rdata['cpu_score']:.3f}, occ={rdata['gpu_occupancy']:.2f})"
        )
    print(f"Profile SHA256 : {res['profile_sha256']}")
    if res["out_profile"]:
        print(f"Sealed Saved   : {res['out_profile']}")
    return 0


def _cmd_unified_gate(args: argparse.Namespace) -> int:
    from ..verify_spirv.cert_checker import ArtifactBindings

    prof_arg = str(args.profile)
    if prof_arg in DEVICE_PROFILES:
        base_prof = get_device_profile(prof_arg)
        authorized_profiles = {base_prof.name: base_prof}
        target_island = args.island or base_prof.name
    else:
        gpu_prof, cpu_prof, _, arb, _ = load_sealed_profile(prof_arg)
        authorized_profiles = {cpu_prof.name: cpu_prof}
        if not gpu_prof.is_cpu:
            authorized_profiles[gpu_prof.name] = gpu_prof
        default_island = cpu_prof.name if gpu_prof.is_cpu else gpu_prof.name
        target_island = args.island or default_island

    if target_island not in authorized_profiles:
        verdict = AdmissionVerdict(
            admitted=False,
            candidate_id=str(args.candidate_id),
            island=target_island,
            shape_regime=str(args.shape_regime),
            reasons=(f"unauthorized_island:{target_island}",),
            cert_status="skipped",
            event_status="skipped",
            prefilter_passed=None,
            sol_score=None,
            candidate=None,
            gate_decision=None,
        )
        if args.json:
            print(unified_gate_json(verdict, indent=2))
        else:
            print(
                f"[REJECTED] {verdict.candidate_id} island={verdict.island} "
                f"SOL=N/A cert={verdict.cert_status} event={verdict.event_status}"
            )
            for r in verdict.reasons:
                print(f"  - {r}")
        return 1

    prof = authorized_profiles[target_island]

    cert = json.loads(Path(args.cert).read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    bindings = None
    if args.candidate_spv:
        spv_path = Path(args.candidate_spv)
        if not spv_path.is_file():
            err_msg = f"candidate_spv_not_found:{spv_path}"
            if args.json:
                print(json.dumps({"admitted": False, "reasons": [err_msg]}, sort_keys=True))
            else:
                print(f"[REJECTED] {args.candidate_id}: {err_msg}")
            return 1
        bindings = ArtifactBindings(
            target_profile=args.expected_cert_profile,
            candidate_spv_bytes=spv_path.read_bytes(),
        )
    verdict = admit_evolved_candidate(
        candidate_id=args.candidate_id,
        island=target_island,
        shape_regime=args.shape_regime,
        kernel_family=args.kernel_family,
        profile=prof,
        cert=cert,
        trace=trace,
        measured_us=args.measured_us,
        bytes_moved=args.bytes_moved,
        flops=args.flops,
        baseline_us=args.baseline_us,
        spills=args.spills,
        max_allowed_spills=args.max_allowed_spills,
        compiler_ok=bool(args.compiler_ok),
        numerical_pass=bool(args.numerical_pass),
        non_regression_pass=bool(args.non_regression_pass),
        bindings=bindings,
        expected_cert_profile=args.expected_cert_profile,
    )
    if args.json:
        print(unified_gate_json(verdict, indent=2))
    else:
        tag = "ADMITTED" if verdict.admitted else "REJECTED"
        sol_str = f"SOL={verdict.sol_score.sol_pct:.2f}% ({verdict.sol_score.bound_regime})" if verdict.sol_score else "SOL=N/A"
        print(f"[{tag}] {verdict.candidate_id} island={verdict.island} {sol_str} cert={verdict.cert_status} event={verdict.event_status}")
        for r in verdict.reasons:
            print(f"  - {r}")
    return 0 if verdict.admitted else 1


def _cmd_baremetal_cpu(args: argparse.Namespace) -> int:
    from .baremetal_cpu_eval import search_baremetal_cpu_kernels

    report = search_baremetal_cpu_kernels(
        args.quant,
        isa=args.isa,
        m=args.m,
        k=args.k,
        budget=args.budget,
        rounds=args.rounds,
        iters_per_sample=args.iters,
        threads=args.threads,
        cold_pool_mib=args.cold_pool_mib,
        seed=args.seed,
        measure_stream_roof=(not args.no_stream_roof),
        stream_size_mib=args.stream_size_mib,
        stream_rounds=args.stream_rounds,
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        roof_str = (
            f" dram_roof={report['empirical_dram_roof_gbps']:.2f}GB/s pct_roof={report['pct_stream_roof']:.1f}%"
            f" cal={report['calibration_status']}"
            if (report.get("empirical_dram_roof_gbps") is not None and report.get("pct_stream_roof") is not None)
            else ""
        )
        print(
            f"BAREMETAL_CPU_EVOLVE quant={report['quant_type']} isa={report['isa']} threads={report['threads']} "
            f"aa_noise={report['noise_floor_pct']:.2f}% best_id={report['best_genome_id']} "
            f"best_gbps={report['best_gbps']:.2f}GB/s speedup={report['best_speedup_pct']:+.2f}% "
            f"admitted={report['winner_admitted']}{roof_str}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m tools.sandrune.evolve", description="Sandrune-Evolve GF(2) + Constrained MAP-Elites engine")
    sub = p.add_subparsers(dest="subcommand", required=True)

    sp_st = sub.add_parser("self-test", help="Run local GF(2), prefilter, fleet-guard, and SPIR-V validation self-tests")
    sp_st.set_defaults(func=_cmd_self_test)

    sp_sw = sub.add_parser("prefilter-sweep", help="Run multi-vendor static + GF(2) prefilter sweep across all profiles")
    sp_sw.add_argument("--archive", default=str(DEFAULT_ARCHIVE_PATH))
    sp_sw.add_argument("--devices", default="", help="Comma-separated device profiles (default: all)")
    sp_sw.add_argument("--fresh", action="store_true", help="Ignore existing archive")
    sp_sw.add_argument("--no-spirv", action="store_true", help="Skip glslc/spirv-val during sweep")
    sp_sw.add_argument("--z3-remote", action="store_true", help="Run remote Z3 proofs over GF(2) layouts on configured SANDRUNE_EVOLVE_HOST")
    sp_sw.set_defaults(func=_cmd_prefilter_sweep)

    sp_ev = sub.add_parser("evolve", help="Run live constrained MAP-Elites + equal-budget random search campaign")
    sp_ev.add_argument("--archive", type=Path)
    sp_ev.add_argument("--backend", choices=("auto", "cuda", "metal", "vulkan", "cpu"), default="auto")
    sp_ev.add_argument("--device", help="Named legacy profile. Omit for live discovery")
    sp_ev.add_argument("--op")
    sp_ev.add_argument("--quant")
    sp_ev.add_argument("--m", type=int)
    sp_ev.add_argument("--n", type=int)
    sp_ev.add_argument("--k", type=int)
    sp_ev.add_argument("--budget", type=int, default=16)
    sp_ev.add_argument("--gpu-index", type=int)
    sp_ev.add_argument("--max-vram-mib", type=int, default=128,
                       help="Peak CUDA/Vulkan device memory budget in MiB")
    sp_ev.add_argument("--roof-size-mib", type=int, help="MiB per CUDA roof buffer")
    sp_ev.add_argument("--cold-pool-mib", type=int)
    sp_ev.add_argument("--metal-runner", type=Path)
    sp_ev.add_argument("--seed", type=int, default=42)
    sp_ev.add_argument("--iters", type=int, default=10)
    sp_ev.add_argument("--rounds", type=int, default=5)
    sp_ev.add_argument("--abba-rounds", type=int, default=11)
    sp_ev.add_argument("--no-random", action="store_true")
    sp_ev.set_defaults(func=_cmd_evolve)

    sp_rep = sub.add_parser("archive-report", help="Summarize populated archive and ABBA receipts")
    sp_rep.add_argument("--archive", type=Path)
    sp_rep.add_argument("--backend", choices=("metal", "vulkan"), default="vulkan")
    for command in (sp_ev, sp_rep):
        command.add_argument("--profile", type=Path, help="Sealed runtime device profile")
        command.add_argument("--max-receipt-age-hours", type=float, default=DEFAULT_MAX_RECEIPT_AGE_HOURS)
        command.add_argument("--roof-receipt", type=Path)
    sp_rep.set_defaults(func=_cmd_archive_report)

    sp_exp = sub.add_parser("export-patch", help="Export localized C++/GLSL patch from winning archive entries")
    sp_exp.add_argument("--device", default="nvidia_turing", choices=["nvidia_turing", "intel_uhd_gen9"])
    sp_exp.add_argument("--archive", default=str(DEFAULT_ARCHIVE_PATH))
    sp_exp.add_argument("--out", default="")
    sp_exp.set_defaults(func=_cmd_export_patch)

    sp_z3 = sub.add_parser("verify-z3", help="Run remote Z3 4-theorem proofs over all archive + control GF(2) layouts")
    sp_z3.add_argument("--archive", default=str(DEFAULT_ARCHIVE_PATH))
    sp_z3.add_argument("--out", default=str(DEFAULT_Z3_RECEIPT_PATH))
    sp_z3.set_defaults(func=_cmd_verify_z3)

    sp_kg = sub.add_parser("verify-kill-gate", help="Apply patch to remote /tmp sandbox, build test-backend-ops, and run Kill Gate verification")
    sp_kg.add_argument("--device", default="nvidia_turing", choices=["nvidia_turing", "intel_uhd_gen9"])
    sp_kg.add_argument("--patch", default="")
    sp_kg.add_argument("--receipt", default="")
    sp_kg.add_argument("--skip-build", action="store_true")
    sp_kg.set_defaults(func=_cmd_verify_kill_gate)

    sp_bs = sub.add_parser("bootstrap", help="Zero-knowledge unseen-chip bootstrap + CPU NEON/AVX2 fallback arbitration")
    sp_bs.add_argument("--backend", choices=["auto", "cuda", "metal", "vulkan", "cpu"], default="auto")
    sp_bs.add_argument("--probe-json", default=None, help="Raw probe JSON or native Metal/CUDA roof receipt")
    sp_bs.add_argument("--fixture", default=None, choices=sorted(REFERENCE_PROBES), help="Synthetic unseen-chip reference probe")
    sp_bs.add_argument("--out-profile", default=None, help="Write sealed sandrunes.device_profile.v1 JSON file")
    sp_bs.add_argument("--verify-profile", default=None, help="Verify an existing sealed profile JSON fail-closed")
    sp_bs.add_argument("--cpu-arch", default=None, choices=["auto", "neon", "avx2", "avx512", "sse4_2", "scalar"], help="Override CPU SIMD fallback ISA")
    sp_bs.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    sp_bs.add_argument("--include-sealed", action="store_true", help="Include full sealed_payload in --json output")
    sp_bs.set_defaults(func=_cmd_bootstrap)

    sp_ug = sub.add_parser("unified-gate", aliases=["unified-evolve"], help="Run unified cert+event+SOL fail-closed candidate admission gate")
    sp_ug.add_argument("--profile", required=True, help="Sealed profile JSON path or built-in DEVICE_PROFILES name")
    sp_ug.add_argument("--cert", required=True, help="Path to sandrune.proof_cert.v1 JSON")
    sp_ug.add_argument("--trace", required=True, help="Path to KernelTrace JSON")
    sp_ug.add_argument("--measured-us", type=float, required=True)
    sp_ug.add_argument("--bytes-moved", type=float, required=True)
    sp_ug.add_argument("--flops", type=float, required=True)
    sp_ug.add_argument("--baseline-us", type=float, default=None)
    sp_ug.add_argument("--candidate-id", default="cli_candidate")
    sp_ug.add_argument("--island", default="")
    sp_ug.add_argument("--shape-regime", default="default")
    sp_ug.add_argument("--kernel-family", default="evolved_kernel")
    sp_ug.add_argument("--spills", type=int, default=0)
    sp_ug.add_argument("--max-allowed-spills", type=int, default=0)
    sp_ug.add_argument("--compiler-ok", action="store_true", default=False, help="Explicitly attest shader compilation succeeded (fail-closed default False)")
    sp_ug.add_argument("--numerical-pass", action="store_true", default=False, help="Explicitly attest numerical parity passed (fail-closed default False)")
    sp_ug.add_argument("--non-regression-pass", action="store_true", default=False, help="Explicitly attest non-regression check passed (fail-closed default False)")
    sp_ug.add_argument("--candidate-spv", default=None, help="Required .spv file for ArtifactBindings hash and semantic verification (omitting fails closed)")
    sp_ug.add_argument("--expected-cert-profile", default=None)
    sp_ug.add_argument("--json", action="store_true")
    sp_ug.set_defaults(func=_cmd_unified_gate)

    sp_bm = sub.add_parser("baremetal-cpu", help="Run multi-threaded hardware-SIMD bare-metal CPU micro-kernel evolution + STREAM roof probe")
    sp_bm.add_argument("--quant", default="q4_0", choices=["q4_0", "q8_0", "q4_K", "q6_K"])
    sp_bm.add_argument("--isa", default=None, choices=["avx2", "neon", "scalar"])
    sp_bm.add_argument("--m", type=int, default=512)
    sp_bm.add_argument("--k", type=int, default=1024)
    sp_bm.add_argument("--budget", type=int, default=6)
    sp_bm.add_argument("--rounds", type=int, default=6)
    sp_bm.add_argument("--iters", type=int, default=10)
    sp_bm.add_argument("--threads", type=int, default=0, help="Worker threads (0 = auto online cores)")
    sp_bm.add_argument("--cold-pool-mib", type=int, default=0, help="Cold weight buffer rotation pool size in MiB (0 = single buffer)")
    sp_bm.add_argument("--stream-size-mib", type=int, default=64, help="Per-array MiB for empirical STREAM roof probe")
    sp_bm.add_argument("--stream-rounds", type=int, default=7, help="Measured rounds for empirical STREAM roof probe")
    sp_bm.add_argument("--no-stream-roof", action="store_true", help="Skip empirical STREAM roof probe")
    sp_bm.add_argument("--seed", type=int, default=42)
    sp_bm.add_argument("--json-out", default="")
    sp_bm.add_argument("--json", action="store_true")
    sp_bm.set_defaults(func=_cmd_baremetal_cpu)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
