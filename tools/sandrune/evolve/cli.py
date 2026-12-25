"""Command-line interface for Sandrune-Evolve GF(2) & Constrained MAP-Elites engine."""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..bench_memory_roof import DEFAULT_MAX_RECEIPT_AGE_HOURS, has_small_vulkan_cold_evidence, load_independent_roof, validate_generated_at
from .bootstrap import REFERENCE_PROBES, _reject_json_constant, canonical_json_dumps, discover_evolve_target, load_sealed_profile, run_bootstrap
from .device_profiles import DEVICE_PROFILES, get_device_profile, matches_roof_device, normalize_device_name, normalize_device_uuid
from .gf2_layout import CuTeSwizzle, GeneralShearGF2, GF2Matrix, WarpLanePermGF2, simulate_shmem_bank_conflicts, verify_layout_bijection_and_bounds
from .glsl_emitter import emit_and_compile
from .hardware_eval import assert_safe_target, estimate_vram_mib, run_remote_z3_proofs
from .kernel_space import KernelGenome, baseline_genome, is_falsified_on_device
from .map_elites import DEFAULT_ARCHIVE_PATH, ConstrainedMapElitesArchive, run_evolution_campaign, run_static_prefilter_sweep
from .static_prefilter import static_prefilter
from .unified_gate import AdmissionVerdict, admit_evolved_candidate, unified_gate_json

DEFAULT_RECEIPTS_DIR = Path(__file__).resolve().parent / "receipts"
DEFAULT_Z3_RECEIPT_PATH = DEFAULT_RECEIPTS_DIR / "z3_gf2_proofs.json"

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)

def _collect_archive_gf2_specs(archive: ConstrainedMapElitesArchive) -> List[Dict[str, Any]]:
    specs_by_key: Dict[str, Dict[str, Any]] = {}
    def _add(name: str, mat: GF2Matrix, mr: Optional[int] = None, mc: Optional[int] = None, cb: Optional[int] = None, fe: int = 1) -> None:
        key = f"{mat.n_bits}:{','.join(str(x) for x in mat.rows)}:{mr}:{mc}:{cb}:{fe}"
        if key not in specs_by_key:
            specs_by_key[key] = {"name": name, "n_bits": mat.n_bits, "rows": list(mat.rows), "inv_rows": list(mat.inverse().rows), "max_rows": mr, "max_cols": mc, "col_bits": cb, "frag_elems": fe}
    for name, mat, mr, mc, cb, fe in (
        ("cute_swizzle_3_0_1_64x32", CuTeSwizzle(3, 0, 1, 6, 4).to_matrix(), 64, 16, 4, 1),
        ("cute_swizzle_coopmat_a_1_3_4_128x64", CuTeSwizzle(1, 3, 4, 7, 5).to_matrix(), 128, 32, 5, 8),
        ("cute_swizzle_coopmat_b_1_4_4_64x128", CuTeSwizzle(1, 4, 4, 6, 7).to_matrix(), 64, 128, 7, 16),
        ("lane_perm_xor_0_2_w32", WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2).matrix, 1, 32, 5, 1),
        ("lane_perm_xor_1_3_w32", WarpLanePermGF2.xor_swap_groups(5, 1, 1, 3).matrix, 1, 32, 5, 1),
    ):
        _add(name, mat, mr, mc, cb, fe)
    def _collect(g: KernelGenome, tag: str = "") -> None:
        pfx, is_rm = (f"{g.device_profile}_{tag}" if tag else g.device_profile), (g.op == "mul_mm_cm1" and g.b_row_major == 1)
        for side, swz, mr, mc, lmr, lmc, frag in (("a", g.swizzle_a, g.bm, g.bk // 2, g.bm, g.bk, max(1, g.tk // 2) if g.op == "mul_mm_cm1" else 1), ("b", g.swizzle_b, g.bk if is_rm else g.bn, g.bn if is_rm else g.bk // 2, g.bk if is_rm else g.bn, g.bn if is_rm else g.bk, max(1, g.tn) if is_rm else 1)):
            if swz is not None and (isinstance(swz, GeneralShearGF2) or swz.b_bits > 0) and not (mat := swz.to_matrix()).is_identity():
                _add(f"{pfx}_{g.op}_swz_{side}_{swz.b_bits}_{swz.m_base}_{swz.s_shift}_{lmr}x{lmc}" if isinstance(swz, CuTeSwizzle) else f"{pfx}_shear_{side}_{lmr}x{lmc}", mat, mr, mc, swz.col_bits, frag)
        if g.lane_perm is not None and not g.lane_perm.matrix.is_identity():
            _add(f"{pfx}_lane_perm_w{g.warp_size}_r{'_'.join(str(x) for x in g.lane_perm.matrix.rows)}", g.lane_perm.matrix, 1, g.warp_size, g.lane_perm.lane_bits, 1)
    for grid in archive.regimes.values():
        for ent in grid.values():
            _collect(ent.genome)
    for rcpt in archive.abba_receipts.values():
        for lbl, gd in (("base", (rcpt.get("baseline") or {}).get("genome")), ("me", (rcpt.get("map_elites_best") or {}).get("genome")), ("rnd", (rcpt.get("random_search_control") or {}).get("best_genome"))):
            if gd:
                _collect(KernelGenome.from_dict(gd), lbl)
    return list(specs_by_key.values())

def _run_and_save_z3_proofs(archive: ConstrainedMapElitesArchive, out_path: Path) -> Dict[str, Any]:
    z3_summary = run_remote_z3_proofs(_collect_archive_gf2_specs(archive))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(z3_summary, indent=2, allow_nan=False), encoding="utf-8")
    passed = sum(1 for r in z3_summary["results"] if r["bijection_unsat"] and r["inverse_unsat"] and r.get("bounds_unsat", True) and r.get("frag_contiguity_unsat", True))
    print(f"REMOTE Z3 GF(2) PROOFS: {passed}/{len(z3_summary['results'])} all_passed={z3_summary['all_passed']} -> {out_path}")
    return z3_summary

def _cmd_self_test(_args: argparse.Namespace) -> int:
    tur, agx = get_device_profile("nvidia_turing"), get_device_profile("apple_agx_m1")
    lin, swz, swz3 = CuTeSwizzle(0, 0, 0, 5, 5), CuTeSwizzle(5, 0, 0, 5, 5), CuTeSwizzle(3, 0, 1, 5, 5)
    rep_lin, rep_swz, rep_swz3 = [simulate_shmem_bank_conflicts(s, tur, 32, 32, 32, 4, vec_elems=1) for s in (lin, swz, swz3)]
    _require(rep_lin.read_conflicts > 0, "Expected linear PAD=0 bank conflicts on NVIDIA Turing")
    _require(rep_swz.read_conflicts == 0 and rep_swz.write_conflicts == 0, "Expected CuTeSwizzle(5,0,0) to eliminate conflicts")
    _require(rep_swz3.read_conflicts < rep_lin.read_conflicts, "Expected CuTeSwizzle(3,0,1) to reduce conflicts")
    _require(verify_layout_bijection_and_bounds(swz, use_z3=False).passed, "CuTeSwizzle(5,0,0) bijection check failed")
    _require(verify_layout_bijection_and_bounds(swz3, use_z3=False).passed, "CuTeSwizzle(3,0,1) bijection check failed")
    _require(is_falsified_on_device(replace(baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336), swizzle_a=CuTeSwizzle(1, 3, 4, 7, 5), origin="bad_agx_test"), agx) is not None, "AGX swizzle falsification rule failed")
    for bad_host in ("blocked-host", "localhost", "127.0.0.1", ""):
        try:
            assert_safe_target(bad_host, 1)
            raise RuntimeError(f"Expected target guard failure for {bad_host}")
        except RuntimeError:
            pass  # expected rejection for forbidden/loopback host
    _require(estimate_vram_mib("mul_mm_cm1", "q4_K", 4096, 512, 14336) < 150.0, "Q4_K VRAM estimate exceeded 150 MiB")
    _require(estimate_vram_mib("mul_mm_cm1", "f16", 4096, 512, 14336) > 150.0, "F16 VRAM estimate unexpectedly below 150 MiB")
    smoke_ok = 0
    for name, prof in DEVICE_PROFILES.items():
        if prof.driver_backend == "apple_metal":
            from .msl_emitter import emit_msl
            for op in ("mul_mm_scalar", "mul_mat_vec_fp"):
                emit_msl(KernelGenome(op, "f16", name))
            continue
        pairs = ([("mul_mm_cm1", "q4_K", 4096, 512, 14336), ("mul_mat_vecq", "q8_0", 4096, 1, 14336)] if prof.coopmat_support else [("mul_mm_scalar", "q4_K", 4096, 512, 14336), ("mul_mat_vec_fp", "f16", 4096, 1, 14336)] if prof.is_cpu else [("mul_mm_scalar", "q4_K", 4096, 512, 14336), ("mul_mat_vecq", "q8_0", 4096, 1, 14336)])
        for op, qt, m, n, k in pairs:
            g = baseline_genome(prof, op, qt, m, n, k)
            v = static_prefilter(g, prof, m, n, k, compile_spirv=True, require_zero_spills=not (prof.is_intel and not prof.coopmat_support and op == "mul_mm_scalar"))
            _require(v.passed, f"Prefilter failed on {name}/{op}/{qt}: {v.reason}")
            em = v.emitted if v.emitted is not None else emit_and_compile(g, prof)
            _require(em.spirv_valid, f"SPIR-V invalid on {name}/{op}/{qt}: {em.validation_msg}")
            smoke_ok += 1
    print(f"SELF-TEST PASS: bank_conflicts(lin={rep_lin.read_conflicts} -> swz={rep_swz.read_conflicts}), agx_guard=OK, fleet_guard=OK, profiles={len(DEVICE_PROFILES)}/{len(DEVICE_PROFILES)}, spirv_validated={smoke_ok}")
    return 0

def _cmd_prefilter_sweep(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive)
    archive = ConstrainedMapElitesArchive.load(archive_path) if archive_path.is_file() and not args.fresh else ConstrainedMapElitesArchive()
    dev_names = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else [n for n, p in DEVICE_PROFILES.items() if p.driver_backend != "apple_metal"]
    for dev_name in dev_names:
        prof = get_device_profile(dev_name)
        if prof.driver_backend == "apple_metal":
            raise ValueError("SPIR-V sweep requires Vulkan. Use evolve --backend metal for MSL")
        regimes = ([("mul_mm_cm1", "q4_K", 4096, 512, 14336), ("mul_mm_cm1", "q4_K", 4096, 32, 14336), ("mul_mm_cm1", "q8_0", 4096, 512, 14336), ("mul_mat_vecq", "q4_K", 4096, 1, 14336), ("mul_mat_vecq", "q8_0", 4096, 1, 14336)] if prof.coopmat_support else [("mul_mm_scalar", "q4_K", 4096, 512, 14336), ("mul_mat_vec_fp", "q4_0", 4096, 1, 14336), ("mul_mat_vec_fp", "f16", 4096, 1, 14336)] if prof.is_cpu else [("mul_mm_scalar", "q4_K", 4096, 64, 4096), ("mul_mat_vecq", "q4_K", 4096, 1, 14336), ("mul_mat_vecq", "q8_0", 4096, 1, 14336)]) + ([] if prof.is_cpu else [("mul_mat_vec_fp", "f16", 4096, 1, 14336)])
        for op, qt, m, n, k in regimes:
            res = run_static_prefilter_sweep(archive, prof, op, qt, m=m, n=n, k=k, compile_spirv=(not args.no_spirv))
            print(f"SWEEP {res['regime']}: cands={res['total_candidates']} passed={res['prefilter_passed']} cells={res['archive_cells']}")
    archive.save(archive_path)
    if args.z3_remote and not _run_and_save_z3_proofs(archive, DEFAULT_Z3_RECEIPT_PATH)["all_passed"]:
        return 1
    print(f"Saved multi-vendor archive ({len(archive.regimes)} regimes) to {archive_path}")
    return 0

def _ceiling_report(receipt: Dict[str, Any], roof: Optional[Dict[str, Any]], backend: str, max_receipt_age_hours: float = DEFAULT_MAX_RECEIPT_AGE_HOURS) -> Dict[str, Any]:
    from .flywheel import diagnose_ceiling_gap
    from .glsl_emitter import mul_mm_b_type
    res: Dict[str, Any] = {"ceiling_proven": False, "calibration_status": "uncalibrated_no_independent_roof", "roof_verdict": "uncalibrated", "floor_met": False, "goal_met": False}
    if roof is None:
        return res
    if receipt.get("admitted") is False:
        return {**res, "calibration_status": "uncalibrated_candidate_not_admitted"}
    validate_generated_at(roof, max_receipt_age_hours)
    res["roof_sha256"] = hashlib.sha256(canonical_json_dumps(roof).encode("ascii")).hexdigest()
    res["calibration_status"] = "uncalibrated_missing_candidate_evidence"
    pair, best = receipt.get("map_elites_abba") or {}, receipt.get("map_elites_best") or {}
    if receipt.get("eval_kind") != "hardware" or best.get("feasible") is not True or best.get("eval_kind") != "hardware" or any(pair.get(k) is not True for k in ("ok", "a_parity_ok", "b_parity_ok", "ab_parity_ok")):
        return res
    device = roof["device"]
    try:
        profile = get_device_profile(receipt["device"])
    except KeyError:
        return {**res, "calibration_status": "uncalibrated_unknown_profile"}
    if receipt.get("backend") != backend or roof.get("backend") != backend or (profile.driver_backend == "apple_metal") != (backend == "metal"):
        return {**res, "calibration_status": "uncalibrated_backend_mismatch"}
    if not matches_roof_device(profile, device):
        return {**res, "calibration_status": "uncalibrated_profile_device_mismatch"}
    pn, pu, metal = pair.get("device_name"), pair.get("device_uuid"), backend == "metal"
    if not isinstance(pn, str) or not isinstance(pu, str) or pair.get("timing_source") != "gpu_timestamp" or normalize_device_name(pn, metal=metal) != normalize_device_name(device["name"], metal=metal) or normalize_device_uuid(pu) != normalize_device_uuid(device["device_uuid"]):
        return {**res, "calibration_status": "uncalibrated_device_mismatch"}
    validate_generated_at(pair, max_receipt_age_hours)
    g, (m, n, k) = KernelGenome.from_dict(best["genome"]), map(int, receipt["regime"].split("|")[-1].split("x"))
    if (g.device_profile, g.op, g.quant_type) != (profile.name, receipt["op"], receipt["quant"]):
        raise ValueError("campaign genome mismatch")
    pool = pair.get("candidate_cold_pool_bytes")
    if metal:
        from .metal_campaign import baseline_metal_genome, invocation_fields, verify_binding
        verify_binding(pair, invocation_fields(baseline_metal_genome(profile, g.op, g.quant_type), g, m, n, k, receipt["seed"]))
        if pair.get("throttled") is not False or pair.get("low_power") is not False:
            return res
        pool = pair.get("cold_pool_bytes")
    measured_cold = pair.get("cache_assisted") is False or (backend == "vulkan" and has_small_vulkan_cold_evidence(roof))
    diag = diagnose_ceiling_gap(profile, g.op, g.quant_type, m, n, k, pair["b_median_us"], roof_receipt=roof, max_receipt_age_hours=max_receipt_age_hours, samples_us=pair.get("samples_b_us", ()), cold_pool_bytes=pool if measured_cold else None, fp16_accumulation=bool(g.f16acc), activation_type=mul_mm_b_type(g, profile))
    return {**res, **{k_d: getattr(diag, k_d) for k_d in ("ceiling_proven", "calibration_status", "roof_verdict", "floor_met", "goal_met")}, "ceiling_diagnosis": diag.to_dict()}

def _native_archive_path() -> Path:
    return (Path(r) if (r := os.environ.get("XDG_STATE_HOME")) else Path.home() / ".local" / "state") / "sandrune" / "evolve.json"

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
        backend, index, target = discover_evolve_target(args.backend, device_name=args.device, gpu_index=args.gpu_index)
    if backend == "cpu" and args.roof_receipt:
        raise ValueError("CPU campaigns measure their own STREAM roof")
    roof = load_independent_roof(args.roof_receipt, backend, args.max_receipt_age_hours) if args.roof_receipt else None
    args.gpu_index = index if index is not None else (roof["device"]["index"] if roof else 0)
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
        receipt = search_baremetal_cpu_kernels(args.quant, m=args.m, k=args.k, budget=args.budget, rounds=max(7, args.rounds), iters_per_sample=args.iters, seed=args.seed, cold_pool_mib=args.cold_pool_mib or 0, stream_rounds=max(7, args.rounds))
        print(json.dumps({**receipt, "backend": "cpu"}, indent=2, allow_nan=False))
        return 0
    archive_path = Path(args.archive) if args.archive else (DEFAULT_ARCHIVE_PATH if args.device else _native_archive_path())
    archive = ConstrainedMapElitesArchive.load(archive_path)
    if backend == "cuda":
        from .cuda_campaign import run_cuda_campaign
        if args.profile:
            from ..bench_cuda_roof import discover_device
            selected = discover_device(args.gpu_index)
            if not matches_roof_device(target, {**selected, "vendor_id": 0x10DE, "driver_name": "cuda"}):
                raise ValueError("Live CUDA device does not match the sealed profile")
            target = selected
        receipt = run_cuda_campaign(archive, target, args, roof=roof)
    elif backend == "metal":
        from .metal_campaign import run_metal_campaign
        profile = target if (args.profile or not isinstance(target, tuple)) else target[0]
        if not args.profile and isinstance(target, tuple):
            roof = roof or target[1]
        if args.cold_pool_mib is None:
            args.cold_pool_mib = 128
        receipt = run_metal_campaign(archive, profile, args, roof["device"]["device_uuid"] if roof else None)
        if roof:
            receipt["roof"] = roof
    else:
        with tempfile.TemporaryDirectory(prefix="sandrune-vulkan-") as temp:
            binary = None
            if args.device is None and (not args.profile or not os.environ.get("SANDRUNE_EVOLVE_HOST")):
                if (compiler := shutil.which("c++")) is None:
                    raise RuntimeError("Local Vulkan evaluation requires a C++ compiler")
                binary = Path(temp) / "vk_runner"
                subprocess.run([compiler, "-O2", "-std=c++17", str(Path(__file__).with_name("vk_runner.cpp")), "-ldl", "-o", str(binary)], check=True, timeout=180)
            receipt = run_evolution_campaign(archive=archive, profile=target, op=args.op, quant_type=args.quant, m=args.m, n=args.n, k=args.k, budget=args.budget, gpu_index=args.gpu_index, seed=args.seed, compare_random=not args.no_random, iters=args.iters, rounds=args.rounds, abba_rounds=args.abba_rounds, archive_path=archive_path, local_runner=binary, max_vram_mib=args.max_vram_mib, cold_pool_mib=args.cold_pool_mib if args.cold_pool_mib is not None else (roof["config"]["size_mib"] if roof else 0), certify=roof is not None or binary is not None)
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
        best, campaign = archive.best_entry(rkey), archive.abba_receipts.get(rkey, {})
        if best is None or campaign.get("regime") != rkey or (campaign.get("map_elites_best") or {}).get("genome") != best.to_dict()["genome"]:
            campaign = {}
        print(json.dumps({"regime": rkey, **_ceiling_report(campaign, roof, args.backend, args.max_receipt_age_hours)}, sort_keys=True))
        cells = len(archive.populated_entries(rkey))
        if best is None:
            print(f"  {rkey}: cells={cells} no feasible elite")
            continue
        g = best.genome
        geom = f"bm={g.bm} bn={g.bn} bk={g.bk} wm={g.wm} wn={g.wn} pad={g.shmem_pad} u4={g.use_uvec4_q4k_a}" if g.op.startswith("mul_mm") else f"bs={g.block_size} rows={g.num_rows} red={g.reduction} ku={g.k_unroll} hoist={g.use_hoist}"
        print(f"  {rkey}: kind={best.eval_kind} cells={cells} occ={best.occupancy:.2f} regs={best.reg_count} shmem={best.shmem_bytes} fit={best.fitness:.2f} ({geom})")
        if rcpt := archive.abba_receipts.get(rkey):
            me, rnd = rcpt.get("map_elites_abba"), (rcpt.get("random_search_control") or {}).get("abba_vs_baseline") or {}
            ci = f"[{me['ci95_low_pct']:.1f}%, {me['ci95_high_pct']:.1f}%]" if me else "N/A"
            print(f"     ABBA vs baseline: {(me['speedup_pct'] if me else 0.0):+.2f}% CI95={ci} | Random Search best: {rnd.get('speedup_pct', 0.0):+.2f}%")
    return 0

def _cmd_verify_z3(args: argparse.Namespace) -> int:
    return 0 if _run_and_save_z3_proofs(ConstrainedMapElitesArchive.load(Path(args.archive)), Path(args.out)).get("all_passed", False) else 1

def _cmd_export_patch(args: argparse.Namespace) -> int:
    from .export_patch import DEFAULT_INTEL_PATCH_PATH, DEFAULT_PATCH_PATH, export_intel_gen9_patch, export_turing_patch
    intel = args.device == "intel_uhd_gen9"
    print(f"Exported localized patch to {(export_intel_gen9_patch if intel else export_turing_patch)(archive_path=Path(args.archive), out_patch=Path(args.out) if args.out else (DEFAULT_INTEL_PATCH_PATH if intel else DEFAULT_PATCH_PATH))}")
    return 0

def _cmd_verify_kill_gate(args: argparse.Namespace) -> int:
    from .verify_kill_gate import DEFAULT_INTEL_PATCH_PATH, DEFAULT_INTEL_RECEIPT_PATH, DEFAULT_PATCH_PATH, DEFAULT_RECEIPT_PATH, run_intel_kill_gate_verification, run_kill_gate_verification
    intel = args.device == "intel_uhd_gen9"
    receipt = (run_intel_kill_gate_verification if intel else run_kill_gate_verification)(patch_path=Path(args.patch) if args.patch else (DEFAULT_INTEL_PATCH_PATH if intel else DEFAULT_PATCH_PATH), receipt_path=Path(args.receipt) if args.receipt else (DEFAULT_INTEL_RECEIPT_PATH if intel else DEFAULT_RECEIPT_PATH), skip_build=args.skip_build)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt.get("kill_gate_passed", False) else 1

def _cmd_bootstrap(args: argparse.Namespace) -> int:
    try:
        res = run_bootstrap(probe_json=args.probe_json, backend=args.backend, fixture=args.fixture, out_profile=args.out_profile, verify_profile=args.verify_profile, cpu_arch=args.cpu_arch)
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(canonical_json_dumps({"verified": False, "error": str(exc)}, indent=2) if args.json else f"BOOTSTRAP ERROR: {exc}")
        return 1
    if args.json:
        print(canonical_json_dumps({k: v for k, v in res.items() if args.include_sealed or k != "sealed_payload"}, indent=2))
        return 0
    if res["mode"] == "verify":
        print(f"VERIFIED {res['profile_path']} | version={res['profile_version']} | sha256={res['profile_sha256'][:16]}... | gpu={res['gpu_profile']} | cpu={res['cpu_island']} | winner={res['overall_winner']}")
        return 0
    gpu_p, cpu_p, arb = res["gpu_profile"], res["cpu_fallback_profile"], res["arbitration"]
    print(f"=== SANDRUNES ZERO-KNOWLEDGE BOOTSTRAP ({res['source']}) ===\nProfile Name   : {gpu_p['name']} (vendor={gpu_p['vendor']}, arch={gpu_p['arch']})\nCPU Fallback   : {cpu_p['name']} (bw={cpu_p['peak_bw_gbs']:.1f} GB/s, fp16={cpu_p['peak_fp16_tflops']:.3f} TFLOPS)\nOverall Winner : {arb['overall_winner']} (cpu_fallback_active={arb['cpu_fallback_active']})")
    for rname, rdata in arb["regimes"].items():
        print(f"  {rname:14s}: winner={rdata['winner']} (gpu={rdata['gpu_score']:.3f}, cpu={rdata['cpu_score']:.3f}, occ={rdata['gpu_occupancy']:.2f})")
    print(f"Profile SHA256 : {res['profile_sha256']}" + (f"\nSealed Saved   : {res['out_profile']}" if res["out_profile"] else ""))
    return 0

def _cmd_unified_gate(args: argparse.Namespace) -> int:
    from ..verify_spirv.cert_checker import ArtifactBindings
    if (prof_arg := str(args.profile)) in DEVICE_PROFILES:
        bp = get_device_profile(prof_arg)
        authorized, default_island = {bp.name: bp}, bp.name
    else:
        gpu_p, cpu_p, _, _, _ = load_sealed_profile(prof_arg)
        authorized, default_island = {cpu_p.name: cpu_p, **({} if gpu_p.is_cpu else {gpu_p.name: gpu_p})}, (cpu_p.name if gpu_p.is_cpu else gpu_p.name)
    target_island = args.island or default_island
    def _emit(v: AdmissionVerdict) -> int:
        if args.json:
            print(unified_gate_json(v, indent=2))
        else:
            sol = f"SOL={v.sol_score.sol_pct:.2f}% ({v.sol_score.bound_regime})" if v.sol_score else "SOL=N/A"
            print(f"[{'ADMITTED' if v.admitted else 'REJECTED'}] {v.candidate_id} island={v.island} {sol} cert={v.cert_status} event={v.event_status}" + "".join(f"\n  - {r}" for r in v.reasons))
        return 0 if v.admitted else 1
    if target_island not in authorized:
        return _emit(AdmissionVerdict(False, str(args.candidate_id), target_island, str(args.shape_regime), (f"unauthorized_island:{target_island}",), "skipped", "skipped", None, None, None, None))
    cert = json.loads(Path(args.cert).read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    bindings = None
    if args.candidate_spv:
        if not (spv_path := Path(args.candidate_spv)).is_file():
            err_msg = f"candidate_spv_not_found:{spv_path}"
            print(json.dumps({"admitted": False, "reasons": [err_msg]}, sort_keys=True) if args.json else f"[REJECTED] {args.candidate_id}: {err_msg}")
            return 1
        bindings = ArtifactBindings(target_profile=args.expected_cert_profile, candidate_spv_bytes=spv_path.read_bytes())
    return _emit(admit_evolved_candidate(candidate_id=args.candidate_id, island=target_island, shape_regime=args.shape_regime, kernel_family=args.kernel_family, profile=authorized[target_island], cert=cert, trace=trace, measured_us=args.measured_us, bytes_moved=args.bytes_moved, flops=args.flops, baseline_us=args.baseline_us, spills=args.spills, max_allowed_spills=args.max_allowed_spills, compiler_ok=bool(args.compiler_ok), numerical_pass=bool(args.numerical_pass), non_regression_pass=bool(args.non_regression_pass), bindings=bindings, expected_cert_profile=args.expected_cert_profile))

def _cmd_baremetal_cpu(args: argparse.Namespace) -> int:
    from .baremetal_cpu_eval import search_baremetal_cpu_kernels
    report = search_baremetal_cpu_kernels(args.quant, isa=args.isa, m=args.m, k=args.k, budget=args.budget, rounds=args.rounds, iters_per_sample=args.iters, threads=args.threads, cold_pool_mib=args.cold_pool_mib, seed=args.seed, measure_stream_roof=(not args.no_stream_roof), stream_size_mib=args.stream_size_mib, stream_rounds=args.stream_rounds)
    if args.json_out:
        op = Path(args.json_out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        roof_s = f" dram_roof={report['empirical_dram_roof_gbps']:.2f}GB/s pct_roof={report['pct_stream_roof']:.1f}% cal={report['calibration_status']}" if (report.get("empirical_dram_roof_gbps") is not None and report.get("pct_stream_roof") is not None) else ""
        print(f"BAREMETAL_CPU_EVOLVE quant={report['quant_type']} isa={report['isa']} threads={report['threads']} aa_noise={report['noise_floor_pct']:.2f}% best_id={report['best_genome_id']} best_gbps={report['best_gbps']:.2f}GB/s speedup={report['best_speedup_pct']:+.2f}% admitted={report['winner_admitted']}{roof_s}")
    return 0

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m tools.sandrune.evolve", description="Sandrune-Evolve GF(2) + Constrained MAP-Elites engine")
    sub = p.add_subparsers(dest="subcommand", required=True)
    shared_roof: Tuple[Tuple[str, Dict[str, Any]], ...] = (("--profile", dict(type=Path)), ("--max-receipt-age-hours", dict(type=float, default=DEFAULT_MAX_RECEIPT_AGE_HOURS)), ("--roof-receipt", dict(type=Path)))
    F, T = dict(action="store_true"), dict(action="store_true", default=False)
    for name, aliases, help_s, fn, arg_specs in (
        ("self-test", (), "Run local GF(2), prefilter, fleet-guard, and SPIR-V validation self-tests", _cmd_self_test, ()),
        ("prefilter-sweep", (), "Run multi-vendor static + GF(2) prefilter sweep across all profiles", _cmd_prefilter_sweep, (("--archive", dict(default=str(DEFAULT_ARCHIVE_PATH))), ("--devices", dict(default="")), ("--fresh", F), ("--no-spirv", F), ("--z3-remote", F))),
        ("evolve", (), "Run live constrained MAP-Elites + equal-budget random search campaign", _cmd_evolve, (("--archive", dict(type=Path)), ("--backend", dict(choices=("auto", "cuda", "metal", "vulkan", "cpu"), default="auto")), ("--device", {}), ("--op", {}), ("--quant", {}), ("--m", dict(type=int)), ("--n", dict(type=int)), ("--k", dict(type=int)), ("--budget", dict(type=int, default=16)), ("--gpu-index", dict(type=int)), ("--max-vram-mib", dict(type=int, default=128)), ("--roof-size-mib", dict(type=int)), ("--cold-pool-mib", dict(type=int)), ("--metal-runner", dict(type=Path)), ("--seed", dict(type=int, default=42)), ("--iters", dict(type=int, default=10)), ("--rounds", dict(type=int, default=5)), ("--abba-rounds", dict(type=int, default=11)), ("--no-random", F), *shared_roof)),
        ("archive-report", (), "Summarize populated archive and ABBA receipts", _cmd_archive_report, (("--archive", dict(type=Path)), ("--backend", dict(choices=("metal", "vulkan"), default="vulkan")), *shared_roof)),
        ("export-patch", (), "Export localized C++/GLSL patch from winning archive entries", _cmd_export_patch, (("--device", dict(default="nvidia_turing", choices=["nvidia_turing", "intel_uhd_gen9"])), ("--archive", dict(default=str(DEFAULT_ARCHIVE_PATH))), ("--out", dict(default="")))),
        ("verify-z3", (), "Run remote Z3 4-theorem proofs over all archive + control GF(2) layouts", _cmd_verify_z3, (("--archive", dict(default=str(DEFAULT_ARCHIVE_PATH))), ("--out", dict(default=str(DEFAULT_Z3_RECEIPT_PATH))))),
        ("verify-kill-gate", (), "Apply patch to remote /tmp sandbox, build test-backend-ops, and run Kill Gate verification", _cmd_verify_kill_gate, (("--device", dict(default="nvidia_turing", choices=["nvidia_turing", "intel_uhd_gen9"])), ("--patch", dict(default="")), ("--receipt", dict(default="")), ("--skip-build", F))),
        ("bootstrap", (), "Zero-knowledge unseen-chip bootstrap + CPU NEON/AVX2 fallback arbitration", _cmd_bootstrap, (("--backend", dict(choices=["auto", "cuda", "metal", "vulkan", "cpu"], default="auto")), ("--probe-json", dict(default=None)), ("--fixture", dict(default=None, choices=sorted(REFERENCE_PROBES))), ("--out-profile", dict(default=None)), ("--verify-profile", dict(default=None)), ("--cpu-arch", dict(default=None, choices=["auto", "neon", "avx2", "avx512", "sse4_2", "scalar"])), ("--json", F), ("--include-sealed", F))),
        ("unified-gate", ("unified-evolve",), "Run unified cert+event+SOL fail-closed candidate admission gate", _cmd_unified_gate, (("--profile", dict(required=True)), ("--cert", dict(required=True)), ("--trace", dict(required=True)), ("--measured-us", dict(type=float, required=True)), ("--bytes-moved", dict(type=float, required=True)), ("--flops", dict(type=float, required=True)), ("--baseline-us", dict(type=float, default=None)), ("--candidate-id", dict(default="cli_candidate")), ("--island", dict(default="")), ("--shape-regime", dict(default="default")), ("--kernel-family", dict(default="evolved_kernel")), ("--spills", dict(type=int, default=0)), ("--max-allowed-spills", dict(type=int, default=0)), ("--compiler-ok", T), ("--numerical-pass", T), ("--non-regression-pass", T), ("--candidate-spv", dict(default=None)), ("--expected-cert-profile", dict(default=None)), ("--json", F))),
        ("baremetal-cpu", (), "Run multi-threaded hardware-SIMD bare-metal CPU micro-kernel evolution + STREAM roof probe", _cmd_baremetal_cpu, (("--quant", dict(default="q4_0", choices=["q4_0", "q8_0", "q4_K", "q6_K"])), ("--isa", dict(default=None, choices=["avx2", "neon", "scalar"])), ("--m", dict(type=int, default=512)), ("--k", dict(type=int, default=1024)), ("--budget", dict(type=int, default=6)), ("--rounds", dict(type=int, default=6)), ("--iters", dict(type=int, default=10)), ("--threads", dict(type=int, default=0)), ("--cold-pool-mib", dict(type=int, default=0)), ("--stream-size-mib", dict(type=int, default=64)), ("--stream-rounds", dict(type=int, default=7)), ("--no-stream-roof", F), ("--seed", dict(type=int, default=42)), ("--json-out", dict(default="")), ("--json", F))),
    ):
        sp = sub.add_parser(name, aliases=list(aliases), help=help_s)
        for flag, kw in arg_specs:
            sp.add_argument(flag, **kw)
        sp.set_defaults(func=fn)
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
