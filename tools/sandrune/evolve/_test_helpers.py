"""Shared test fixtures, SPIR-V builders, and subprocess helpers for evolve/ test suites."""

from __future__ import annotations

import hashlib, json, os, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from tools.sandrune.evolve import bootstrap as bs, device_profiles as dp, flywheel as fw, gf2_layout as gf2
from tools.sandrune.evolve import glsl_emitter as ge, hardware_eval as he, map_elites as me
from tools.sandrune.verify_spirv import cert_checker as cc, event_verifier as ev, spv_constants as sc

REPO_ROOT = Path(__file__).resolve().parents[3]
HAS_GLSLC = ge.find_glslc() is not None


def reject_json_constant(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON token: {tok!r}")


def resign_dict(payload: Dict[str, Any], sha_key: str = "profile_sha256") -> Dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != sha_key}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return {**body, sha_key: hashlib.sha256(raw.encode("utf-8")).hexdigest()}


def sealed_from_profile(prof_or_name: dp.DeviceProfile | str, driver_name: str = "") -> Tuple[Dict[str, Any], dp.DeviceProfile]:
    prof = dp.get_device_profile(prof_or_name) if isinstance(prof_or_name, str) else prof_or_name
    return bs.seal_runtime_profile(fw.raw_probe_from_device_profile(prof, driver_name=driver_name)), prof


def assert_all_in(tc: Any, container: Any, items: Iterable[Any], msg: Any = None) -> None:
    for item in items:
        tc.assertIn(item, container, msg)


def assert_none_in(tc: Any, container: Any, items: Iterable[Any], msg: Any = None) -> None:
    for item in items:
        tc.assertNotIn(item, container, msg)


def assert_all_raise(tc: Any, exc: Any, fn: Callable[..., Any], arg_sets: Iterable[Any], *, unpack: str = "") -> None:
    for item in arg_sets:
        with tc.subTest(case=repr(item)[:60]), tc.assertRaises(exc):
            if unpack == "**":
                fn(**item)
            elif unpack == "*":
                fn(*item)
            else:
                fn(item)


def spv_insn(opcode: int, *operands: int) -> List[int]:
    return [((1 + len(operands)) << 16) | (opcode & 0xFFFF), *operands]


def spv_str_words(text: str) -> List[int]:
    raw = text.encode("utf-8") + b"\x00"
    raw += b"\x00" * ((-len(raw)) % 4)
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _spv_preamble(name: str) -> List[int]:
    insns = (
        (sc.Op.Capability, 1), (sc.Op.ExtInstImport, 1, *spv_str_words("GLSL.std.450")),
        (sc.Op.MemoryModel, 0, 1), (sc.Op.EntryPoint, 5, 2, *spv_str_words(name), 7),
        (sc.Op.ExecutionMode, 2, 17, 1, 1, 1), (sc.Op.Decorate, 7, sc.Decoration.BuiltIn, sc.BuiltIn.GlobalInvocationId),
    )
    return [w for i in insns for w in spv_insn(*i)]


def minimal_spv_bytes(xor_imm: int = 1, name: str = "main") -> bytes:
    insns = (
        (sc.Op.TypeVoid, 3), (sc.Op.TypeFunction, 4, 3), (sc.Op.TypeInt, 5, 32, 0),
        (sc.Op.TypeVector, 6, 5, 3), (sc.Op.TypePointer, 8, sc.StorageClass.Input, 6),
        (sc.Op.Constant, 5, 9, 0), (sc.Op.Constant, 5, 10, xor_imm & 0xFFFFFFFF),
        (sc.Op.Variable, 8, 7, sc.StorageClass.Input), (sc.Op.Function, 3, 2, 0, 4),
        (sc.Op.Label, 11), (sc.Op.BitwiseXor, 5, 12, 9, 10), (sc.Op.Return,), (sc.Op.FunctionEnd,),
    )
    w = _spv_preamble(name) + [x for i in insns for x in spv_insn(*i)]
    return struct.pack(f"<{5 + len(w)}I", sc.SPIRV_MAGIC, 0x00010200, 0x000D0000, 13, 0, *w)


def _ssbo_spv_body(name: str, *, xor_imm: Optional[int], body_insns: Sequence[Tuple[int, ...]], workgroup_var: bool = False, bound: int = 40) -> bytes:
    decs: List[Tuple[int, ...]] = [
        (71, 20, 2), (71, 23, 34, 0), (71, 23, 33, 0), (71, 24, 34, 0), (71, 24, 33, 1), (71, 25, 34, 0), (71, 25, 33, 2),
        (19, 3), (33, 4, 3), (21, 5, 32, 0), (23, 6, 5, 3), (32, 8, 1, 6),
        (22, 19, 32), (30, 20, 19), (32, 21, 12, 20), (32, 22, 12, 19),
    ]
    if workgroup_var:
        decs.append((32, 35, 4, 19))
    decs.append((43, 5, 9, 0))
    decs.append((43, 5, 10, xor_imm & 0xFFFFFFFF) if xor_imm is not None else (43, 19, 36, 0))
    decs += [(59, 8, 7, 1), (59, 21, 23, 12), (59, 21, 24, 12), (59, 21, 25, 12)]
    if workgroup_var:
        decs.append((59, 35, 37, 4))
    decs += [(54, 3, 2, 0, 4), (248, 11)]
    if xor_imm is not None:
        decs.append((sc.Op.BitwiseXor, 5, 12, 9, 10))
    decs += [(65, 22, 26, 23, 9), (61, 19, 27, 26), (65, 22, 28, 24, 9), (61, 19, 29, 28), *body_insns, (253,), (56,)]
    w = _spv_preamble(name) + [x for i in decs for x in spv_insn(*i)]
    return struct.pack(f"<{5 + len(w)}I", sc.SPIRV_MAGIC, 0x00010300, 0x000D0000, bound, 0, *w)


def minimal_matmul_spv_bytes(xor_imm: int = 1, name: str = "main") -> bytes:
    return _ssbo_spv_body(name, xor_imm=xor_imm, bound=33,
                          body_insns=[(133, 19, 30, 27, 29), (129, 19, 31, 30, 27), (65, 22, 32, 25, 9), (62, 32, 31)])


def build_adversarial_spv(*, mode: str) -> bytes:
    bodies = {
        "iadd_const_store": [(65, 22, 32, 25, 9), (128, 5, 30, 9, 9), (62, 32, 36)],
        "fmul_const_store": [(65, 22, 32, 25, 9), (133, 19, 30, 36, 36), (62, 32, 30)],
        "workgroup_no_barrier": [(65, 22, 32, 25, 9), (133, 19, 30, 27, 29), (62, 37, 30), (61, 19, 31, 37), (62, 32, 31)],
    }
    if mode not in bodies:
        raise ValueError(f"Unknown mode {mode!r}")
    return _ssbo_spv_body("main", xor_imm=None, body_insns=bodies[mode], workgroup_var=(mode == "workgroup_no_barrier"))


def patch_spv_opconst(spv_bytes: bytes, *, match_val: Optional[int] = None, new_val: Optional[int] = None) -> bytes:
    words = list(struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes))
    idx = 5
    while idx < len(words):
        op, wc = words[idx] & 0xFFFF, words[idx] >> 16
        if wc == 0:
            break
        if op == 43 and wc == 4 and (match_val is None or words[idx + 3] == match_val):
            words[idx + 3] = (words[idx + 3] ^ 1) if new_val is None else new_val
            return struct.pack(f"<{len(words)}I", *words)
        idx += wc
    raise ValueError(f"OpConstant(match={match_val}) not found in SPIR-V")


def build_valid_proof_cert(*, target_profile: str = "apple_agx_0x6f_coopmat", status: str = "proved") -> Tuple[Dict[str, Any], cc.ArtifactBindings]:
    lp = gf2.WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
    mat, inv, n = lp.matrix, lp.matrix.inverse(), lp.matrix.n_bits
    mask = (1 << n) - 1
    cand_spv, base_spv = minimal_matmul_spv_bytes(xor_imm=mat.rows[0] ^ 1 or 1), minimal_matmul_spv_bytes(xor_imm=0)
    params = {"lane_bits": lp.lane_bits, "warp_size": 32}
    spec_b = json.dumps({"name": "lane_perm_test", "kind": "warp_lane_perm", "params": params}, sort_keys=True, allow_nan=False).encode("utf-8")
    c_sha, b_sha, s_sha = (hashlib.sha256(x).hexdigest() for x in (cand_spv, base_spv, spec_b))
    p_st = "host_guarded" if status == "host_guarded" else ("failed" if status == "failed" else "verified")
    cert: Dict[str, Any] = {
        "schema_version": cc.SCHEMA_VERSION, "cert_id": "gf2::lane_perm_test", "target_profile": target_profile,
        "witness_kind": "gf2_layout", "status": status,
        "artifacts": {"spec_id": "lane_perm_test", "candidate_spv_sha256": c_sha, "baseline_spv_sha256": b_sha,
                      "canonical_spec_sha256": s_sha, "candidate_spv_size_bytes": len(cand_spv), "baseline_spv_size_bytes": len(base_spv)},
        "gf2_layout": {"kind": "warp_lane_perm", "n_bits": n, "rows": list(mat.rows), "inv_rows": list(inv.rows), "claimed_rank": n,
                       "rank_witness": {"pivot_cols": list(range(n)), "row_transform_u": list(inv.rows),
                                        "row_transform_u_inv": list(mat.rows), "rref_rows": [1 << i for i in range(n)]},
                       "xor_gate_cost": mat.xor_gate_cost(), "params": params},
        "bit_domain": {"domain_lo": 0, "domain_hi": n - 1, "declared_demanded_mask": f"0x{mask:x}",
                       "partitions": [{"id": "warp_lanes", "lo": 0, "hi": n - 1, "bitmask": f"0x{mask:x}",
                                       "demanded": True, "role": "demanded_payload", "status": p_st, "witness_ref": "gf2:lane_perm_test:lanes"}]},
        "arithmetic_contract": {"fp16_overflow": "inf_nan", "subnormals": "preserved", "signed_zero": "preserved",
                                "fma_contraction": "allowed", "rounding_mode": "rte",
                                "input_bounds": {"exponent_min": -24, "exponent_max": 15, "max_abs_fp16": 65504.0,
                                                 "min_positive_subnormal_exp": -24, "input_mask": f"0x{mask:08x}", "disallow_nan_inf": True}},
        "witnesses": {"unresolved_items": [], "host_guards": ["runtime_guard_required"] if status == "host_guarded" else [],
                      "failure_reasons": ["intentional_test_failure"] if status == "failed" else [],
                      "gf2_witness_ref": "gf2_layout:exact_enumeration"},
        "metadata": {"source": "test_bootstrap_evolve"},
    }
    bindings = cc.ArtifactBindings("lane_perm_test", target_profile, c_sha, b_sha, s_sha, cand_spv, base_spv, spec_b)
    return cert, bindings


def build_valid_trace(spv_sha256: str) -> ev.KernelTrace:
    loc = ev.SourceLocation("mul_mat_vec_q1_0_pc.comp", 42, 4, 120)
    mev = lambda op, wg, bnd, vn, off, ab, **kw: ev.MemoryEvent(
        op, "storage", wg, 0, 0, bnd, vn, None, off, ab, ab, 0, True, loc, **kw)
    return ev.KernelTrace(
        ev.KernelLaunchConfig("mul_mat_vec_q1_0_pc", "q1_0_sb8", (2, 1, 1), (32, 1, 1), 32),
        [ev.BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 576), ev.BufferBinding(2, "data_d", "float", 4, 4, 256)],
        [], [mev("load", (0, 0, 0), 0, "data_a_sb8", 0, 16, logical_coords={"sb": 0}),
             mev("store", (0, 0, 0), 2, "data_d", 0, 4, owner_lane_id=0),
             mev("store", (1, 0, 0), 2, "data_d", 4, 4, owner_lane_id=0)], spv_sha256=spv_sha256,
    )


def make_cfg(**kw: Any) -> fw.FlywheelConfig:
    base: Dict[str, Any] = dict(op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096, baseline_us=18000.0)
    base.update(kw)
    return fw.FlywheelConfig(**base)


def make_abba_meas(diag: fw.CeilingDiagnosis, *, speedup_pct: float = 20.0, omit_ci: bool = False, **kw: Any) -> fw.AbbaMeasurement:
    factor = 1.0 + speedup_pct / 100.0
    cand_us = diag.baseline_us / factor if factor > 0.0 else diag.baseline_us * 1.5
    ci_lo = kw.pop("ci95_low_pct", None)
    ci_hi = kw.pop("ci95_high_pct", None)
    base: Dict[str, Any] = dict(
        ok=True, baseline_us=diag.baseline_us, candidate_us=cand_us, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True,
        spills=0, reg_count=76, shmem_bytes=4096, stack_bytes=0, nmse=1e-6, max_abs=1e-4, gflops=diag.flops / (cand_us * 1e3),
        ci95_low_pct=None if omit_ci else (round(speedup_pct - 0.8, 2) if ci_lo is None else ci_lo),
        ci95_high_pct=None if omit_ci else (round(speedup_pct + 0.8, 2) if ci_hi is None else ci_hi),
        random_control_speedup_pct=2.0, random_control_completed=True, eval_source="unit_test_replay",
    )
    base.update(kw)
    return fw.AbbaMeasurement(**base)


def make_emitted_stub(genome_id: str = "stub", spv_path: Path = Path("/tmp/fake.spv"), **kw: Any) -> ge.EmittedShader:
    base: Dict[str, Any] = dict(
        genome_id=genome_id, spv_path=spv_path, glsl_path=spv_path.with_suffix(".comp"),
        spec_constants=[128], workgroup_size=(128, 1, 1), wg_denoms=(32, 32, 1),
        target_env="vulkan1.2", glslc_opt=True, spirv_valid=True, validation_msg="ok", stats=None, spv_sha256="a" * 64,
    )
    base.update(kw)
    return ge.EmittedShader(**base)


def make_fg_stub(candidate_id: str = "cand_valid", emitted: Any = None, **kw: Any) -> fw.FormalGateResult:
    base: Dict[str, Any] = dict(
        candidate_id=candidate_id, passed=True, reasons=(), prefilter=None, emitted=emitted, baseline_emitted=emitted,
        cert=None, bindings=None, trace=None, event_cert=None, cert_status="proved", event_status="proved",
        candidate_spv_sha256="a" * 64, baseline_spv_sha256="b" * 64,
    )
    base.update(kw)
    return fw.FormalGateResult(**base)


def make_eval_result(**kw: Any) -> he.EvalResult:
    base: Dict[str, Any] = dict(
        ok=True, parity_ok=True, nmse=1e-6, max_abs=1e-4, max_rel=1e-4, nan_inf=0, reg_count=64, shmem_bytes=4096,
        stack_bytes=0, local_mem_bytes=0, binary_size=4096, median_us=100.0, gflops=500.0, vram_peak_mib=32.0,
        samples_us=(100.0,), error="", spill_count=0, fill_count=0, dispatch_width=32,
    )
    base.update(kw)
    return he.EvalResult(**base)


def make_abba_result(**kw: Any) -> he.AbbaResult:
    base: Dict[str, Any] = dict(
        ok=True, a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True, a_nmse=1e-6, b_nmse=1e-6, max_ab_diff=0.0,
        a_reg_count=64, b_reg_count=60, a_shmem_bytes=4096, b_shmem_bytes=4096, a_median_us=1000.0, b_median_us=900.0,
        a_gflops=100.0, b_gflops=111.1, speedup_pct=11.1, ci95_low_pct=10.0, ci95_high_pct=12.0, vram_peak_mib=10.0,
        error="", a_spill_count=0, b_spill_count=0, a_stack_bytes=0, b_stack_bytes=0, a_dispatch_width=32, b_dispatch_width=32,
    )
    base.update(kw)
    return he.AbbaResult(**base)


def add_hw_win(arch: me.ConstrainedMapElitesArchive, dev: str, op: str, quant: str, m: int, n: int, k: int,
               win_g: Any, spd: float, gflops: float = 240.0, *, budget: int = 20, rnd_spd: float = 0.0,
               eval_source: Optional[str] = None, reg_count: int = 96, shmem_bytes: int = 24960,
               stack_bytes: Optional[int] = 0, extra_receipt: Optional[Dict[str, Any]] = None) -> str:
    rk = me.regime_key(dev, op, quant, m, n, k)
    arch.insert(rk, me.ArchiveEntry(win_g, True, "hardware", gflops, 1000.0, gflops, reg_count, shmem_bytes,
                                    stack_bytes, 1e-6, 0.75, (2, 1, 2), gflops))
    rcpt: Dict[str, Any] = {
        "regime": rk, "device": dev, "quant": quant, "op": op, "eval_kind": "hardware",
        "eval_source": eval_source or f"remote_ssh:{dev}-box:gpu0", "budget": budget,
        "map_elites_best": {"genome": win_g.to_dict(), "gflops": gflops},
        "map_elites_abba": {"ok": True, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True,
                            "speedup_pct": spd, "ci95_low_pct": spd - 0.5, "ci95_high_pct": spd + 0.5},
        "random_search_control": {"completed": True, "evals_used": budget, "budget": budget,
                                  "abba_vs_baseline": {"ok": True, "parity_ok": True, "a_parity_ok": True,
                                                       "b_parity_ok": True, "ab_parity_ok": True, "speedup_pct": rnd_spd}},
    }
    if extra_receipt:
        rcpt.update(extra_receipt)
    arch.abba_receipts[rk] = rcpt
    return rk


def make_raw_m1_probe(**kw: Any) -> bs.RawProbeData:
    base: Dict[str, Any] = dict(
        device_name="Apple M1", vulkan_vendor_id=0x106B, device_type="integrated_gpu", driver_name="MoltenVK",
        api_version="1.4.357", max_workgroup_size=1024, min_subgroup_size=4, max_subgroup_size=32, warp_size=32,
        max_shmem_bytes=32768, broadcast_tg_sram=True, sm_count=8, int_dot_product=True, fp16_support=True,
        peak_bw_gbs=38.4, peak_fp16_tflops=0.5, uma=True, cpu_arch="arm64", cpu_isa="neon", cpu_cores=8,
    )
    base.update(kw)
    return bs.RawProbeData(**base)


def make_rdna_probe(device_name: str, **kw: Any) -> bs.RawProbeData:
    base: Dict[str, Any] = dict(
        device_name=device_name, vulkan_vendor_id=0x1002, driver_name="radv", min_subgroup_size=32, max_subgroup_size=64,
        warp_size=64, max_shmem_bytes=65536, coopmat_support=False, int_dot_product=True, fp16_dot2=True,
        fp16_support=True, peak_bw_gbs=88.0, peak_fp16_tflops=3.2, sm_count=8,
    )
    base.update(kw)
    return bs.RawProbeData(**base)


def git_apply_check(patch_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "apply", "--check", str(patch_path)], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)


def export_and_check(tc: Any, arch: me.ConstrainedMapElitesArchive, export_fn: Callable[..., Any], **kw: Any) -> str:
    with tempfile.TemporaryDirectory() as td:
        ap, pp = Path(td) / "a.json", Path(td) / "p.patch"
        arch.save(ap)
        export_fn(ap, pp, **kw)
        chk = git_apply_check(pp)
        tc.assertEqual(chk.returncode, 0, chk.stderr)
        return pp.read_text(encoding="utf-8")


def run_py_mod(module: str, *args: str, env_extra: Optional[Dict[str, str]] = None, timeout: Optional[int] = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), **(env_extra or {})}
    return subprocess.run([sys.executable, "-m", module, *args], cwd=str(REPO_ROOT), env=env,
                          capture_output=True, text=True, check=False, timeout=timeout)


def compile_cpp(src: Path, out: Path, *, flags: Sequence[str] = (), link_dl: bool = True, cxx: Optional[str] = None) -> subprocess.CompletedProcess[str]:
    compiler = cxx or shutil.which("g++") or shutil.which("clang++") or "g++"
    return subprocess.run([compiler, "-std=c++17", *flags, str(src), *(("-ldl",) if link_dl else ()), "-o", str(out)],
                          capture_output=True, text=True, check=False)
