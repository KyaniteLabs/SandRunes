"""Autonomous closed-loop SandRunes-Evolve flywheel controller.

Usage:
  python3 -m tools.sandrune.evolve.flywheel --self-test --json
"""
from __future__ import annotations

import argparse, hashlib, math, random, statistics, subprocess, sys, tempfile
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import bench_memory_roof as roof
from ..sandrune_evolve import GateDecision
from ..verify_spirv import cert_checker, event_verifier
from .bootstrap import (
    RawProbeData, _assert_all_finite_json, canonical_json_dumps, get_reference_probe,
    load_probe_json, probe_host_device, seal_runtime_profile, verify_sealed_profile,
)
from .device_profiles import DeviceProfile, get_device_profile
from .export_patch import (
    export_amd_rdna2_patch, export_intel_gen9_patch, export_turing_patch,
    get_verified_amd_rdna2_winners, get_verified_intel_gen9_winners, get_verified_turing_winners,
    patch_sha256, record_e2e_kill_gate_feedback,
)
from .gf2_layout import CuTeSwizzle, GeneralShearGF2, WarpLanePermGF2, swizzle_is_active
from .glsl_emitter import (
    SHADERS_DIR, EmittedShader, emit_and_compile, emit_glsl_source, executable_signature,
    find_glslc, is_valid_spirv_bytes, validate_matmul_spirv_semantics,
)
from .hardware_eval import (
    REMOTE_FORWARDED_ENV_KEYS, AbbaResult, beats_random_control, estimate_vram_mib,
    get_remote_host, run_remote_abba,
)
from .kernel_space import (
    QUANT_SPECS, VALID_OPS, KernelGenome, UCB1OperatorBandit, _allowed_operators_for_op,
    _valid_scalar_warp_tiles, baseline_genome, crossover, is_falsified_on_device,
    mutate_with_operator, sample_random_genome,
)
from .map_elites import ArchiveEntry, ConstrainedMapElitesArchive, occupancy_bin, regime_key, shmem_bin
from .static_prefilter import OnlineRidgeSurrogate, PrefilterVerdict, SpirvStaticFeatureExtractor, static_prefilter
from .unified_gate import (
    AdmissionVerdict, BootstrapIslandEvolutionDB, SOLScore, _add_if, _check, _strict_bool, _strict_str,
    admit_evolved_candidate, build_bootstrap_evolution_db, compute_sol_score,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SAFE_RUNTIME_ENV_TOGGLES: Dict[str, Tuple[str, ...]] = {
    "GGML_VK_MM_WIDE_P16": ("0", "1"), "GGML_VK_AGX_ID_BK": ("32", "64"),
    "GGML_VK_MOE_VEC_MAX_TPE": ("2", "4", "8"), "GGML_VK_AGX_SMALL_M_LARGE": ("0", "1"),
}
_MM_WIDE_P16_QUANTS: frozenset[str] = frozenset({"q2_0", "q5_0", "q8_0", "q2_K", "q3_K", "q6_K", "tq2_0"})
_GLSL_MUTATING_MM_FIELDS = ("op", "quant_type", "swizzle_a", "swizzle_b", "b_row_major", "stage_alias_buf_a", "f16acc", "shmem_pad", "k_loop_unroll", "load_unroll", "use_uvec4_q4k_a")
_GLSL_MUTATING_VEC_FIELDS = ("op", "quant_type", "k_unroll", "use_hoist", "q8_0_load_u32", "lane_perm", "reduction")
_UNSET_REMOTE_RC: Any = object()

def _strict_non_bool_int(val: Any, name: str, *, min_val: Optional[int] = None) -> int:
    _check(type(val) is not int, f"{name} must be strict int, got {type(val).__name__}")
    _check(min_val is not None and val < min_val, f"{name} must be >= {min_val}, got {val}")
    return val

def _strict_non_bool_float(val: Any, name: str, *, min_val: Optional[float] = None, strictly_positive: bool = False) -> float:
    _check(type(val) not in (int, float), f"{name} must be int or float, got {type(val).__name__}")
    fval = float(val)
    _check(not math.isfinite(fval), f"{name} must be finite, got {val!r}")
    _check(strictly_positive and fval <= 0.0, f"{name} must be > 0, got {fval}")
    _check(min_val is not None and fval < min_val, f"{name} must be >= {min_val}, got {fval}")
    return fval

def _strict_optional_float(val: Any, name: str, *, strictly_positive: bool = False) -> Optional[float]:
    return None if val is None else _strict_non_bool_float(val, name, strictly_positive=strictly_positive)

def _ensure_ascii_text(text: str, label: str) -> None:
    for idx, ch in enumerate(text):
        _check(ord(ch) >= 128, f"Non-ASCII byte {ch!r} in {label} at index {idx}")

def _to_finite_dict(obj: Any, label: str, *, extra: Optional[Dict[str, Any]] = None, skip: AbstractSet[str] = frozenset(), overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = {f.name: getattr(obj, f.name) for f in fields(obj) if f.name not in skip}
    if overrides:
        out.update(overrides)
    if extra:
        out.update(extra)
    _assert_all_finite_json(out, label)
    return out

def _anomaly_limit(ws_bytes: Optional[int]) -> float:
    return (roof.ROOF_ANOMALY_PCT / 100.0) if (ws_bytes is not None and ws_bytes >= 64 * 1024 * 1024) else 1.000

def validate_env_overrides_for_target(
    env_overrides: Tuple[Tuple[str, str], ...], genome: KernelGenome, profile: DeviceProfile,
    *, forwarded_env_keys: Optional[AbstractSet[str]] = None,
) -> Tuple[bool, str]:
    """Verify every env override is device/op/quant-applicable, non-default, and forwarded by the adapter."""
    if not env_overrides:
        return True, "no_env_overrides"
    eff_fwd, seen = (REMOTE_FORWARDED_ENV_KEYS if forwarded_env_keys is None else forwarded_env_keys), set()
    for key, val in env_overrides:
        err = (
            f"duplicate_env_override:{key}" if key in seen else
            f"disallowed_env_override:{key}" if key not in SAFE_RUNTIME_ENV_TOGGLES else
            f"disallowed_env_value:{key}={val}" if val not in SAFE_RUNTIME_ENV_TOGGLES[key] else
            (f"unapplicable_env_override:{key}:op={genome.op}" if (genome.op not in ("mul_mm_cm1", "mul_mm_scalar") or profile.is_cpu) else
             f"unapplicable_env_override:{key}:quant={genome.quant_type}" if genome.quant_type not in _MM_WIDE_P16_QUANTS else
             f"noop_env_override:{key}={val}_matches_default" if val == ("0" if profile.is_nvidia else "1") else None) if key == "GGML_VK_MM_WIDE_P16" else
            (f"unapplicable_env_override:{key}" if (not profile.is_agx or "id" not in genome.op) else
             f"noop_env_override:{key}=32_matches_default" if val == "32" else None) if key == "GGML_VK_AGX_ID_BK" else
            (f"unapplicable_env_override:{key}" if (not profile.is_agx or genome.op not in ("mul_mat_vecq", "mul_mat_vec_fp")) else
             f"noop_env_override:{key}=1_matches_default" if val == "1" else None) if key == "GGML_VK_AGX_SMALL_M_LARGE" else
            (f"unapplicable_env_override:{key}" if (key == "GGML_VK_MOE_VEC_MAX_TPE" and "id" not in genome.op) else None)
        ) or (f"unforwarded_env_override:{key}" if key not in eff_fwd else None)
        if err:
            return False, err
        seen.add(key)
    return True, "ok"

@dataclass(frozen=True)
class FlywheelCandidate:
    candidate_id: str
    axis: str
    genome: KernelGenome
    env_overrides: Tuple[Tuple[str, str], ...] = ()
    generation: int = 0
    parent_id: Optional[str] = None
    rationale: str = ""
    operator_category: str = "seed"

    def __post_init__(self) -> None:
        _strict_str(self.candidate_id, "candidate_id")
        _check(self.axis not in ("dispatch_env", "glsl_variant", "hybrid_crossover"), f"Invalid flywheel candidate axis: {self.axis!r}")
        _strict_non_bool_int(self.generation, "generation", min_val=0)
        for k, v in self.env_overrides:
            _check(k not in SAFE_RUNTIME_ENV_TOGGLES, f"Disallowed runtime env toggle: {k!r}")
            _check(v not in SAFE_RUNTIME_ENV_TOGGLES[k], f"Disallowed value {v!r} for {k!r}")

    def env_dict(self) -> Dict[str, str]:
        return dict(self.env_overrides)

    def canonical_dict(self) -> Dict[str, Any]:
        return {"axis": self.axis, "genome": self.genome.canonical_dict(), "env_overrides": [list(p) for p in sorted(self.env_overrides)]}

    def to_dict(self) -> Dict[str, Any]:
        return _to_finite_dict(self, "FlywheelCandidate", overrides={"genome": self.genome.to_dict(), "env_overrides": dict(self.env_overrides)}, extra={"genome_id": self.genome.genome_id()})

def classify_roof_attainment(
    sol_ratio: float, *, ci95_low_ratio: Optional[float] = None, floor_ratio: float = 0.990,
    goal_ratio: float = 0.999, anomaly_ratio: float = (roof.ROOF_ANOMALY_PCT / 100.0),
) -> str:
    """Classify silicon roof attainment with 99.0% floor, 99.9% goal, and >100.5% anomaly guard."""
    if sol_ratio > anomaly_ratio:
        return "anomaly_over_100"
    if ci95_low_ratio is not None:
        if ci95_low_ratio >= goal_ratio:
            return "goal_met"
        if ci95_low_ratio >= floor_ratio:
            return "floor_met"
    return "unresolved" if sol_ratio >= floor_ratio else "below_floor"

@dataclass(frozen=True)
class CeilingDiagnosis:
    profile_name: str
    op: str
    quant_type: str
    shape: Tuple[int, int, int]
    baseline_us: float
    bytes_moved: float
    flops: float
    achieved_bw_gbs: float
    spec_bw_gbs: float
    achieved_vs_spec_bw_pct: float
    measured_stream_bw_gbs: Optional[float]
    achieved_vs_measured_stream_bw_pct: Optional[float]
    native_roof_bw_gbs: Optional[float]
    achieved_vs_native_roof_bw_pct: Optional[float]
    achieved_tflops: float
    spec_fp16_tflops: float
    achieved_vs_spec_compute_pct: float
    sol_score: SOLScore
    sol_denominator_basis: str
    bound_regime: str
    headroom_pct: float
    target_sol_ratio: float
    ceiling_reached: bool
    recommended_axes: Tuple[str, ...]
    measured_peak_tflops: Optional[float] = None
    achieved_vs_measured_compute_pct: Optional[float] = None
    datasheet_sol_ratio: float = 0.0
    measured_sol_ratio: Optional[float] = None
    floor_sol_ratio: float = 0.990
    floor_met: bool = False
    goal_met: bool = False
    roof_verdict: str = "uncalibrated"
    ceiling_proven: bool = False
    ci95_low_ratio: Optional[float] = None
    cold_pool_bytes: Optional[int] = None
    calibration_status: str = "uncalibrated_no_independent_roof"

    def to_dict(self) -> Dict[str, Any]:
        return _to_finite_dict(
            self, "CeilingDiagnosis",
            overrides={"shape": list(self.shape), "sol_score": self.sol_score.to_dict(), "recommended_axes": list(self.recommended_axes)},
            extra={"pct_spec_bw": self.achieved_vs_spec_bw_pct, "pct_empirical_roof": self.achieved_vs_measured_stream_bw_pct},
        )

@dataclass(frozen=True)
class FormalGateResult:
    candidate_id: str
    passed: bool
    reasons: Tuple[str, ...]
    prefilter: Optional[PrefilterVerdict]
    emitted: Optional[EmittedShader]
    baseline_emitted: Optional[EmittedShader]
    cert: Optional[Dict[str, Any]]
    bindings: Optional[cert_checker.ArtifactBindings]
    trace: Optional[event_verifier.KernelTrace]
    event_cert: Optional[Dict[str, Any]]
    cert_status: str
    event_status: str
    candidate_spv_sha256: str
    baseline_spv_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "candidate_id": self.candidate_id, "passed": self.passed, "reasons": list(self.reasons),
            "prefilter_passed": None if self.prefilter is None else self.prefilter.passed,
            "prefilter_stage_failed": None if self.prefilter is None else self.prefilter.stage_failed,
            "spirv_valid": None if self.emitted is None else self.emitted.spirv_valid,
            "cert_status": self.cert_status, "event_status": self.event_status,
            "candidate_spv_sha256": self.candidate_spv_sha256, "baseline_spv_sha256": self.baseline_spv_sha256,
        }
        _assert_all_finite_json(out, "FormalGateResult")
        return out

@dataclass(frozen=True)
class AbbaMeasurement:
    ok: bool
    baseline_us: float
    candidate_us: float
    a_parity_ok: bool
    b_parity_ok: bool
    ab_parity_ok: bool
    spills: Optional[int]
    reg_count: Optional[int]
    shmem_bytes: Optional[int]
    stack_bytes: Optional[int] = None
    nmse: float = 0.0
    max_abs: float = 0.0
    gflops: float = 0.0
    ci95_low_pct: Optional[float] = None
    ci95_high_pct: Optional[float] = None
    random_control_speedup_pct: float = 0.0
    eval_source: str = "replay"
    random_control_completed: bool = False
    random_control_evals: Optional[int] = None
    random_control_budget: Optional[int] = None
    random_control_ok: Optional[bool] = None
    random_control_parity_ok: Optional[bool] = None
    cold_pool_bytes: Optional[int] = None
    error: str = ""

    def speedup_pct(self) -> float:
        return ((self.baseline_us - self.candidate_us) / self.candidate_us) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        return _to_finite_dict(self, "AbbaMeasurement", extra={"speedup_pct": self.speedup_pct()})

def validate_abba_measurement(meas: AbbaMeasurement) -> AbbaMeasurement:
    """Strictly validate types, finiteness, and bounds of an ABBA measurement."""
    for b in ("ok", "a_parity_ok", "b_parity_ok", "ab_parity_ok", "random_control_completed"):
        _strict_bool(getattr(meas, b), f"measurement.{b}")
    for ob in ("random_control_ok", "random_control_parity_ok"):
        if getattr(meas, ob) is not None:
            _strict_bool(getattr(meas, ob), f"measurement.{ob}")
    for pf in ("baseline_us", "candidate_us"):
        _strict_non_bool_float(getattr(meas, pf), f"measurement.{pf}", strictly_positive=True)
    for nf in ("nmse", "max_abs", "gflops"):
        _strict_non_bool_float(getattr(meas, nf), f"measurement.{nf}", min_val=0.0)
    _strict_non_bool_float(meas.random_control_speedup_pct, "measurement.random_control_speedup_pct")
    ci_lo, ci_hi = _strict_optional_float(meas.ci95_low_pct, "measurement.ci95_low_pct"), _strict_optional_float(meas.ci95_high_pct, "measurement.ci95_high_pct")
    _check(ci_lo is not None and ci_hi is not None and ci_lo > ci_hi, f"measurement.ci95_low_pct ({ci_lo}) > ci95_high_pct ({ci_hi})")
    for oi, mv in (("spills", 0), ("reg_count", 0), ("shmem_bytes", 0), ("stack_bytes", 0), ("cold_pool_bytes", 0), ("random_control_evals", 1), ("random_control_budget", 1)):
        if getattr(meas, oi) is not None:
            _strict_non_bool_int(getattr(meas, oi), f"measurement.{oi}", min_val=mv)
    _strict_str(meas.eval_source, "measurement.eval_source")
    _check(type(meas.error) is not str, f"measurement.error must be str, got {type(meas.error).__name__}")
    return meas

@dataclass(frozen=True)
class CandidateOutcome:
    candidate: FlywheelCandidate
    formal_gate: FormalGateResult
    measurement: Optional[AbbaMeasurement]
    admission: Optional[AdmissionVerdict]
    admitted: bool
    archive_inserted: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return _to_finite_dict(self, "CandidateOutcome", overrides={"candidate": self.candidate.to_dict(), "formal_gate": self.formal_gate.to_dict(), "measurement": None if self.measurement is None else self.measurement.to_dict(), "admission": None if self.admission is None else self.admission.to_dict(), "reasons": list(self.reasons)})

@dataclass(frozen=True)
class GenerationReport:
    generation: int
    evaluated_count: int
    formal_rejected_count: int
    admitted_count: int
    best_candidate_id: Optional[str]
    best_speedup_pct: float
    best_sol_ratio: float
    stagnation_streak: int
    outcomes: Tuple[CandidateOutcome, ...]

    def to_dict(self) -> Dict[str, Any]:
        return _to_finite_dict(self, "GenerationReport", overrides={"outcomes": [o.to_dict() for o in self.outcomes]})

@dataclass
class FlywheelConfig:
    op: str
    quant_type: str
    m: int
    n: int
    k: int
    baseline_us: float
    reference_probe_name: Optional[str] = None
    probe_json: Optional[Path] = None
    floor_sol_ratio: float = 0.990
    target_sol_ratio: float = 0.999
    min_speedup_pct: float = 0.0
    aa_noise_floor_pct: float = 0.0
    max_generations: int = 12
    candidates_per_generation: int = 8
    stagnation_limit: int = 4
    max_island_resets: int = 1
    max_allowed_spills: int = 0
    seed: int = 20261214
    compile_spirv: bool = True
    use_glslc_opt: Optional[bool] = None
    out_dir: Optional[Path] = None
    include_dir: Path = SHADERS_DIR
    export_patch_path: Optional[Path] = None
    measured_stream_bw_gbs: Optional[float] = None
    native_roof_bw_gbs: Optional[float] = None
    measured_peak_tflops: Optional[float] = None
    allow_missing_pipeline_stats: bool = False
    eval_host: Optional[str] = None
    eval_gpu_index: int = 1
    max_vram_mib: Optional[float] = None
    warmup: int = 3
    iters: int = 10
    rounds: int = 6
    cold_pool_mib: int = 0

    def __post_init__(self) -> None:
        _check(_strict_str(self.op, "config.op") not in VALID_OPS, f"Unsupported config.op {self.op!r}")
        _check(_strict_str(self.quant_type, "config.quant_type") not in QUANT_SPECS, f"Unsupported config.quant_type {self.quant_type!r}")
        for nm, mv in (("m", 1), ("n", 1), ("k", 1), ("max_generations", 1), ("candidates_per_generation", 1), ("stagnation_limit", 1), ("max_island_resets", 0), ("max_allowed_spills", 0), ("seed", None), ("eval_gpu_index", 0), ("warmup", 0), ("iters", 1), ("rounds", 1), ("cold_pool_mib", 0)):
            _strict_non_bool_int(getattr(self, nm), f"config.{nm}", min_val=mv)
        for nm in ("baseline_us", "floor_sol_ratio", "target_sol_ratio"):
            _strict_non_bool_float(getattr(self, nm), f"config.{nm}", strictly_positive=True)
        for nm in ("min_speedup_pct", "aa_noise_floor_pct"):
            _strict_non_bool_float(getattr(self, nm), f"config.{nm}", min_val=0.0)
        for nm in ("measured_stream_bw_gbs", "native_roof_bw_gbs", "measured_peak_tflops", "max_vram_mib"):
            _strict_optional_float(getattr(self, nm), f"config.{nm}", strictly_positive=True)
        for nm in ("compile_spirv", "allow_missing_pipeline_stats"):
            _strict_bool(getattr(self, nm), f"config.{nm}")
        if self.use_glslc_opt is not None:
            _strict_bool(self.use_glslc_opt, "config.use_glslc_opt")
        for nm in ("reference_probe_name", "eval_host"):
            if getattr(self, nm) is not None:
                _strict_str(getattr(self, nm), f"config.{nm}")
        _check(self.probe_json is not None and not isinstance(self.probe_json, (Path, str)), f"config.probe_json must be Path or str, got {type(self.probe_json).__name__}")
        _check(not isinstance(self.include_dir, Path), f"config.include_dir must be Path, got {type(self.include_dir).__name__}")
        for nm in ("out_dir", "export_patch_path"):
            v = getattr(self, nm)
            _check(v is not None and not isinstance(v, Path), f"config.{nm} must be Path or None, got {type(v).__name__}")

@dataclass(frozen=True)
class FlywheelResult:
    stopped_reason: str
    diagnosis: CeilingDiagnosis
    generations: Tuple[GenerationReport, ...]
    best_outcome: Optional[CandidateOutcome]
    best_sol_ratio: float
    best_speedup_pct: float
    exported_patch_path: Optional[str]
    exported_patch_sha256: Optional[str]
    git_apply_check_ok: Optional[bool]
    e2e_kill_gate_updated: int
    sealed_profile_sha256: str
    db_admitted_count: int
    db_rejected_count: int
    db: BootstrapIslandEvolutionDB
    archive: ConstrainedMapElitesArchive
    island_migrations: Tuple[Dict[str, Any], ...] = ()
    donor_migrations_consumed: int = 0
    operator_bandit_stats: Optional[Dict[str, Any]] = None
    surrogate_observations: int = 0
    surrogate_fitted: bool = False
    neutral_dedup_skipped: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return _to_finite_dict(
            self, "FlywheelResult", skip=frozenset({"db", "archive"}),
            overrides={"diagnosis": self.diagnosis.to_dict(), "generations": [g.to_dict() for g in self.generations], "best_outcome": None if self.best_outcome is None else self.best_outcome.to_dict(), "island_migrations": list(self.island_migrations)},
            extra={"archive_regimes": sorted(self.archive.regimes.keys())},
        )

    def to_json(self, *, indent: int = 2) -> str:
        return canonical_json_dumps(self.to_dict(), indent=indent)

def raw_probe_from_device_profile(profile: DeviceProfile, *, driver_name: str = "") -> RawProbeData:
    """Convert a static DeviceProfile into a validated RawProbeData fixture."""
    dev_type = "cpu" if profile.is_cpu else ("discrete_gpu" if profile.is_nvidia else "integrated_gpu")
    int_k = ("vulkan_vendor_id", "max_workgroup_size", "min_subgroup_size", "max_subgroup_size", "warp_size", "max_shmem_bytes", "shmem_banks", "shmem_bank_width_bytes", "regs_per_sm", "max_warps_per_sm", "max_blocks_per_sm", "reg_alloc_granularity", "warp_alloc_granularity", "max_regs_per_thread", "sm_count", "coopmat_m", "coopmat_n", "coopmat_k", "cache_line_bytes")
    bool_k = ("broadcast_tg_sram", "coopmat_support", "coopmat_int_support", "int_dot_product", "fp16_dot2", "fp16_support")
    flt_k = ("peak_bw_gbs", "peak_fp16_tflops", "vram_guard_mib")
    return RawProbeData(
        device_name=profile.name, device_type=dev_type, driver_name=driver_name, api_version="1.3.0",
        uma=(dev_type != "discrete_gpu"), cpu_arch="arm64" if profile.is_agx else "x86_64",
        cpu_isa="neon" if profile.is_agx else "avx2", cpu_cores=8, cpu_peak_bw_gbs=40.0, cpu_peak_fp16_tflops=0.5, cpu_l1d_bytes=65536, notes=profile.notes,
        **{k: int(getattr(profile, k)) for k in int_k}, **{k: bool(getattr(profile, k)) for k in bool_k}, **{k: float(getattr(profile, k)) for k in flt_k},
    )

def canonical_export_device_name(profile: DeviceProfile) -> str:
    """Map runtime DeviceProfile to canonical archive/export_patch key without collapsing distinct architectures."""
    name_low, notes_low = (profile.name or "").strip().lower(), (profile.notes or "").strip().lower()
    arch_up, backend_low = (profile.arch or "").strip().upper(), (profile.driver_backend or "").strip().lower()
    hay = f"{name_low} {notes_low} {arch_up.lower()}"
    if backend_low == "apple_metal" and name_low.endswith("_metal"):
        return profile.name
    if profile.is_intel and not profile.coopmat_support and not profile.int_dot_product:
        return "intel_uhd_gen9"
    if profile.is_amd and not profile.coopmat_support and profile.fp16_dot2:
        is_rdna34 = any(t in hay for t in ("gfx11", "gfx12", "navi3", "navi4", "rdna3", "rdna4", "780m", "760m", "880m", "890m", "rx 7", "rx_7", "rx 9", "rx_9"))
        is_rdna2 = not is_rdna34 and (name_low in ("amd_rdna2", "unseen_amd_rdna2") or arch_up == "AMD_RDNA2" or any(t in hay for t in ("vangogh", "steam deck", "steam_deck", "gfx103", "navi21", "navi22", "navi23", "navi24", "rembrandt", "mendocino", "rx 6", "rx_6", "rdna2")))
        return "amd_rdna2" if is_rdna2 else profile.name
    if profile.is_agx or profile.vendor == "apple":
        eff = backend_low or ("moltenvk" if "moltenvk" in hay else ("kosmickrisp" if "kosmickrisp" in hay else ("honeykrisp" if ("honeykrisp" in hay or name_low == "apple_agx_m1") else "")))
        if eff:
            base = profile.name
            stale = ("_moltenvk", "_kosmickrisp", "_honeykrisp", "_metal", f"_{eff}")
            while any(base.lower().endswith(s) for s in stale):
                for s in stale:
                    if base.lower().endswith(s):
                        base = base[: -len(s)]
            return base if base.lower().endswith(f"_{eff}") else f"{base}_{eff}"
        return profile.name
    if profile.is_nvidia:
        non_t = any(t in name_low or t in notes_low for t in ("ampere", "orin", "ada", "pascal", "hopper", "blackwell", "3060", "3070", "3080", "3090", "4060", "4070", "4080", "4090", "1060", "1070", "1080", "a100", "h100"))
        is_t = not non_t and (name_low in ("nvidia_turing", "unseen_nvidia_turing") or arch_up == "NVIDIA_TURING" or any(t in name_low or t in notes_low for t in ("turing", "2060", "2070", "2080", "1650", "1660")))
        return "nvidia_turing" if is_t else profile.name
    return profile.name

def _archive_device_name(profile: DeviceProfile) -> str:
    return canonical_export_device_name(profile)

def bootstrap_target_profile(*, sealed_profile: Optional[Mapping[str, Any]] = None, probe: Optional[Any] = None, probe_json: Optional[Path] = None, reference_probe_name: Optional[str] = None) -> Tuple[Dict[str, Any], DeviceProfile, DeviceProfile, Dict[str, Any]]:
    """Probe or load device metadata, seal runtime profile, and verify fail-closed."""
    raw_sealed = dict(sealed_profile) if sealed_profile is not None else seal_runtime_profile(
        probe if probe is not None else (load_probe_json(probe_json) if probe_json is not None else (get_reference_probe(reference_probe_name) if reference_probe_name is not None else probe_host_device()))
    )
    gpu_prof, cpu_prof, _, arbitration = verify_sealed_profile(raw_sealed)
    return raw_sealed, gpu_prof, cpu_prof, arbitration

def estimate_workload_bytes_and_flops(op: str, quant_type: str, m: int, n: int, k: int, b_type: str = "f32") -> Tuple[float, float]:
    """Compute physical weight + activation + output bytes and MAC FLOPs for MxNxK."""
    m_i, n_i, k_i = _strict_non_bool_int(m, "m", min_val=1), _strict_non_bool_int(n, "n", min_val=1), _strict_non_bool_int(k, "k", min_val=1)
    _check(quant_type not in QUANT_SPECS, f"Unsupported quant_type {quant_type!r}")
    qspec = QUANT_SPECS[quant_type]
    a_b = float(m_i * ((k_i + qspec["block_k"] - 1) // qspec["block_k"]) * qspec["block_bytes"])
    b_b = float(n_i * ((k_i + 127) // 128) * 144) if (op in ("mul_mat_vecq", "mul_mmq") or b_type == "q8_1_x4") else float(k_i * n_i * (2 if b_type == "f16" else 4))
    return a_b + b_b + float(m_i * n_i * 4), float(2 * m_i * n_i * k_i)

def diagnose_ceiling_gap(
    profile: DeviceProfile, op: str, quant_type: str, m: int, n: int, k: int, baseline_us: float,
    *, target_sol_ratio: float = 0.999, floor_sol_ratio: float = 0.990, bytes_moved: Optional[float] = None,
    flops: Optional[float] = None, measured_stream_bw_gbs: Optional[float] = None,
    native_roof_bw_gbs: Optional[float] = None, measured_peak_tflops: Optional[float] = None,
    cold_pool_bytes: Optional[int] = None, roof_receipt: Optional[Mapping[str, Any]] = None,
    max_receipt_age_hours: float = roof.DEFAULT_MAX_RECEIPT_AGE_HOURS, samples_us: Sequence[float] = (),
    fp16_accumulation: Optional[bool] = None, activation_type: Optional[str] = None,
) -> CeilingDiagnosis:
    """Measure baseline gap vs datasheet and measured hardware roofs while keeping denominators independent."""
    base_us = _strict_non_bool_float(baseline_us, "baseline_us", strictly_positive=True)
    target_sol = _strict_non_bool_float(target_sol_ratio, "target_sol_ratio", strictly_positive=True)
    floor_sol = _strict_non_bool_float(floor_sol_ratio, "floor_sol_ratio", strictly_positive=True)
    stream_bw = _strict_optional_float(measured_stream_bw_gbs, "measured_stream_bw_gbs", strictly_positive=True)
    native_bw = _strict_optional_float(native_roof_bw_gbs, "native_roof_bw_gbs", strictly_positive=True)
    peak_tf = _strict_optional_float(measured_peak_tflops, "measured_peak_tflops", strictly_positive=True)
    if cold_pool_bytes is not None:
        _strict_non_bool_int(cold_pool_bytes, "cold_pool_bytes", min_val=0)

    metal = profile.driver_backend == "apple_metal"
    fp16 = quant_type == "f16" if fp16_accumulation is None else fp16_accumulation
    if roof_receipt is not None:
        from .device_profiles import matches_roof_device
        receipt = roof.validate_independent_roof(roof_receipt, "metal" if metal else "vulkan", max_receipt_age_hours)
        _check(not matches_roof_device(profile, receipt["device"]), "roof device mismatch")
        stream_bw = roof.get_empirical_dram_roof_gbps(receipt)
        _check(metal and not profile.device_name and stream_bw > profile.peak_bw_gbs * (roof.ROOF_ANOMALY_PCT / 100.0), "STREAM exceeds physical bandwidth guard")
        _, bw_upper, _, tf_upper = roof.independent_rates(receipt, fp16=metal and fp16, cold_threshold_bytes=profile.slc_bytes // 2 + 1 if metal else roof.COLD_DRAM_THRESHOLD_BYTES)
        peak_tf = receipt["measured_peak_tflops"] if metal and fp16 else (None if fp16 or op in ("mul_mmq", "mul_mat_vecq", "mul_mm_cm1") else receipt["peak_fp32_gflops"] / 1000)
        floor_sol, target_sol = max(0.990, floor_sol), max(0.999, max(0.990, floor_sol), target_sol)

    b_type = quant_type if metal else (activation_type or ("q8_1_x4" if op in ("mul_mat_vecq", "mul_mmq") else ("f16" if op == "mul_mm_cm1" else "f32")))
    est_bytes, est_flops = estimate_workload_bytes_and_flops(op, quant_type, m, n, k, b_type=b_type)
    eff_bytes = est_bytes if bytes_moved is None else _strict_non_bool_float(bytes_moved, "bytes_moved", min_val=0.0)
    eff_flops = est_flops if flops is None else _strict_non_bool_float(flops, "flops", min_val=0.0)
    ds_sol = compute_sol_score(base_us, eff_bytes, eff_flops, profile)

    if roof_receipt is not None and peak_tf is None:
        sol = compute_sol_score(base_us, eff_bytes, 0.0, replace(profile, peak_bw_gbs=stream_bw))
        measured_sol_ratio, sol_basis = sol.sol_ratio, "measured_stream_bw_roofline"
    elif stream_bw is not None or peak_tf is not None:
        sol = compute_sol_score(base_us, eff_bytes, eff_flops, replace(profile, peak_bw_gbs=stream_bw or profile.peak_bw_gbs, peak_fp16_tflops=peak_tf or profile.peak_fp16_tflops))
        measured_sol_ratio = sol.sol_ratio
        sol_basis = "measured_stream_and_compute_roofline" if (stream_bw and peak_tf) else ("measured_stream_bw_roofline" if stream_bw else "measured_peak_tflops_roofline")
    else:
        sol, measured_sol_ratio, sol_basis = ds_sol, None, "device_spec_roofline"

    achieved_bw, achieved_tf = eff_bytes / (base_us * 1e3), eff_flops / (base_us * 1e6)
    eff_cold = int(eff_bytes) if cold_pool_bytes is None and roof_receipt is None else cold_pool_bytes
    low_ratio, roof_verdict, cal_status = None, "uncalibrated", "uncalibrated_no_independent_roof"
    if roof_receipt is not None:
        samples = [_strict_non_bool_float(t, "sample_us", strictly_positive=True) for t in samples_us]
        pool = cold_pool_bytes or 0
        cold = (pool > profile.slc_bytes) if metal else (min(pool, receipt["config"]["size_bytes"]) >= max(min(roof.COLD_DRAM_THRESHOLD_BYTES, receipt["config"]["size_bytes"]) if roof.has_small_vulkan_cold_evidence(receipt) else roof.COLD_DRAM_THRESHOLD_BYTES, profile.slc_bytes_override))
        if sol.sol_ratio > (roof.ROOF_ANOMALY_PCT / 100.0) or (not cold and sol.sol_ratio > 1.0):
            cal_status, roof_verdict = ("roof_under_calibrated" if cold else "cache_assisted_over_100"), "anomaly_over_100"
        elif not cold:
            cal_status = "uncalibrated_cold_pool"
        elif sol.bound_regime == "compute_bound" and peak_tf is None:
            cal_status = "uncalibrated_no_compute_roof"
        elif len(samples) < 7:
            cal_status = "uncalibrated_insufficient_samples"
        else:
            _check(not math.isclose(statistics.median(samples), base_us, rel_tol=1e-5, abs_tol=1e-5), "candidate median disagrees with ABBA samples")
            low_ratio = max(eff_bytes / (bw_upper * 1e3), eff_flops / (tf_upper * 1e6) if peak_tf else 0.0) / max(samples)
            cal_status = "valid_dram_bound" if sol.bound_regime == "memory_bound" else "valid_compute_bound"
            roof_verdict = classify_roof_attainment(sol.sol_ratio, ci95_low_ratio=low_ratio, floor_ratio=floor_sol, goal_ratio=target_sol)

    goal_met = roof_verdict == "goal_met"
    return CeilingDiagnosis(
        profile.name, op, quant_type, (m, n, k), base_us, eff_bytes, eff_flops, achieved_bw, float(profile.peak_bw_gbs),
        (achieved_bw / profile.peak_bw_gbs) * 100.0, stream_bw, None if stream_bw is None else (achieved_bw / stream_bw) * 100.0,
        native_bw, None if native_bw is None else (achieved_bw / native_bw) * 100.0, achieved_tf, float(profile.peak_fp16_tflops),
        (achieved_tf / profile.peak_fp16_tflops) * 100.0, sol, sol_basis, sol.bound_regime, sol.headroom_pct, target_sol, goal_met,
        () if (goal_met or roof_verdict == "anomaly_over_100") else ("dispatch_env", "glsl_variant", "hybrid_crossover"),
        peak_tf, None if peak_tf is None else (achieved_tf / peak_tf) * 100.0, ds_sol.sol_ratio, measured_sol_ratio,
        floor_sol, roof_verdict in ("floor_met", "goal_met"), goal_met, roof_verdict, goal_met, low_ratio, eff_cold, cal_status,
    )

def cert_profile_for_device(profile: DeviceProfile) -> str:
    """Map runtime DeviceProfile onto a verified cert_checker TARGET_PROFILE_CONTRACTS key."""
    _check(profile.driver_backend == "apple_metal", "no native Metal certificate profile")
    if canonical_export_device_name(profile) == "nvidia_turing":
        return "nvidia_turing_vulkan"
    if profile.is_intel and not profile.coopmat_support:
        return "intel_uhd_gen9_anv"
    if profile.is_agx:
        drv, arch = (profile.driver_backend or "").strip().lower(), (profile.arch or "").strip().upper()
        if drv in ("moltenvk", "kosmickrisp") or "MOLTENVK" in arch or "KOSMICKRISP" in arch:
            return "vulkan_fp16_strict_ieee"
        return "apple_agx_0x6f_coopmat" if profile.coopmat_support else "vulkan_fp16_strict_ieee"
    return "vulkan_fp16_strict_ieee"

def _layout_witness_from_genome(genome: KernelGenome) -> Tuple[str, int, Any, Dict[str, Any]]:
    for swz in (genome.swizzle_a, genome.swizzle_b):
        if swizzle_is_active(swz):
            mat, inv = swz.to_matrix(), swz.to_matrix().inverse()
            bp = {"row_bits": swz.row_bits, "col_bits": swz.col_bits, "max_rows": 1 << swz.row_bits, "max_cols": 1 << swz.col_bits}
            if isinstance(swz, GeneralShearGF2):
                return "general_shear", mat.n_bits, (mat, inv), {**bp, "col_shear_masks": list(swz.col_shear_masks), "min_contiguous_elems": 1}
            if isinstance(swz, CuTeSwizzle):
                return "cute_swizzle", mat.n_bits, (mat, inv), {**bp, "b_bits": swz.b_bits, "m_base": swz.m_base, "s_shift": swz.s_shift, "min_contiguous_elems": 1 << swz.m_base}
    if genome.lane_perm is not None and not genome.lane_perm.matrix.is_identity():
        lp = genome.lane_perm
        return "warp_lane_perm", lp.matrix.n_bits, (lp.matrix, lp.matrix.inverse()), {"lane_bits": lp.lane_bits, "warp_size": genome.warp_size}
    n_bits = max(1, int(math.log2(max(2, genome.warp_size))))
    mat = WarpLanePermGF2.identity(n_bits).matrix
    return "identity", n_bits, (mat, mat), {}

def build_candidate_proof_cert(genome: KernelGenome, profile: DeviceProfile, cand_spv_bytes: bytes, base_spv_bytes: bytes, *, env_overrides: Tuple[Tuple[str, str], ...] = ()) -> Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]:
    """Construct a real sandrune.proof_cert.v1 certificate bound to compiled SPIR-V bytes."""
    target_prof = cert_profile_for_device(profile)
    arith = cert_checker.TARGET_PROFILE_CONTRACTS[target_prof]
    gf2_kind, n_bits, (mat, inv), gf2_params = _layout_witness_from_genome(genome)
    dmask = (1 << n_bits) - 1
    cand_sha, base_sha = hashlib.sha256(cand_spv_bytes).hexdigest(), hashlib.sha256(base_spv_bytes).hexdigest()
    spec_id = f"{genome.op}_{genome.quant_type}_{genome.genome_id()}"
    spec_bytes = canonical_json_dumps({"spec_id": spec_id, "kind": gf2_kind, "genome": genome.canonical_dict(), "env_overrides": [list(p) for p in sorted(env_overrides)]}).encode("utf-8")
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()
    min_sub = -14 if arith.subnormals == "ftz" else (-24 if (arith.subnormals == "preserved" and arith.min_exponent < -24) else arith.min_exponent)
    spv_ok, spv_reasons = validate_matmul_spirv_semantics(cand_spv_bytes, op=genome.op)
    cert: Dict[str, Any] = {
        "schema_version": cert_checker.SCHEMA_VERSION, "cert_id": f"flywheel::{spec_id}", "target_profile": target_prof,
        "witness_kind": "gf2_layout", "status": "proved" if spv_ok else "unresolved",
        "artifacts": {"spec_id": spec_id, "candidate_spv_sha256": cand_sha, "baseline_spv_sha256": base_sha, "canonical_spec_sha256": spec_sha, "candidate_spv_size_bytes": len(cand_spv_bytes), "baseline_spv_size_bytes": len(base_spv_bytes)},
        "gf2_layout": {"kind": gf2_kind, "n_bits": n_bits, "rows": list(mat.rows), "inv_rows": list(inv.rows), "claimed_rank": n_bits, "rank_witness": {"pivot_cols": list(range(n_bits)), "row_transform_u": list(inv.rows), "row_transform_u_inv": list(mat.rows), "rref_rows": [1 << i for i in range(n_bits)]}, "xor_gate_cost": mat.xor_gate_cost(), "params": gf2_params},
        "bit_domain": {"domain_lo": 0, "domain_hi": n_bits - 1, "declared_demanded_mask": f"0x{dmask:x}", "partitions": [{"id": f"{gf2_kind}_lanes", "lo": 0, "hi": n_bits - 1, "bitmask": f"0x{dmask:x}", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": f"flywheel:{spec_id}:{gf2_kind}"}]},
        "arithmetic_contract": {"fp16_overflow": arith.fp16_overflow, "subnormals": arith.subnormals, "signed_zero": arith.signed_zero, "fma_contraction": arith.fma_contraction, "rounding_mode": arith.rounding_mode, "input_bounds": {"exponent_min": arith.min_exponent, "exponent_max": arith.max_exponent, "max_abs_fp16": arith.max_abs_fp16_limit, "min_positive_subnormal_exp": min_sub, "input_mask": f"0x{dmask:08x}", "disallow_nan_inf": arith.require_disallow_nan_inf}},
        "witnesses": {"unresolved_items": [] if spv_ok else [f"spv_semantic:{r}" for r in spv_reasons], "host_guards": [], "failure_reasons": [], "gf2_witness_ref": f"gf2_layout:{gf2_kind}:exact_rank"},
        "metadata": {"source": "sandrune.evolve.flywheel"},
    }
    return cert, cert_checker.ArtifactBindings(spec_id, target_prof, cand_sha, base_sha, spec_sha, cand_spv_bytes, base_spv_bytes, spec_bytes), target_prof

def build_candidate_event_trace(genome: KernelGenome, profile: DeviceProfile, cand_spv_sha256: str, *, shmem_bytes: int, m: int, n: int, k: int) -> event_verifier.KernelTrace:
    """Build a canonical KernelTrace anchored to compiled candidate SPIR-V SHA-256."""
    sg = min(genome.block_size, max(1, genome.warp_size))
    _mem = lambda loc, op, sp, wg=(0, 0, 0), binding=None, view="", region=None, off=0, nb=4, align=4, phase=0, owner=None, lc=None: event_verifier.MemoryEvent(op, sp, wg, 0, 0, binding, view, region, off, nb, align, phase, True, loc, owner_lane_id=owner, logical_coords=lc)
    _bar = lambda loc: event_verifier.BarrierEvent((0, 0, 0), 0, 1, "workgroup_acquire_release", loc)
    _launch = lambda kc: event_verifier.KernelLaunchConfig(f"{genome.op}_{genome.quant_type}", kc, (2, 1, 1), (genome.block_size, 1, 1), sg)

    if genome.op == "mul_mm_cm1" and genome.stage_alias_buf_a == 1 and genome.f16acc == 1 and genome.quant_type != "bf16":
        loc, stride, nw = event_verifier.SourceLocation("mul_mm.comp", 286, 4, 101), genome.bk // 2 + genome.shmem_pad, max(1, genome.block_size // max(1, genome.warp_size))
        ba_b = max(genome.bm * stride, nw * (genome.tm * genome.tn // 2)) * 4
        return event_verifier.KernelTrace(
            _launch("coopmat_alias"),
            [event_verifier.BufferBinding(0, "data_a", "uint", 4, 16, 4096), event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 256)],
            [event_verifier.SharedMemRegion("buf_a", 0, max(64, ba_b), alias_group="agx_stage", elem_align=4), event_verifier.SharedMemRegion("coopmat_stage", 0, max(16, nw * genome.tm * genome.tn * 2), alias_group="agx_stage", elem_align=2)],
            [_mem(loc, "load", "storage", binding=0, view="data_a", nb=16, align=16), _mem(loc, "store", "shared", region="buf_a", owner=0), _bar(loc), _mem(loc, "load", "shared", region="coopmat_stage", phase=1), _mem(loc, "store", "storage", binding=2, view="data_d", phase=1, owner=0), _mem(loc, "store", "storage", wg=(1, 0, 0), binding=2, view="data_d", off=4, owner=0)],
            params={"is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True, "BM": genome.bm, "BK": genome.bk, "PAD": genome.shmem_pad, "SHMEM_STRIDE": stride, "NUM_WARPS": nw, "TM": genome.tm, "TN": genome.tn, "elem_bytes": 4, "max_shmem_bytes": profile.max_shmem_bytes, "declared_shmem_bytes": shmem_bytes},
            spv_sha256=cand_spv_sha256,
        )
    if genome.op.startswith("mul_mm"):
        loc, sa = event_verifier.SourceLocation("mul_mm.comp", 496, 8, 112), genome.bk // 2 + genome.shmem_pad
        ba_b, bb_b = max(64, genome.bm * sa * 8), max(64, genome.bn * sa * 8)
        return event_verifier.KernelTrace(
            _launch("mul_mm_tail"),
            [event_verifier.BufferBinding(0, "data_a", "uint", 4, 16, max(256, m * k)), event_verifier.BufferBinding(1, "data_b", "float", 4, 16, max(256, k * n * 4)), event_verifier.BufferBinding(2, "data_d", "float", 4, 4, max(256, m * n * 4))],
            [event_verifier.SharedMemRegion("buf_a", 0, ba_b, elem_align=4), event_verifier.SharedMemRegion("buf_b", ba_b, bb_b, elem_align=4)],
            [_mem(loc, "load", "storage", binding=0, view="data_a", nb=16, align=16, lc={"global_m": 0, "global_k": 0, "k_local": 0}),
             _mem(loc, "store", "shared", region="buf_a", nb=8, owner=0, lc={"dst_row_a": 0, "k_local": 0}),
             _mem(loc, "load", "storage", binding=1, view="data_b", nb=16, align=16, lc={"loadc_b": 0, "l": 0, "global_n": 0, "global_k": 0, "k_local": 0}),
             _mem(loc, "store", "shared", region="buf_b", nb=8, owner=0, lc={"loadc_b": 0, "l": 0, "k_local": 0}), _bar(loc),
             _mem(loc, "load", "shared", region="buf_a", nb=8, phase=1),
             _mem(loc, "store", "storage", binding=2, view="data_d", phase=1, owner=0, lc={"global_m": 0, "global_n": 0}),
             _mem(loc, "store", "storage", wg=(1, 0, 0), binding=2, view="data_d", off=4, owner=0, lc={"global_m": 1 if m > 1 else 0, "global_n": 0})],
            params={"BM": genome.bm, "BN": genome.bn, "BK": genome.bk, "M": m, "N": n, "K": k}, spv_sha256=cand_spv_sha256,
        )
    loc = event_verifier.SourceLocation("mul_mat_vecq.comp", 47, 4, 120)
    if genome.quant_type == "q1_0":
        kc, va, bs, bsz, lc = "q1_0_sb8", "data_a_sb8", 144, 576, {"sb": 0}
    elif genome.quant_type == "mxfp4":
        kc, va, bs, bsz, lc = "mxfp4_sb16", "data_a_mxfp4_sb16", 272, 1088, {"blk": 0}
    else:
        bb = QUANT_SPECS[genome.quant_type]["block_bytes"]
        kc, va, bs, bsz, lc = "iq_packed_view", "data_a", bb, bb * 8, None
    return event_verifier.KernelTrace(
        _launch(kc), [event_verifier.BufferBinding(0, va, f"block_{genome.quant_type}", bs, bs, bsz), event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 256)], [],
        [_mem(loc, "load", "storage", binding=0, view=va, nb=min(16, bs), align=min(16, bs), lc=lc), _mem(loc, "store", "storage", binding=2, view="data_d", owner=0), _mem(loc, "store", "storage", wg=(1, 0, 0), binding=2, view="data_d", off=4, owner=0)],
        spv_sha256=cand_spv_sha256,
    )

def _glsl_mutation_expected(cand: KernelGenome, base: KernelGenome) -> bool:
    if cand.op in ("mul_mm_cm1", "mul_mm_scalar"):
        return any(getattr(cand, f) != getattr(base, f) for f in _GLSL_MUTATING_MM_FIELDS)
    if cand.op == "mul_mat_vecq":
        if cand.reduction == "subgroup_no_shmem" and cand.block_size > cand.warp_size and not (base.reduction == "subgroup_no_shmem" and base.block_size > base.warp_size):
            return True
        return any(getattr(cand, f) != getattr(base, f) for f in _GLSL_MUTATING_VEC_FIELDS)
    if cand.op == "mul_mat_vec_fp" and ((cand.extra or {}).get("b_type") != (base.extra or {}).get("b_type") or (cand.quant_type.lower() == "f16" and cand.use_hoist != base.use_hoist)):
        return True
    return cand.reduction != base.reduction

def verify_candidate_static_and_formal(
    candidate: FlywheelCandidate, profile: DeviceProfile, *, base_genome: KernelGenome,
    m: int, n: int, k: int, compile_spirv: bool = True, max_allowed_spills: int = 0,
    use_glslc_opt: Optional[bool] = None, out_dir: Optional[Path] = None, include_dir: Path = SHADERS_DIR,
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
) -> FormalGateResult:
    """Run static prefilter, GLSL/SPIR-V observability check, cert_checker, and event_verifier."""
    reasons: List[str] = []
    env_ok, env_reason = validate_env_overrides_for_target(candidate.env_overrides, candidate.genome, profile, forwarded_env_keys=forwarded_env_keys)
    _add_if(reasons, not env_ok, env_reason)
    pf = static_prefilter(candidate.genome, profile, m=m, n=n, k=k, compile_spirv=False, require_zero_spills=(max_allowed_spills == 0), use_glslc_opt=use_glslc_opt, out_dir=out_dir)
    if not pf.passed:
        return FormalGateResult(candidate.candidate_id, False, tuple(reasons + [f"static_prefilter_failed:{pf.stage_failed}:{pf.reason}"]), pf, None, None, None, None, None, None, "failed", "failed", "", "")
    try:
        cand_glsl, cand_defs, _, _ = emit_glsl_source(candidate.genome, profile, include_dir=include_dir)
        base_glsl, base_defs, _, _ = emit_glsl_source(base_genome, profile, include_dir=include_dir)
    except Exception as exc:
        return FormalGateResult(candidate.candidate_id, False, tuple(reasons + [f"glsl_emit_failed:{exc}"]), pf, None, None, None, None, None, None, "failed", "failed", "", "")
    em_cand = em_base = None
    cand_spv_bytes = base_spv_bytes = b""
    cand_sha = base_sha = ""
    if compile_spirv and not profile.is_cpu:
        try:
            em_base = emit_and_compile(base_genome, profile=profile, use_glslc_opt=use_glslc_opt, out_dir=out_dir, include_dir=include_dir)
            em_cand = emit_and_compile(candidate.genome, profile=profile, use_glslc_opt=use_glslc_opt, out_dir=out_dir, include_dir=include_dir)
        except Exception as exc:
            reasons.append(f"spirv_compile_exception:{exc}")
            em_cand = None
        def _read_spv(em: Optional[EmittedShader], tag: str) -> Tuple[bytes, str]:
            if em is None or not em.spirv_valid or not em.spv_path.is_file():
                reasons.append(f"{tag}_spirv_failed:{f'{tag}_spirv_missing' if em is None else em.validation_msg}")
                return b"", ""
            raw = em.spv_path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if not is_valid_spirv_bytes(raw) or (em.spv_sha256 and sha != em.spv_sha256):
                reasons.append(f"{tag}_spirv_failed:corrupt_or_mismatched_spv")
                return b"", ""
            return raw, sha
        base_spv_bytes, base_sha = _read_spv(em_base, "baseline")
        cand_spv_bytes, cand_sha = _read_spv(em_cand, "candidate")
        same_src, same_spv = (cand_glsl == base_glsl and cand_defs == base_defs), bool(cand_sha and base_sha and cand_sha == base_sha)
        if _glsl_mutation_expected(candidate.genome, base_genome) and (same_src or same_spv):
            reasons.append("unobservable_mutation:glsl_mutated_flag_produced_identical_shader")
        elif em_cand is not None and em_base is not None:
            same_spec = (em_cand.spec_constants, em_cand.workgroup_size, em_cand.wg_denoms) == (em_base.spec_constants, em_base.workgroup_size, em_base.wg_denoms)
            _add_if(reasons, same_src and same_spec and same_spv and not (bool(candidate.env_overrides) and env_ok), "unobservable_mutation:identical_to_baseline")
    else:
        reasons.append("compile_spirv_required_for_formal_gate")
    cert_obj = bindings = None
    cert_status = "failed"
    if cand_spv_bytes and base_spv_bytes:
        try:
            actual_prof = cert_profile_for_device(profile)
            cert_obj, bindings, exp_prof = cert_builder(candidate.genome, profile, cand_spv_bytes, base_spv_bytes) if cert_builder is not None else build_candidate_proof_cert(candidate.genome, profile, cand_spv_bytes, base_spv_bytes, env_overrides=candidate.env_overrides)
            _add_if(reasons, exp_prof != actual_prof, f"cert_rejected:expected_profile_mismatch:{exp_prof}!={actual_prof}")
            if bindings is None:
                reasons.append("cert_rejected:missing_bindings")
                vb = cert_checker.ArtifactBindings(f"{candidate.genome.op}_{candidate.genome.quant_type}_{candidate.genome.genome_id()}", actual_prof, cand_sha, base_sha, candidate_spv_bytes=cand_spv_bytes, baseline_spv_bytes=base_spv_bytes)
            else:
                for cond, msg in ((bindings.candidate_spv_sha256 != cand_sha, "bindings_candidate_spv_sha256_mismatch"), (bindings.baseline_spv_sha256 != base_sha, "bindings_baseline_spv_sha256_mismatch"), (bindings.candidate_spv_bytes is not None and hashlib.sha256(bindings.candidate_spv_bytes).hexdigest() != cand_sha, "bindings_candidate_spv_bytes_mismatch"), (bindings.baseline_spv_bytes is not None and hashlib.sha256(bindings.baseline_spv_bytes).hexdigest() != base_sha, "bindings_baseline_spv_bytes_mismatch"), (bindings.target_profile is not None and bindings.target_profile != actual_prof, "bindings_target_profile_mismatch")):
                    _add_if(reasons, cond, f"cert_rejected:{msg}")
                vb = replace(bindings, target_profile=actual_prof, candidate_spv_sha256=cand_sha, baseline_spv_sha256=base_sha, candidate_spv_bytes=cand_spv_bytes, baseline_spv_bytes=base_spv_bytes)
            cv = cert_checker.verify_certificate(cert_obj, bindings=vb, expected_profile=actual_prof)
            cert_status = cv.status or "failed"
            _add_if(reasons, not cv.ok, f"cert_rejected:{','.join(cv.rejection_codes) or 'check_failed'}")
            _add_if(reasons, cv.status != "proved", f"cert_status_not_proved:{cv.status}")
            spv_ok, spv_reasons = validate_matmul_spirv_semantics(cand_spv_bytes, op=candidate.genome.op)
            if not spv_ok:
                cert_status = "unresolved"
                reasons.extend(f"spv_semantic_failed:{sr}" for sr in spv_reasons)
            bindings = vb
        except Exception as exc:
            reasons.append(f"cert_exception:{exc}")
    else:
        reasons.append("missing_compiled_spv_bytes_for_cert")
    trace_obj = event_cert = None
    event_status = "failed"
    if cand_sha:
        try:
            trace_obj = trace_builder(candidate.genome, profile, cand_sha, pf.shmem_bytes) if trace_builder is not None else build_candidate_event_trace(candidate.genome, profile, cand_sha, shmem_bytes=pf.shmem_bytes, m=m, n=n, k=k)
            ev_res = event_verifier.verify_trace(trace_obj)
            event_status = ev_res.verdict
            _add_if(reasons, not (ev_res.holds_par_eq and ev_res.issues_with_eq), "event_dual_path_parity_failed")
            _add_if(reasons, ev_res.verdict != "proved", f"event_not_proved:{ev_res.verdict}:{','.join(dict.fromkeys(iss.code for iss in ev_res.issues)) or ev_res.verdict}")
            _add_if(reasons, trace_obj.spv_sha256 != cand_sha, "ERR_TRACE_SPV_SHA256_MISMATCH")
            if ev_res.verdict == "proved":
                event_cert = event_verifier.build_certificate(trace_obj, ev_res)
                _add_if(reasons, not event_verifier.verify_certificate(event_cert), "event_cert_invalid")
        except Exception as exc:
            reasons.append(f"event_exception:{exc}")
    else:
        reasons.append("missing_candidate_spv_sha256_for_trace")
    dedup = tuple(dict.fromkeys(reasons))
    return FormalGateResult(candidate.candidate_id, not dedup, dedup, pf, em_cand, em_base, cert_obj, bindings, trace_obj, event_cert, cert_status, event_status, cand_sha, base_sha)

def generate_flywheel_candidates(
    profile: DeviceProfile, op: str, quant_type: str, m: int, n: int, k: int, *, generation: int,
    elites: Sequence[FlywheelCandidate], seen_signatures: set[str], budget: int, seed: int,
    forwarded_env_keys: Optional[AbstractSet[str]] = None, surrogate: Optional[OnlineRidgeSurrogate] = None,
    operator_bandit: Optional[UCB1OperatorBandit] = None, include_dir: Path = SHADERS_DIR,
    seen_exec_signatures: Optional[set[str]] = None, neutral_dedup_counter: Optional[List[int]] = None,
) -> List[FlywheelCandidate]:
    """Generate 3x over-sampled, exec-signature-deduplicated candidates ranked by UCB surrogate before hardware eval."""
    _strict_non_bool_int(generation, "generation", min_val=0)
    _strict_non_bool_int(budget, "budget", min_val=1)
    rng, base_g = random.Random(seed + generation * 7919), baseline_genome(profile, op, quant_type, m, n, k)
    exec_seen = seen_exec_signatures if seen_exec_signatures is not None else set()
    def _safe_exec_sig(g: KernelGenome, env_ov: Tuple[Tuple[str, str], ...]) -> str:
        try:
            return executable_signature(g, profile, env_overrides=env_ov, include_dir=include_dir)
        except Exception:  # noqa: silent-swallow
            return hashlib.sha256(canonical_json_dumps({"genome": g.canonical_dict(), "env": [list(p) for p in sorted(env_ov)]}).encode("utf-8")).hexdigest()[:24]
    raw_pool: List[Tuple[str, KernelGenome, Tuple[Tuple[str, str], ...], Optional[str], str, str]] = []
    _add_seed = lambda ax, g, desc, env=(), pid=None, cat="seed": raw_pool.append((ax, g, env, base_g.genome_id() if pid is None else pid, desc, cat))
    if generation == 0:
        if op == "mul_mm_scalar" and profile.is_intel and not profile.coopmat_support:
            if n <= 32:
                _add_seed("glsl_variant", replace(base_g, block_size=128, warp_size=16, bm=128, bn=32, bk=32, wm=32, wn=16, wmiter=2, tm=2, tn=2, k_loop_unroll=0, origin="seeded"), "Gen9 balanced 128x32 alternative tile (wm=32,wn=16)")
            else:
                _add_seed("glsl_variant", replace(base_g, block_size=256, warp_size=32, bm=128, bn=64, bk=32 if quant_type in ("f16", "f32") else 64, wm=32, wn=32, wmiter=1, tm=4, tn=2, k_loop_unroll=0, origin="seeded"), "Gen9 balanced 128x64 alternative tile (wm=32,wn=32)")
            _add_seed("glsl_variant", replace(base_g, block_size=256, warp_size=32, bm=64, bn=64, bk=32, wm=16, wn=32, wmiter=1, tm=4, tn=2, shmem_pad=0, k_loop_unroll=1, load_unroll=0, swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4), swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4), origin="gf2_seed"), "Gen9 zero-spill 64x64 GF(2) CuTe swizzle + rolled B-load")
        elif op == "mul_mat_vecq":
            if profile.is_nvidia and quant_type in ("q8_0", "q4_K"):
                specs = ((128, "hybrid", 1, 0, "Turing 4-warp hybrid Q8_0 k_unroll=1"), (64, "subgroup_no_shmem", 2, 1, "Turing multi-subgroup 64t no-shmem Q8_0 hoist=1")) if quant_type == "q8_0" else ((64, "subgroup_no_shmem", 2, 1, "Turing 2-subgroup Q4_K no-shmem k_unroll=2"), (128, "hybrid", 1, 0, "Turing 4-warp Q4_K hybrid k_unroll=1 allow_hoist=0"))
                for bs, red, ku, hoist, desc in specs:
                    _add_seed("glsl_variant", replace(base_g, block_size=bs, num_rows=4, reduction=red, k_unroll=ku, use_hoist=hoist, origin="seeded"), desc)
            elif profile.is_agx:
                ws = profile.warp_size
                for bs, rows, red, ku, hoist, desc in ((ws * 4, 8, "hybrid", 1, 0, "Apple AGX 4-warp hybrid rows=8 k_unroll=1 use_hoist=0"), (ws * 4, 8, "hybrid", 2, 0, "Apple AGX 4-warp hybrid rows=8 k_unroll=2 use_hoist=0"), (ws * 2, 8, "shmem", 1, 0, "Apple AGX 2-warp shmem rows=8 k_unroll=1 use_hoist=0"), (ws, 8, "shmem", 2, 0, "Apple AGX 1-warp shmem rows=8 k_unroll=2 use_hoist=0"), (ws * 4, 6, "hybrid", 1, 1, "Apple AGX 4-warp hybrid rows=6 k_unroll=1"), (ws, 6, "shmem", 1, 1, "Apple AGX 1-warp shmem rows=6 k_unroll=1")):
                    _add_seed("glsl_variant", replace(base_g, block_size=bs, num_rows=rows, reduction=red, k_unroll=ku, use_hoist=hoist, q8_0_load_u32=1 if (quant_type == "q8_0" and hoist == 0) else 0, origin="agx_decode_seed"), desc)
            elif int(math.log2(max(2, profile.warp_size))) >= 4:
                _add_seed("glsl_variant", replace(base_g, block_size=profile.warp_size * 2, num_rows=4, reduction="subgroup_no_shmem", k_unroll=2, lane_perm=WarpLanePermGF2.xor_swap_groups(int(math.log2(max(2, profile.warp_size))), 1, 0, 2), origin="gf2_seed"), "Multi-subgroup GF(2) lane perm + k_unroll=2")
        elif op == "mul_mm_cm1":
            if profile.is_nvidia and profile.coopmat_support and n > 64 and (profile.warp_size, profile.coopmat_m, profile.coopmat_n, profile.coopmat_k) == (32, 16, 16, 16):
                alias_ok = 1 if (base_g.f16acc == 1 and quant_type != "bf16") else 0
                for bk_s in (64, 32):
                    _add_seed("glsl_variant", replace(base_g, block_size=256, bm=128, bn=128, bk=bk_s, wm=32, wn=64, wmiter=2, shmem_pad=4, b_row_major=1, stage_alias_buf_a=alias_ok, load_unroll=1, k_loop_unroll=1, swizzle_a=None, swizzle_b=None, origin="turing_cm1_8warp_seed"), f"Turing 8-warp 128x128 BK={bk_s} WM=32 WN=64 coopmat tile")
            if not profile.is_nvidia:
                _add_seed("glsl_variant", replace(base_g, k_loop_unroll=0, origin="seeded"), "Coopmat rolled inner K loop to bound VGPRs")
                _add_seed("glsl_variant", replace(base_g, load_unroll=0, origin="seeded"), "Coopmat rolled global-to-shmem B/A loads")
        env_props: List[Tuple[Tuple[Tuple[str, str], ...], str]] = []
        if op.startswith("mul_mm") and not profile.is_cpu and quant_type in _MM_WIDE_P16_QUANTS:
            alt_w = "1" if profile.is_nvidia else "0"
            env_props.append(((("GGML_VK_MM_WIDE_P16", alt_w),), f"Toggle GGML_VK_MM_WIDE_P16={alt_w} for sector-replay/BW balance"))
        if profile.is_agx:
            env_props.extend([((("GGML_VK_AGX_ID_BK", "64"),), "Test AGX MoE BK=64 dispatch override"), ((("GGML_VK_AGX_SMALL_M_LARGE", "0"),), "Test AGX small-M subgroup vs large-WG tradeoff")])
        for ep, ed in env_props:
            if validate_env_overrides_for_target(ep, base_g, profile, forwarded_env_keys=forwarded_env_keys)[0]:
                _add_seed("dispatch_env", base_g, ed, env=ep)
    parents = list(elites) or [FlywheelCandidate(f"base_{base_g.genome_id()}", "dispatch_env", base_g, (), 0, None, "Baseline anchor", "seed")]
    allowed_ops = _allowed_operators_for_op(op)
    for idx in range(budget * 6):
        p = parents[idx % len(parents)]
        if len(parents) >= 2 and idx % 3 == 2:
            p2 = parents[(idx + 1) % len(parents)]
            raw_pool.append(("hybrid_crossover", crossover(p.genome, p2.genome, rng, profile), p.env_overrides, p.candidate_id, f"Crossover({p.candidate_id}, {p2.candidate_id})", "pipeline"))
        else:
            sel_op = operator_bandit.select(rng, allowed=allowed_ops) if operator_bandit is not None else rng.choice(allowed_ops)
            g_mut, actual_op = mutate_with_operator(p.genome, rng, profile, n_cols=n, operator=sel_op)
            raw_pool.append(("glsl_variant", g_mut, p.env_overrides, p.candidate_id, f"Mutate[{actual_op}]({p.candidate_id})", actual_op))
    base_extra = dict(base_g.extra) if base_g.extra else {}
    immigrant_pool = []
    for _ in range(max(budget * 8, 32)):
        g_rnd = sample_random_genome(rng, profile, op, quant_type, m=m, n=n, k=k)
        immigrant_pool.append(("glsl_variant", replace(g_rnd, extra=dict(base_extra)) if (base_extra and not g_rnd.extra) else g_rnd, (), None, f"Exploratory immigrant ({op})", rng.choice(allowed_ops)))
    base_sig = hashlib.sha256(canonical_json_dumps({"genome": base_g.canonical_dict(), "env": []}).encode("utf-8")).hexdigest()[:16]
    base_exec_sig = _safe_exec_sig(base_g, ())
    scored_struct: List[Tuple[int, float, int, str, str, FlywheelCandidate]] = []
    scored_imm: List[Tuple[int, float, int, str, str, FlywheelCandidate]] = []
    local_exec_seen: set[str] = set()
    def _collect(src: Sequence[Tuple[str, KernelGenome, Tuple[Tuple[str, str], ...], Optional[str], str, str]], dst: List[Tuple[int, float, int, str, str, FlywheelCandidate]], cap: int) -> None:
        for oidx, (axis, g, env_ov, pid, rat, op_cat) in enumerate(src):
            if len(dst) >= cap:
                break
            if is_falsified_on_device(g, profile) is not None or (op == "mul_mm_scalar" and ((g.bm // max(1, g.wm)) * (g.bn // max(1, g.wn)) != (g.block_size // max(1, g.warp_size)) or (not _valid_scalar_warp_tiles(g.bm, g.bn, g.block_size, g.warp_size) and g.genome_id() != base_g.genome_id()))):
                continue
            sig = hashlib.sha256(canonical_json_dumps({"genome": g.canonical_dict(), "env": [list(p) for p in sorted(env_ov)]}).encode("utf-8")).hexdigest()[:16]
            if (sig == base_sig and not env_ov) or sig in seen_signatures:
                continue
            esig = _safe_exec_sig(g, tuple(sorted(env_ov)))
            if (esig == base_exec_sig and not env_ov) or esig in exec_seen or esig in local_exec_seen:
                if neutral_dedup_counter is not None:
                    neutral_dedup_counter[0] += 1
                continue
            local_exec_seen.add(esig)
            acq = 0.0
            if surrogate is not None and surrogate.is_fitted:
                try:
                    pred = surrogate.predict(SpirvStaticFeatureExtractor.extract_vector(spv_bytes=None, genome=g))
                    if pred is not None and math.isfinite(pred):
                        acq = pred + (0.5 * math.sqrt(max(0.0, surrogate.cv_mse) / max(1.0, float(surrogate.observation_count))) if surrogate.cv_mse is not None else 0.0)
                except ValueError:
                    acq = 0.0
            elif surrogate is not None:
                pf = static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=False, require_zero_spills=False)
                acq = pf.static_score if pf.passed else -1e9
            dst.append((1 if (generation == 0 and op_cat == "seed") else 0, acq, -oidx, sig, esig, FlywheelCandidate(f"fw_g{generation}_{axis[:3]}_{sig[:10]}", axis, g, tuple(sorted(env_ov)), generation, pid, rat, op_cat)))
    _collect(raw_pool, scored_struct, budget * 3)
    _collect(immigrant_pool, scored_imm, max(budget * 2, 8))
    skey = (lambda x: (x[0], x[1], x[2])) if (surrogate is not None and surrogate.is_fitted) else (lambda x: (x[0], x[2]))
    scored_struct.sort(key=skey, reverse=True)
    scored_imm.sort(key=skey, reverse=True)
    selected, non_seeds = [x for x in scored_struct if x[0] == 1][:budget], [x for x in scored_struct if x[0] == 0]
    rem = budget - len(selected)
    if rem > 0:
        eq = min(rem, min(len(scored_imm), max(1, (budget * 3 + 5) // 10)) if budget >= 3 else (1 if (budget == 2 and rem >= 2 and scored_imm) else 0))
        ps, pi = non_seeds[: rem - eq], scored_imm[:eq]
        selected.extend(ps + pi)
        if len(selected) < budget:
            selected.extend(non_seeds[len(ps) : len(ps) + (budget - len(selected))])
        if len(selected) < budget:
            selected.extend(scored_imm[len(pi) : len(pi) + (budget - len(selected))])
    out: List[FlywheelCandidate] = []
    for _, _, _, sig, esig, cobj in selected[:budget]:
        seen_signatures.add(sig)
        exec_seen.add(esig)
        out.append(cobj)
    return out

@dataclass(frozen=True)
class RemoteRandomControlResult:
    completed: bool
    ok: bool
    parity_ok: bool
    evals_used: int
    budget: int
    speedup_pct: float
    best_genome: Optional[KernelGenome] = None

def _eval_candidate_remote_abba(
    cand: FlywheelCandidate, formal_gate: FormalGateResult, diagnosis: CeilingDiagnosis, config: FlywheelConfig,
    base_genome: KernelGenome, *, profile: Optional[DeviceProfile] = None,
    remote_random_control: Optional[RemoteRandomControlResult] = None,
) -> AbbaMeasurement:
    """Adapter bridging hardware_eval.run_remote_abba into Flywheel AbbaMeasurement."""
    if formal_gate.emitted is None or formal_gate.baseline_emitted is None:
        raise RuntimeError("Missing compiled EmittedShader for remote ABBA evaluation")
    unsupported = [k for k, _ in cand.env_overrides if k not in REMOTE_FORWARDED_ENV_KEYS]
    _check(bool(unsupported), f"Remote adapter does not forward env_overrides: {unsupported}")
    cold_kw: Dict[str, Any] = {"cold_pool_mib": config.cold_pool_mib} if config.cold_pool_mib > 0 else {}
    res: AbbaResult = run_remote_abba(
        base_genome, formal_gate.baseline_emitted, cand.genome, formal_gate.emitted, config.m, config.n, config.k,
        host=config.eval_host or get_remote_host(), gpu_index=config.eval_gpu_index, max_vram_mib=config.max_vram_mib,
        warmup=config.warmup, iters=config.iters, rounds=config.rounds, seed=config.seed + cand.generation,
        profile=profile, env_overrides=cand.env_overrides, **cold_kw,
    )
    rc = remote_random_control
    rc_kw: Dict[str, Any] = {
        "random_control_speedup_pct": 0.0 if rc is None else float(rc.speedup_pct),
        "random_control_completed": False if rc is None else bool(rc.completed),
        "random_control_evals": None if rc is None else int(rc.evals_used),
        "random_control_budget": None if rc is None else int(rc.budget),
        "random_control_ok": None if rc is None else bool(rc.ok),
        "random_control_parity_ok": None if rc is None else bool(rc.parity_ok),
        "cold_pool_bytes": res.cold_pool_bytes, "eval_source": f"remote_ssh:{config.eval_host or get_remote_host()}:gpu{config.eval_gpu_index}",
    }
    if not res.ok:
        fb = _strict_non_bool_float(diagnosis.baseline_us, "diagnosis.baseline_us", strictly_positive=True)
        _pos = lambda v: float(v) if (type(v) in (int, float) and math.isfinite(float(v)) and float(v) > 0.0) else fb
        _nn = lambda v, d: float(v) if (type(v) in (int, float) and math.isfinite(float(v)) and float(v) >= 0.0) else d
        err_msg = res.error.strip() if isinstance(res.error, str) else str(res.error or "").strip()
        return AbbaMeasurement(False, _pos(res.a_median_us), _pos(res.b_median_us), bool(res.a_parity_ok), bool(res.b_parity_ok), bool(res.ab_parity_ok), None, res.b_reg_count, res.b_shmem_bytes, res.b_stack_bytes, _nn(res.b_nmse, 1.0), _nn(res.max_ab_diff, 0.0), 0.0, None, None, error=err_msg or "remote_abba_failed", **rc_kw)
    a_us, b_us = _strict_non_bool_float(res.a_median_us, "abba.a_median_us", strictly_positive=True), _strict_non_bool_float(res.b_median_us, "abba.b_median_us", strictly_positive=True)
    spills = ((res.b_spill_count or 0) + max(1, res.b_stack_bytes // 4)) if (res.b_stack_bytes is not None and res.b_stack_bytes > 0) else (0 if (res.b_spill_count is None and res.b_stack_bytes == 0) else res.b_spill_count)
    return AbbaMeasurement(res.ok, a_us, b_us, res.a_parity_ok, res.b_parity_ok, res.ab_parity_ok, spills, res.b_reg_count, res.b_shmem_bytes, res.b_stack_bytes, res.b_nmse, res.max_ab_diff, res.b_gflops, res.ci95_low_pct, res.ci95_high_pct, error="", **rc_kw)

def _run_remote_random_control(
    *, profile: DeviceProfile, base_genome: KernelGenome, config: FlywheelConfig, out_dir: Path,
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
) -> Optional[RemoteRandomControlResult]:
    """Execute an equal-budget paired random-search hardware control on config.eval_host (fail-closed)."""
    rng, rc_budget = random.Random(config.seed + 9973), int(config.max_generations * config.candidates_per_generation)
    valid_evals, best_spd, best_rg, b_fails = 0, 0.0, base_genome, 0
    seen_random: List[KernelGenome] = []
    cold_kw: Dict[str, Any] = {"cold_pool_mib": config.cold_pool_mib} if config.cold_pool_mib > 0 else {}
    for trial in range(max(rc_budget * 25, 250)):
        if valid_evals >= rc_budget:
            break
        rg = sample_random_genome(rng, profile, config.op, config.quant_type, m=config.m, n=config.n, k=config.k)
        if rg == base_genome or rg in seen_random:
            continue
        seen_random.append(rg)
        fg = verify_candidate_static_and_formal(
            FlywheelCandidate(f"rc_trial_{trial}", "glsl_variant", rg, (), 0, None, "Paired random-search hardware control"),
            profile, base_genome=base_genome, m=config.m, n=config.n, k=config.k, compile_spirv=config.compile_spirv,
            max_allowed_spills=config.max_allowed_spills, use_glslc_opt=config.use_glslc_opt, out_dir=out_dir,
            include_dir=config.include_dir, cert_builder=cert_builder, trace_builder=trace_builder, forwarded_env_keys=forwarded_env_keys,
        )
        if not fg.passed or fg.emitted is None or fg.baseline_emitted is None:
            continue
        res = run_remote_abba(base_genome, fg.baseline_emitted, rg, fg.emitted, config.m, config.n, config.k, host=config.eval_host or get_remote_host(), gpu_index=config.eval_gpu_index, max_vram_mib=config.max_vram_mib, warmup=config.warmup, iters=config.iters, rounds=config.rounds, seed=config.seed + 777 + trial, profile=profile, **cold_kw)
        if not res.ok or not res.a_parity_ok:
            return None
        if not (res.b_parity_ok and res.ab_parity_ok):
            b_fails += 1
            if b_fails >= max(rc_budget, 2):
                return None
            continue
        valid_evals += 1
        if float(res.speedup_pct) > best_spd:
            best_spd, best_rg = float(res.speedup_pct), rg
    return RemoteRandomControlResult(True, True, True, valid_evals, rc_budget, best_spd, best_rg) if valid_evals == rc_budget else None

def apply_e2e_kill_gate_feedback(archive: ConstrainedMapElitesArchive, e2e_entries: Sequence[Dict[str, Any]]) -> int:
    return record_e2e_kill_gate_feedback(archive, e2e_entries)

def export_verified_flywheel_patch(archive: ConstrainedMapElitesArchive, profile: DeviceProfile, out_patch: Path, *, min_speedup_pct: float = 5.0, repo_root: Path = REPO_ROOT, require_hardware: bool = True) -> Tuple[Optional[Path], Optional[str], Optional[bool]]:
    """Export verified archive winners to a git-apply-checked unified diff if supported."""
    exporter = next((exp for cond, gw, exp in ((profile.is_intel and not profile.coopmat_support, get_verified_intel_gen9_winners, export_intel_gen9_patch), (profile.is_nvidia, get_verified_turing_winners, export_turing_patch), (profile.is_amd and not profile.coopmat_support, get_verified_amd_rdna2_winners, export_amd_rdna2_patch)) if cond and gw(archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)), None)
    if exporter is None:
        return None, None, None
    with tempfile.TemporaryDirectory() as td:
        arch_p = Path(td) / "archive.json"
        archive.save(arch_p)
        exported = exporter(arch_p, out_patch, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware)
    txt = exported.read_text(encoding="utf-8")
    _ensure_ascii_text(txt, "exported_flywheel_patch")
    sha = patch_sha256(exported)
    if not txt.strip():
        return exported, sha, True
    chk = subprocess.run(["git", "apply", "--check", str(exported)], cwd=str(repo_root), capture_output=True, text=True, check=False)
    if chk.returncode != 0:
        raise RuntimeError(f"git apply --check failed on {exported}: {chk.stderr.strip()}")
    return exported, sha, True

def run_flywheel_generation(
    *, generation: int, candidates: Sequence[FlywheelCandidate], profile: DeviceProfile,
    db: BootstrapIslandEvolutionDB, archive: ConstrainedMapElitesArchive, diagnosis: CeilingDiagnosis,
    config: FlywheelConfig, base_genome: KernelGenome,
    evaluator: Optional[Callable[[FlywheelCandidate, FormalGateResult, CeilingDiagnosis], AbbaMeasurement]],
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    out_dir: Optional[Path] = None, forwarded_env_keys: Optional[AbstractSet[str]] = None,
    remote_random_control: Any = _UNSET_REMOTE_RC, surrogate: Optional[OnlineRidgeSurrogate] = None,
    operator_bandit: Optional[UCB1OperatorBandit] = None,
) -> Tuple[GenerationReport, Optional[CandidateOutcome], float, float]:
    """Execute one complete compile -> prove -> eval -> admit generation."""
    outcomes: List[CandidateOutcome] = []
    evaluated_count = formal_rejected = admitted_count = 0
    best_out: Optional[CandidateOutcome] = None
    best_speedup, best_sol = 0.0, diagnosis.sol_score.sol_ratio
    arch_dev = _archive_device_name(profile)
    rkey, s_reg = regime_key(arch_dev, config.op, config.quant_type, config.m, config.n, config.k), f"{config.op}_{config.quant_type}_{config.m}x{config.n}x{config.k}"
    arch_base = replace(base_genome, device_profile=arch_dev)
    rc_resolved = remote_random_control is not _UNSET_REMOTE_RC
    eff_rc: Optional[RemoteRandomControlResult] = remote_random_control if rc_resolved else None
    def _reject(cand: FlywheelCandidate, fg: FormalGateResult, meas: Optional[AbbaMeasurement], adm: Optional[AdmissionVerdict], rej: Tuple[str, ...]) -> None:
        if operator_bandit is not None:
            operator_bandit.update(cand.operator_category, 0.0, won=False)
        db._step += 1
        db.rejected_log.append(GateDecision(cand.candidate_id, profile.name, s_reg, False, rej))
        outcomes.append(CandidateOutcome(cand, fg, meas, adm, False, False, rej))
    for cand in candidates:
        fg = verify_candidate_static_and_formal(cand, profile, base_genome=base_genome, m=config.m, n=config.n, k=config.k, compile_spirv=config.compile_spirv, max_allowed_spills=config.max_allowed_spills, use_glslc_opt=config.use_glslc_opt, out_dir=out_dir or config.out_dir, include_dir=config.include_dir, cert_builder=cert_builder, trace_builder=trace_builder, forwarded_env_keys=forwarded_env_keys)
        if not fg.passed:
            formal_rejected += 1
            _reject(cand, fg, None, None, fg.reasons or ("formal_gate_rejected",))
            continue
        if evaluator is not None:
            meas_raw = evaluator(cand, fg, diagnosis)
        elif config.eval_host is not None:
            if not rc_resolved:
                rc_resolved, rc_dir = True, out_dir or config.out_dir
                if rc_dir is None:
                    with tempfile.TemporaryDirectory() as td:
                        eff_rc = _run_remote_random_control(profile=profile, base_genome=base_genome, config=config, out_dir=Path(td), cert_builder=cert_builder, trace_builder=trace_builder, forwarded_env_keys=forwarded_env_keys)
                else:
                    eff_rc = _run_remote_random_control(profile=profile, base_genome=base_genome, config=config, out_dir=rc_dir, cert_builder=cert_builder, trace_builder=trace_builder, forwarded_env_keys=forwarded_env_keys)
            meas_raw = _eval_candidate_remote_abba(cand, fg, diagnosis, config, base_genome, profile=profile, remote_random_control=eff_rc)
        else:
            raise RuntimeError("No ABBA evaluator or eval_host configured for flywheel run")
        evaluated_count += 1
        meas = validate_abba_measurement(meas_raw)
        reasons: List[str] = []
        allow_missing = bool(config.allow_missing_pipeline_stats and fg.prefilter is not None and fg.prefilter.passed and fg.prefilter.est_spills <= config.max_allowed_spills and meas.stack_bytes in (None, 0) and meas.ci95_low_pct is not None and meas.ci95_low_pct > 0.0)
        _add_if(reasons, not meas.ok, "abba_eval_failed")
        _add_if(reasons, not meas.ok and bool(meas.error), f"abba_eval_error:{meas.error}")
        _add_if(reasons, not (meas.a_parity_ok and meas.b_parity_ok and meas.ab_parity_ok), "parity_failed")
        _add_if(reasons, meas.spills is None and not allow_missing, "unknown_spill_counter")
        _add_if(reasons, meas.reg_count is None and not allow_missing, "unknown_reg_counter")
        _add_if(reasons, meas.reg_count is not None and meas.reg_count <= 0, "invalid_zero_reg_counter")
        if meas.ci95_low_pct is None or meas.ci95_high_pct is None:
            reasons.append("missing_ci95_bounds")
        elif meas.ci95_low_pct > meas.ci95_high_pct:
            reasons.append("invalid_ci95_bounds")
        elif meas.ci95_low_pct <= config.aa_noise_floor_pct:
            reasons.append(f"ci95_below_aa_noise_floor:{meas.ci95_low_pct:.2f}%<={config.aa_noise_floor_pct:.2f}%")
        _add_if(reasons, not meas.random_control_completed, "random_control_not_completed")
        spd = meas.speedup_pct()
        _add_if(reasons, config.min_speedup_pct > 0.0 and spd < config.min_speedup_pct, f"speedup_below_threshold:{spd:.2f}%<{config.min_speedup_pct:.2f}%")
        _add_if(reasons, not beats_random_control(spd, meas.random_control_speedup_pct), f"did_not_beat_random_control:{spd:.2f}%<={meas.random_control_speedup_pct:.2f}%")
        if surrogate is not None and meas.ok and meas.a_parity_ok and meas.b_parity_ok and meas.ab_parity_ok and meas.candidate_us > 0.0:
            eff_gf = meas.gflops if meas.gflops > 0.0 else (diagnosis.flops / (meas.candidate_us * 1e3))
            if math.isfinite(eff_gf) and eff_gf > 0.0:
                spv_b: Optional[bytes] = None
                if fg.emitted is not None and fg.emitted.spv_path.is_file():
                    try:
                        spv_b = fg.emitted.spv_path.read_bytes()
                    except OSError:
                        spv_b = None
                try:
                    surrogate.add_observation(SpirvStaticFeatureExtractor.extract_vector(spv_bytes=spv_b, genome=cand.genome), float(eff_gf))
                    surrogate.fit()
                except ValueError:
                    pass
        spills_val = meas.spills if meas.spills is not None else (int(fg.prefilter.est_spills) if (allow_missing and fg.prefilter is not None) else (config.max_allowed_spills + 1))
        eval_kind = "hardware" if meas.eval_source.startswith(("remote_ssh:", "hardware:")) else "replay"
        verdict = admit_evolved_candidate(candidate_id=cand.candidate_id, island=profile.name, shape_regime=s_reg, kernel_family=f"{config.op}_{config.quant_type}_{cand.axis}", profile=profile, cert=fg.cert, trace=fg.trace, measured_us=meas.candidate_us, bytes_moved=diagnosis.bytes_moved, flops=diagnosis.flops, baseline_us=meas.baseline_us, spills=spills_val, max_allowed_spills=config.max_allowed_spills, compiler_ok=bool(fg.emitted is not None and fg.emitted.spirv_valid), numerical_pass=bool(meas.a_parity_ok and meas.b_parity_ok and meas.ab_parity_ok and meas.ok), non_regression_pass=bool(meas.candidate_us <= meas.baseline_us), bindings=fg.bindings, expected_cert_profile=cert_profile_for_device(profile), event_cert=fg.event_cert, genome=None, m=config.m, n=config.n, k=config.k, compile_spirv=False, gate=db.gate, lineage={"axis": cand.axis, "generation": generation, "parent_id": cand.parent_id}, diagnostics={"env_overrides": cand.env_dict(), "spv_sha256": fg.candidate_spv_sha256, "reg_count": meas.reg_count, "speedup_pct": spd, "eval_kind": eval_kind, "eval_source": meas.eval_source, "genome": cand.genome.to_dict()})
        reasons.extend(r for r in verdict.reasons if r not in reasons)
        cand_sol_r = verdict.sol_score.sol_ratio if verdict.sol_score is not None else 0.0
        _add_if(reasons, cand_sol_r > _anomaly_limit(None if meas.cold_pool_bytes is None else int(meas.cold_pool_bytes)) and "roof_calibration_anomaly_over_100" not in reasons, "roof_calibration_anomaly_over_100")
        reg_ok = (meas.reg_count is not None and meas.reg_count > 0) or (meas.reg_count is None and allow_missing)
        if verdict.admitted and not reasons and verdict.candidate is not None and reg_ok and meas.ci95_low_pct is not None and meas.ci95_high_pct is not None and meas.random_control_completed:
            db.add(verdict.candidate)
            admitted_count += 1
            occ_val, stat_sc = (fg.prefilter.occupancy.occupancy, fg.prefilter.static_score) if fg.prefilter is not None else (0.5, 1.0)
            eff_gf = meas.gflops if meas.gflops > 0.0 else (diagnosis.flops / (meas.candidate_us * 1e3))
            arch_g = replace(cand.genome, device_profile=arch_dev)
            bd_sh = meas.shmem_bytes if meas.shmem_bytes is not None else (fg.prefilter.shmem_bytes if fg.prefilter is not None else 0)
            inserted = archive.insert(rkey, ArchiveEntry(arch_g, True, eval_kind, eff_gf, meas.candidate_us, eff_gf, meas.reg_count, meas.shmem_bytes, meas.stack_bytes, meas.nmse, occ_val, (occupancy_bin(occ_val), shmem_bin(bd_sh), arch_g.layout_class_bin()), stat_sc))
            archive.regimes[rkey] = dict(sorted(archive.regimes[rkey].items()))
            arch_best = archive.best_entry(rkey, feasible_only=True)
            if arch_best is not None and arch_best.genome.genome_id() == arch_g.genome_id():
                rnd_abba = {"speedup_pct": meas.random_control_speedup_pct, **({"ok": meas.random_control_ok} if meas.random_control_ok is not None else {}), **({"parity_ok": meas.random_control_parity_ok} if meas.random_control_parity_ok is not None else {})}
                rnd_best = replace(eff_rc.best_genome, device_profile=arch_dev) if (eff_rc is not None and eff_rc.best_genome is not None) else arch_base
                rnd_rcpt = {"completed": bool(meas.random_control_completed), "best_genome": rnd_best.to_dict(), "abba_vs_baseline": rnd_abba, **({"evals_used": meas.random_control_evals} if meas.random_control_evals is not None else {}), **({"budget": meas.random_control_budget} if meas.random_control_budget is not None else {})}
                archive.abba_receipts[rkey] = {"regime": rkey, "device": arch_dev, "device_identity": {"profile_name": profile.name, "canonical_export_key": arch_dev, "vendor": profile.vendor, "arch": profile.arch, "driver_backend": profile.driver_backend}, "quant": config.quant_type, "op": config.op, "eval_kind": eval_kind, "eval_source": meas.eval_source, "baseline": {"genome": arch_base.to_dict()}, "map_elites_best": {"genome": arch_g.to_dict(), "gflops": eff_gf}, "map_elites_abba": {"ok": True, "a_parity_ok": meas.a_parity_ok, "b_parity_ok": meas.b_parity_ok, "ab_parity_ok": meas.ab_parity_ok, "speedup_pct": spd, "ci95_low_pct": meas.ci95_low_pct, "ci95_high_pct": meas.ci95_high_pct}, "random_search_control": rnd_rcpt, "spv_sha256": fg.candidate_spv_sha256, **({"budget": meas.random_control_budget} if meas.random_control_budget is not None else {})}
            if operator_bandit is not None:
                operator_bandit.update(cand.operator_category, max(0.01, spd), won=True)
            out_item = CandidateOutcome(cand, fg, meas, verdict, True, inserted, ())
            if best_out is None or spd > best_speedup:
                best_out, best_speedup, best_sol = out_item, spd, max(best_sol, cand_sol_r)
            outcomes.append(out_item)
        else:
            _reject(cand, fg, meas, verdict, tuple(reasons) or ("admission_rejected",))
    return GenerationReport(generation, evaluated_count, formal_rejected, admitted_count, None if best_out is None else best_out.candidate.candidate_id, best_speedup, best_sol, 0 if admitted_count > 0 else 1, tuple(outcomes)), best_out, best_speedup, best_sol

def run_flywheel_loop(
    config: FlywheelConfig, *,
    evaluator: Optional[Callable[[FlywheelCandidate, FormalGateResult, CeilingDiagnosis], AbbaMeasurement]] = None,
    sealed_profile: Optional[Mapping[str, Any]] = None,
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    e2e_kill_gate_entries: Optional[Sequence[Dict[str, Any]]] = None,
    e2e_kill_gate_evaluator: Optional[Callable[[ConstrainedMapElitesArchive], Sequence[Dict[str, Any]]]] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None, initial_db: Optional[BootstrapIslandEvolutionDB] = None,
) -> FlywheelResult:
    """Execute full closed-loop bootstrap -> diagnose -> generate -> compile+prove -> eval -> admit -> export."""
    raw_sealed, gpu_prof, _, _ = bootstrap_target_profile(sealed_profile=sealed_profile, probe_json=config.probe_json, reference_probe_name=config.reference_probe_name)
    db, archive = (initial_db if initial_db is not None else build_bootstrap_evolution_db(raw_sealed, seed=config.seed)), ConstrainedMapElitesArchive()
    capped_cold = min(int(config.cold_pool_mib), max(0, int(config.max_vram_mib) - 8)) if (config.cold_pool_mib > 0 and config.max_vram_mib is not None) else max(0, int(config.cold_pool_mib))
    diagnosis = diagnose_ceiling_gap(gpu_prof, config.op, config.quant_type, config.m, config.n, config.k, config.baseline_us, target_sol_ratio=config.target_sol_ratio, floor_sol_ratio=config.floor_sol_ratio, measured_stream_bw_gbs=config.measured_stream_bw_gbs, native_roof_bw_gbs=config.native_roof_bw_gbs, measured_peak_tflops=config.measured_peak_tflops, cold_pool_bytes=(capped_cold * 1024 * 1024) if capped_cold > 0 else None)
    _early = lambda reason: FlywheelResult(reason, diagnosis, (), None, diagnosis.sol_score.sol_ratio, 0.0, None, None, None, 0, str(raw_sealed["profile_sha256"]), len(db.retained_candidates()), len(db.rejected_log), db, archive)
    limit = (roof.ROOF_ANOMALY_PCT / 100.0) if (diagnosis.cold_pool_bytes or diagnosis.bytes_moved) >= roof.COLD_DRAM_THRESHOLD_BYTES else 1.0
    if diagnosis.roof_verdict == "anomaly_over_100" or diagnosis.sol_score.sol_ratio > limit:
        return _early("roof_calibration_anomaly_over_100")
    if diagnosis.sol_score.sol_ratio >= config.target_sol_ratio:
        return _early("baseline_search_target_reached")
    eff_prof = replace(gpu_prof, peak_bw_gbs=config.measured_stream_bw_gbs or gpu_prof.peak_bw_gbs, peak_fp16_tflops=config.measured_peak_tflops or gpu_prof.peak_fp16_tflops)
    base_genome = baseline_genome(eff_prof, config.op, config.quant_type, config.m, config.n, config.k)
    elites: List[FlywheelCandidate] = []
    stepping_stones: List[Tuple[float, FlywheelCandidate]] = []
    seen_sigs, seen_exec_sigs, neutral_dedup = set(), set(), [0]
    surrogate, op_bandit = OnlineRidgeSurrogate(min_observations=5, n_folds=5, seed=config.seed), UCB1OperatorBandit(operators=_allowed_operators_for_op(config.op))
    island_migrations, pending_donors, generations = [], [], []
    island_resets_used = donor_migrations_consumed = stagnation_streak = 0
    global_best: Optional[CandidateOutcome] = None
    global_best_speedup, global_best_sol, stopped_reason = 0.0, diagnosis.sol_score.sol_ratio, "max_generations_reached"
    with tempfile.TemporaryDirectory() as tmp_spv_dir:
        eff_out_dir = config.out_dir or Path(tmp_spv_dir)
        remote_rc = _run_remote_random_control(profile=eff_prof, base_genome=base_genome, config=config, out_dir=eff_out_dir, cert_builder=cert_builder, trace_builder=trace_builder, forwarded_env_keys=forwarded_env_keys) if (evaluator is None and config.eval_host is not None) else None
        for gen in range(config.max_generations):
            cands = generate_flywheel_candidates(eff_prof, config.op, config.quant_type, config.m, config.n, config.k, generation=gen, elites=list(elites) if elites else [cs for _, cs in stepping_stones[:4]], seen_signatures=seen_sigs, budget=config.candidates_per_generation, seed=config.seed, forwarded_env_keys=forwarded_env_keys, surrogate=surrogate, operator_bandit=op_bandit, include_dir=config.include_dir, seen_exec_signatures=seen_exec_sigs, neutral_dedup_counter=neutral_dedup)
            if pending_donors:
                merged, msigs = [], set()
                for src_c, add_seen in ((pending_donors, True), (cands, False)):
                    for c_it in src_c:
                        if not add_seen and len(merged) >= config.candidates_per_generation:
                            break
                        csig = f"{c_it.axis}|{c_it.genome.genome_id()}|{c_it.env_overrides}"
                        if csig not in msigs:
                            merged.append(c_it)
                            msigs.add(csig)
                            if add_seen:
                                seen_sigs.add(csig)
                cands, pending_donors = merged[: config.candidates_per_generation], []
            if not cands:
                stopped_reason = "no_feasible_candidates"
                break
            rep, gen_best, gen_spd, gen_sol = run_flywheel_generation(generation=gen, candidates=cands, profile=eff_prof, db=db, archive=archive, diagnosis=diagnosis, config=config, base_genome=base_genome, evaluator=evaluator, cert_builder=cert_builder, trace_builder=trace_builder, out_dir=eff_out_dir, forwarded_env_keys=forwarded_env_keys, remote_random_control=remote_rc, surrogate=surrogate, operator_bandit=op_bandit)
            for oc in rep.outcomes:
                mc = oc.measurement
                if mc is not None and mc.ok and mc.a_parity_ok and mc.b_parity_ok and mc.ab_parity_ok and (mc.spills is None or mc.spills <= config.max_allowed_spills) and mc.candidate_us < mc.baseline_us and all(ex.genome.genome_id() != oc.candidate.genome.genome_id() for _, ex in stepping_stones):
                    stepping_stones.append((mc.speedup_pct(), oc.candidate))
            stepping_stones = sorted(stepping_stones, key=lambda pair: pair[0], reverse=True)[:4]
            if gen_best is not None and gen_spd > global_best_speedup:
                global_best, global_best_speedup, global_best_sol, elites, stagnation_streak = gen_best, gen_spd, max(global_best_sol, gen_sol), [gen_best.candidate, *elites][:4], 0
            else:
                stagnation_streak += 1
            generations.append(replace(rep, stagnation_streak=stagnation_streak))
            any_anom = any("roof_calibration_anomaly_over_100" in oc.reasons or ((float(oc.admission.sol_score.sol_ratio) if (oc.admission and oc.admission.sol_score) else 0.0) > _anomaly_limit(None if (oc.measurement is None or oc.measurement.cold_pool_bytes is None) else int(oc.measurement.cold_pool_bytes))) for oc in rep.outcomes)
            gb_ws = int(global_best.measurement.cold_pool_bytes) if (global_best and global_best.measurement and global_best.measurement.cold_pool_bytes is not None) else None
            if any_anom or global_best_sol > _anomaly_limit(gb_ws):
                stopped_reason = "roof_calibration_anomaly_over_100"
                break
            if global_best_sol >= config.target_sol_ratio:
                stopped_reason = "search_target_reached"
                break
            if stagnation_streak >= config.stagnation_limit:
                if island_resets_used < config.max_island_resets and bool(db.islands.get(eff_prof.name)):
                    reset_evt = dict(db.reset_island(eff_prof.name, reason="stagnation_migration"))
                    island_resets_used, stagnation_streak = island_resets_used + 1, 0
                    mig_rng, fresh_anchors, consumed_ids = random.Random(config.seed + 104729 * island_resets_used + gen), elites[:1], []
                    for d_idx, donor in enumerate(list(db.island_donor_inspirations.get(eff_prof.name, []))):
                        hydrated: Optional[KernelGenome] = None
                        for box in (donor.diagnostics, donor.lineage):
                            raw_g = box.get("genome") if isinstance(box, Mapping) else None
                            if isinstance(raw_g, Mapping):
                                try:
                                    cg = replace(KernelGenome.from_dict(dict(raw_g)), device_profile=eff_prof.name, op=config.op, quant_type=config.quant_type, origin=f"donor_{donor.candidate_id}")
                                    if is_falsified_on_device(cg, eff_prof) is None:
                                        hydrated = cg
                                        break
                                except (KeyError, TypeError, ValueError):
                                    hydrated = None
                        if hydrated is None:
                            ag = elites[0].genome if elites else base_genome
                            d_rng = random.Random(int(hashlib.sha256(f"{donor.candidate_id}:{donor.island}:{gen}".encode("utf-8")).hexdigest()[:8], 16))
                            mg, _ = mutate_with_operator(ag, d_rng, eff_prof, n_cols=config.n, category=None)
                            if mg.genome_id() == ag.genome_id():
                                mg = sample_random_genome(d_rng, eff_prof, config.op, config.quant_type, m=config.m, n=config.n, k=config.k)
                            if is_falsified_on_device(mg, eff_prof) is None:
                                hydrated = replace(mg, origin=f"donor_{donor.candidate_id}")
                        if hydrated is not None:
                            dc = FlywheelCandidate(f"donor_r{island_resets_used}_{d_idx}_{hydrated.genome_id()[:8]}", "glsl_variant", hydrated, (), gen + 1, donor.candidate_id, f"Island donor migration from {donor.island}:{donor.candidate_id}", "tile")
                            fresh_anchors.append(dc)
                            pending_donors.append(dc)
                            consumed_ids.append(donor.candidate_id)
                            donor_migrations_consumed += 1
                    for m_idx in range(max(0, 4 - len(fresh_anchors))):
                        rg = sample_random_genome(mig_rng, eff_prof, config.op, config.quant_type, m=config.m, n=config.n, k=config.k)
                        if is_falsified_on_device(rg, eff_prof) is None:
                            fresh_anchors.append(FlywheelCandidate(f"mig_r{island_resets_used}_{m_idx}_{rg.genome_id()[:8]}", "glsl_variant", rg, (), gen + 1, elites[0].candidate_id if elites else None, "Island stagnation reset + exploration anchor", "tile"))
                    reset_evt["consumed_donor_ids"] = consumed_ids
                    island_migrations.append(reset_evt)
                    elites = fresh_anchors[:4]
                    continue
                stopped_reason = "stagnation_early_abort"
                break
    kg_updated = apply_e2e_kill_gate_feedback(archive, e2e_kill_gate_entries) if e2e_kill_gate_entries else 0
    if e2e_kill_gate_evaluator is not None:
        live_entries = list(e2e_kill_gate_evaluator(archive))
        if live_entries:
            kg_updated += apply_e2e_kill_gate_feedback(archive, live_entries)
    exp_path_str = exp_sha = apply_ok = None
    if config.export_patch_path is not None and stopped_reason != "roof_calibration_anomaly_over_100":
        exp_p, exp_sha, apply_ok = export_verified_flywheel_patch(archive, gpu_prof, config.export_patch_path, min_speedup_pct=config.min_speedup_pct, require_hardware=(evaluator is None))
        if exp_p is not None:
            exp_path_str = str(exp_p)
    return FlywheelResult(stopped_reason, diagnosis, tuple(generations), global_best, global_best_sol, global_best_speedup, exp_path_str, exp_sha, apply_ok, kg_updated, str(raw_sealed["profile_sha256"]), len(db.retained_candidates()), len(db.rejected_log), db, archive, tuple(island_migrations), donor_migrations_consumed, op_bandit.to_dict(), surrogate.observation_count, surrogate.is_fitted, neutral_dedup[0])

def _deterministic_self_test_evaluator(cand: FlywheelCandidate, fg: FormalGateResult, diag: CeilingDiagnosis) -> AbbaMeasurement:
    if fg.emitted is None or not fg.emitted.spirv_valid:
        raise RuntimeError("Self-test evaluator should never receive uncompiled SPIR-V")
    gain = (1.22 if cand.genome.k_loop_unroll == 0 else 1.15) if cand.axis == "glsl_variant" else (1.19 if cand.axis == "hybrid_crossover" else 1.07)
    cand_us = diag.baseline_us / gain
    spd = ((diag.baseline_us - cand_us) / cand_us) * 100.0
    return AbbaMeasurement(True, diag.baseline_us, cand_us, True, True, True, 0, 84, fg.prefilter.shmem_bytes if fg.prefilter is not None else 0, 0, 1e-6, 1e-4, diag.flops / (cand_us * 1e3), round(spd - 0.8, 2), round(spd + 0.8, 2), 2.0, "self_test_replay", True)

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SandRunes-Evolve autonomous closed-loop flywheel controller")
    for flag, kw in (
        ("--self-test", {"action": "store_true", "help": "Run fail-closed end-to-end flywheel self-test"}), ("--probe-ref", {"type": str, "default": None, "help": "Named reference probe fixture (e.g., adreno830, apple_m4_kk)"}),
        ("--probe-json", {"type": Path, "default": None, "help": "Path to device probe JSON"}), ("--op", {"type": str, "default": "mul_mm_scalar"}), ("--quant", {"type": str, "default": "q4_K"}),
        ("--m", {"type": int, "default": 4096}), ("--n", {"type": int, "default": 64}), ("--k", {"type": int, "default": 4096}), ("--baseline-us", {"type": float, "default": 16500.0}),
        ("--measured-stream-bw", {"type": float, "default": None}), ("--native-roof-bw", {"type": float, "default": None}), ("--measured-peak-tflops", {"type": float, "default": None}),
        ("--allow-missing-pipeline-stats", {"action": "store_true"}), ("--generations", {"type": int, "default": 12}), ("--candidates", {"type": int, "default": 8}),
        ("--stagnation-limit", {"type": int, "default": 4}), ("--floor-sol", {"type": float, "default": 0.990}), ("--target-sol", {"type": float, "default": 0.999}),
        ("--min-speedup", {"type": float, "default": 0.0}), ("--aa-noise-floor", {"type": float, "default": 0.0}), ("--export-patch", {"type": Path, "default": None}),
        ("--eval-host", {"type": str, "default": None}), ("--gpu-index", {"type": int, "default": 1}), ("--max-vram-mib", {"type": float, "default": None}),
        ("--cold-pool-mib", {"type": int, "default": 0}), ("--seed", {"type": int, "default": 20261214}), ("--json", {"action": "store_true", "help": "Emit canonical finite ASCII JSON output"}),
    ):
        ap.add_argument(flag, **kw)
    return ap

def _run_cli_self_test(as_json: bool) -> int:
    if find_glslc() is None:
        raise RuntimeError("glslc/glslangValidator required for flywheel --self-test (set SANDRUNE_GLSLC or PATH)")
    sealed_i = seal_runtime_profile(raw_probe_from_device_profile(get_device_profile("intel_uhd_gen9"), driver_name="anv"))
    with tempfile.TemporaryDirectory() as td:
        patch_p = Path(td) / "self_test_gen9.patch"
        cfg = FlywheelConfig(op="mul_mm_scalar", quant_type="q4_K", m=4096, n=64, k=4096, baseline_us=18000.0, max_generations=2, candidates_per_generation=4, stagnation_limit=2, target_sol_ratio=0.95, min_speedup_pct=5.0, export_patch_path=patch_p, measured_stream_bw_gbs=38.0, native_roof_bw_gbs=41.0)
        res = run_flywheel_loop(cfg, evaluator=_deterministic_self_test_evaluator, sealed_profile=sealed_i)
        if res.db_admitted_count < 1:
            raise RuntimeError("Flywheel --self-test expected >= 1 admitted winner")
        if not res.git_apply_check_ok or not patch_p.is_file():
            raise RuntimeError("Flywheel --self-test failed to export git-apply-clean patch")
    print(res.to_json() if as_json else f"[flywheel self-test PASS] stopped={res.stopped_reason} admitted={res.db_admitted_count} best_speedup=+{res.best_speedup_pct:.2f}% sol={res.best_sol_ratio:.4f} patch_sha256={res.exported_patch_sha256}")
    return 0

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _run_cli_self_test(args.json)
    if args.eval_host is None:
        raise SystemExit("Either --self-test or --eval-host <configured-remote-host> is required")
    cfg = FlywheelConfig(
        op=args.op, quant_type=args.quant, m=args.m, n=args.n, k=args.k, baseline_us=args.baseline_us,
        probe_json=args.probe_json, reference_probe_name=args.probe_ref, max_generations=args.generations,
        candidates_per_generation=args.candidates, stagnation_limit=args.stagnation_limit, floor_sol_ratio=args.floor_sol,
        target_sol_ratio=args.target_sol, min_speedup_pct=args.min_speedup, aa_noise_floor_pct=args.aa_noise_floor,
        export_patch_path=args.export_patch, measured_stream_bw_gbs=args.measured_stream_bw, native_roof_bw_gbs=args.native_roof_bw,
        measured_peak_tflops=args.measured_peak_tflops, allow_missing_pipeline_stats=args.allow_missing_pipeline_stats,
        eval_host=args.eval_host, eval_gpu_index=args.gpu_index, max_vram_mib=args.max_vram_mib, cold_pool_mib=args.cold_pool_mib, seed=args.seed,
    )
    est_mib = estimate_vram_mib(cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k)
    if cfg.max_vram_mib is not None and est_mib > cfg.max_vram_mib:
        raise RuntimeError(f"Estimated VRAM {est_mib:.1f} MiB > max_vram_mib={cfg.max_vram_mib:.1f} MiB")
    res = run_flywheel_loop(cfg)
    print(res.to_json() if args.json else f"[flywheel DONE] stopped={res.stopped_reason} admitted={res.db_admitted_count} best_speedup=+{res.best_speedup_pct:.2f}% best_sol={res.best_sol_ratio:.4f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
