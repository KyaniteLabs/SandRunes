"""Autonomous closed-loop SandRunes-Evolve flywheel controller.

Connects zero-knowledge bootstrap profiling, ceiling diagnostics, dual-axis
candidate generation (dispatch/env + GLSL shader variants + crossover), portable
glslc/spirv-val compilation, fail-closed static/formal verification (`verify_spirv`),
hardware/pluggable ABBA evaluation, unified admission into
`BootstrapIslandEvolutionDB` + `ConstrainedMapElitesArchive`, stagnation/ceiling
early-abort, E2E kill-gate feedback, and verified `git apply --check` patch export.

Usage:
  python3 -m tools.sandrune.evolve.flywheel --self-test --json
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import bench_memory_roof as roof
from ..sandrune_evolve import GateDecision
from ..verify_spirv import cert_checker, event_verifier
from .bootstrap import (
    RawProbeData,
    _assert_all_finite_json,
    canonical_json_dumps,
    get_reference_probe,
    load_probe_json,
    probe_host_device,
    seal_runtime_profile,
    verify_sealed_profile,
)
from .device_profiles import DeviceProfile, get_device_profile
from .export_patch import (
    export_amd_rdna2_patch,
    export_intel_gen9_patch,
    export_turing_patch,
    get_verified_amd_rdna2_winners,
    get_verified_intel_gen9_winners,
    get_verified_turing_winners,
    patch_sha256,
    record_e2e_kill_gate_feedback,
)
from .gf2_layout import CuTeSwizzle, GeneralShearGF2, WarpLanePermGF2, swizzle_is_active
from .glsl_emitter import (
    SHADERS_DIR,
    EmittedShader,
    emit_and_compile,
    emit_glsl_source,
    executable_signature,
    find_glslc,
    is_valid_spirv_bytes,
    validate_matmul_spirv_semantics,
)
from .hardware_eval import (
    beats_random_control,
    REMOTE_FORWARDED_ENV_KEYS,
    get_remote_host,
    AbbaResult,
    estimate_vram_mib,
    run_remote_abba,
)
from .kernel_space import (
    QUANT_SPECS,
    VALID_OPS,
    KernelGenome,
    UCB1OperatorBandit,
    _allowed_operators_for_op,
    _valid_scalar_warp_tiles,
    baseline_genome,
    crossover,
    is_falsified_on_device,
    mutate_with_operator,
    sample_random_genome,
)
from .map_elites import (
    ArchiveEntry,
    ConstrainedMapElitesArchive,
    occupancy_bin,
    regime_key,
    shmem_bin,
)
from .static_prefilter import (
    OnlineRidgeSurrogate,
    PrefilterVerdict,
    SpirvStaticFeatureExtractor,
    static_prefilter,
)
from .unified_gate import (
    AdmissionVerdict,
    BootstrapIslandEvolutionDB,
    SOLScore,
    admit_evolved_candidate,
    build_bootstrap_evolution_db,
    compute_sol_score,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

SAFE_RUNTIME_ENV_TOGGLES: Dict[str, Tuple[str, ...]] = {
    "GGML_VK_MM_WIDE_P16": ("0", "1"),
    "GGML_VK_AGX_ID_BK": ("32", "64"),
    "GGML_VK_MOE_VEC_MAX_TPE": ("2", "4", "8"),
    "GGML_VK_AGX_SMALL_M_LARGE": ("0", "1"),
}

_MM_WIDE_P16_QUANTS: frozenset[str] = frozenset({
    "q2_0",
    "q5_0",
    "q8_0",
    "q2_K",
    "q3_K",
    "q6_K",
    "tq2_0",
})


def validate_env_overrides_for_target(
    env_overrides: Tuple[Tuple[str, str], ...],
    genome: KernelGenome,
    profile: DeviceProfile,
    *,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
) -> Tuple[bool, str]:
    """Verify every env override is device/op/quant-applicable, non-default, and forwarded by the adapter."""
    if not env_overrides:
        return True, "no_env_overrides"
    eff_forwarded = REMOTE_FORWARDED_ENV_KEYS if forwarded_env_keys is None else forwarded_env_keys
    seen_keys: set[str] = set()
    for key, val in env_overrides:
        if key in seen_keys:
            return False, f"duplicate_env_override:{key}"
        seen_keys.add(key)
        if key not in SAFE_RUNTIME_ENV_TOGGLES:
            return False, f"disallowed_env_override:{key}"
        if val not in SAFE_RUNTIME_ENV_TOGGLES[key]:
            return False, f"disallowed_env_value:{key}={val}"
        if key == "GGML_VK_MM_WIDE_P16":
            if genome.op not in ("mul_mm_cm1", "mul_mm_scalar") or profile.is_cpu:
                return False, f"unapplicable_env_override:{key}:op={genome.op}"
            if genome.quant_type not in _MM_WIDE_P16_QUANTS:
                return False, f"unapplicable_env_override:{key}:quant={genome.quant_type}"
            default_wide = "0" if profile.is_nvidia else "1"
            if val == default_wide:
                return False, f"noop_env_override:{key}={val}_matches_default"
        elif key == "GGML_VK_AGX_ID_BK":
            if not profile.is_agx or "id" not in genome.op:
                return False, f"unapplicable_env_override:{key}"
            if val == "32":
                return False, f"noop_env_override:{key}=32_matches_default"
        elif key == "GGML_VK_AGX_SMALL_M_LARGE":
            if not profile.is_agx or genome.op not in ("mul_mat_vecq", "mul_mat_vec_fp"):
                return False, f"unapplicable_env_override:{key}"
            if val == "1":
                return False, f"noop_env_override:{key}=1_matches_default"
        elif key == "GGML_VK_MOE_VEC_MAX_TPE":
            if "id" not in genome.op:
                return False, f"unapplicable_env_override:{key}"
        if key not in eff_forwarded:
            return False, f"unforwarded_env_override:{key}"
    return True, "ok"

_GLSL_MUTATING_MM_FIELDS = (
    "op",
    "quant_type",
    "swizzle_a",
    "swizzle_b",
    "b_row_major",
    "stage_alias_buf_a",
    "f16acc",
    "shmem_pad",
    "k_loop_unroll",
    "load_unroll",
    "use_uvec4_q4k_a",
)

_GLSL_MUTATING_VEC_FIELDS = (
    "op",
    "quant_type",
    "k_unroll",
    "use_hoist",
    "q8_0_load_u32",
    "lane_perm",
    "reduction",
)


def _strict_non_bool_int(val: Any, name: str, *, min_val: Optional[int] = None) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be strict int, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


def _strict_non_bool_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be int or float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval}")
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {fval}")
    return fval


def _strict_optional_float(
    val: Any,
    name: str,
    *,
    strictly_positive: bool = False,
) -> Optional[float]:
    if val is None:
        return None
    return _strict_non_bool_float(val, name, strictly_positive=strictly_positive)


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _strict_str(val: Any, name: str) -> str:
    if type(val) is not str or not val.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return val


def _ensure_ascii_text(text: str, label: str) -> None:
    for idx, ch in enumerate(text):
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII byte {ch!r} in {label} at index {idx}")


@dataclass(frozen=True)
class FlywheelCandidate:
    candidate_id: str
    axis: str  # "dispatch_env" | "glsl_variant" | "hybrid_crossover"
    genome: KernelGenome
    env_overrides: Tuple[Tuple[str, str], ...] = ()
    generation: int = 0
    parent_id: Optional[str] = None
    rationale: str = ""
    operator_category: str = "seed"

    def __post_init__(self) -> None:
        _strict_str(self.candidate_id, "candidate_id")
        if self.axis not in ("dispatch_env", "glsl_variant", "hybrid_crossover"):
            raise ValueError(f"Invalid flywheel candidate axis: {self.axis!r}")
        _strict_non_bool_int(self.generation, "generation", min_val=0)
        for k, v in self.env_overrides:
            if k not in SAFE_RUNTIME_ENV_TOGGLES:
                raise ValueError(f"Disallowed runtime env toggle: {k!r}")
            if v not in SAFE_RUNTIME_ENV_TOGGLES[k]:
                raise ValueError(f"Disallowed value {v!r} for {k!r}")

    def env_dict(self) -> Dict[str, str]:
        return dict(self.env_overrides)

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis,
            "genome": self.genome.canonical_dict(),
            "env_overrides": [list(pair) for pair in sorted(self.env_overrides)],
        }

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "candidate_id": self.candidate_id,
            "axis": self.axis,
            "genome_id": self.genome.genome_id(),
            "genome": self.genome.to_dict(),
            "env_overrides": dict(self.env_overrides),
            "generation": self.generation,
            "parent_id": self.parent_id,
            "rationale": self.rationale,
            "operator_category": self.operator_category,
        }
        _assert_all_finite_json(out, "FlywheelCandidate")
        return out


def classify_roof_attainment(
    sol_ratio: float,
    *,
    ci95_low_ratio: Optional[float] = None,
    floor_ratio: float = 0.990,
    goal_ratio: float = 0.999,
    anomaly_ratio: float = (roof.ROOF_ANOMALY_PCT / 100.0),
) -> str:
    """Classify silicon roof attainment with 99.0% floor, 99.9% goal, and >100.5% anomaly guard."""
    if sol_ratio > anomaly_ratio:
        return "anomaly_over_100"
    if ci95_low_ratio is not None:
        if ci95_low_ratio >= goal_ratio:
            return "goal_met"
        if ci95_low_ratio >= floor_ratio:
            return "floor_met"
        if sol_ratio >= floor_ratio:
            return "unresolved"
        return "below_floor"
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
        out = {
            "profile_name": self.profile_name,
            "op": self.op,
            "quant_type": self.quant_type,
            "shape": list(self.shape),
            "baseline_us": self.baseline_us,
            "bytes_moved": self.bytes_moved,
            "flops": self.flops,
            "achieved_bw_gbs": self.achieved_bw_gbs,
            "spec_bw_gbs": self.spec_bw_gbs,
            "achieved_vs_spec_bw_pct": self.achieved_vs_spec_bw_pct,
            "pct_spec_bw": self.achieved_vs_spec_bw_pct,
            "measured_stream_bw_gbs": self.measured_stream_bw_gbs,
            "achieved_vs_measured_stream_bw_pct": self.achieved_vs_measured_stream_bw_pct,
            "pct_empirical_roof": self.achieved_vs_measured_stream_bw_pct,
            "native_roof_bw_gbs": self.native_roof_bw_gbs,
            "achieved_vs_native_roof_bw_pct": self.achieved_vs_native_roof_bw_pct,
            "achieved_tflops": self.achieved_tflops,
            "spec_fp16_tflops": self.spec_fp16_tflops,
            "achieved_vs_spec_compute_pct": self.achieved_vs_spec_compute_pct,
            "measured_peak_tflops": self.measured_peak_tflops,
            "achieved_vs_measured_compute_pct": self.achieved_vs_measured_compute_pct,
            "sol_score": self.sol_score.to_dict(),
            "datasheet_sol_ratio": self.datasheet_sol_ratio,
            "measured_sol_ratio": self.measured_sol_ratio,
            "floor_sol_ratio": self.floor_sol_ratio,
            "floor_met": self.floor_met,
            "goal_met": self.goal_met,
            "roof_verdict": self.roof_verdict,
            "ceiling_proven": self.ceiling_proven,
            "ci95_low_ratio": self.ci95_low_ratio,
            "cold_pool_bytes": self.cold_pool_bytes,
            "calibration_status": self.calibration_status,
            "sol_denominator_basis": self.sol_denominator_basis,
            "bound_regime": self.bound_regime,
            "headroom_pct": self.headroom_pct,
            "target_sol_ratio": self.target_sol_ratio,
            "ceiling_reached": self.ceiling_reached,
            "recommended_axes": list(self.recommended_axes),
        }
        _assert_all_finite_json(out, "CeilingDiagnosis")
        return out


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
            "candidate_id": self.candidate_id,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "prefilter_passed": None if self.prefilter is None else self.prefilter.passed,
            "prefilter_stage_failed": None if self.prefilter is None else self.prefilter.stage_failed,
            "spirv_valid": None if self.emitted is None else self.emitted.spirv_valid,
            "cert_status": self.cert_status,
            "event_status": self.event_status,
            "candidate_spv_sha256": self.candidate_spv_sha256,
            "baseline_spv_sha256": self.baseline_spv_sha256,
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
        out = {
            "ok": self.ok,
            "baseline_us": self.baseline_us,
            "candidate_us": self.candidate_us,
            "speedup_pct": self.speedup_pct(),
            "a_parity_ok": self.a_parity_ok,
            "b_parity_ok": self.b_parity_ok,
            "ab_parity_ok": self.ab_parity_ok,
            "spills": self.spills,
            "reg_count": self.reg_count,
            "shmem_bytes": self.shmem_bytes,
            "stack_bytes": self.stack_bytes,
            "nmse": self.nmse,
            "max_abs": self.max_abs,
            "gflops": self.gflops,
            "ci95_low_pct": self.ci95_low_pct,
            "ci95_high_pct": self.ci95_high_pct,
            "random_control_speedup_pct": self.random_control_speedup_pct,
            "random_control_completed": self.random_control_completed,
            "random_control_evals": self.random_control_evals,
            "random_control_budget": self.random_control_budget,
            "random_control_ok": self.random_control_ok,
            "random_control_parity_ok": self.random_control_parity_ok,
            "cold_pool_bytes": self.cold_pool_bytes,
            "eval_source": self.eval_source,
            "error": self.error,
        }
        _assert_all_finite_json(out, "AbbaMeasurement")
        return out


def validate_abba_measurement(meas: AbbaMeasurement) -> AbbaMeasurement:
    """Strictly validate types, finiteness, and bounds of an ABBA measurement."""
    _strict_bool(meas.ok, "measurement.ok")
    _strict_non_bool_float(meas.baseline_us, "measurement.baseline_us", strictly_positive=True)
    _strict_non_bool_float(meas.candidate_us, "measurement.candidate_us", strictly_positive=True)
    _strict_bool(meas.a_parity_ok, "measurement.a_parity_ok")
    _strict_bool(meas.b_parity_ok, "measurement.b_parity_ok")
    _strict_bool(meas.ab_parity_ok, "measurement.ab_parity_ok")
    if meas.spills is not None:
        _strict_non_bool_int(meas.spills, "measurement.spills", min_val=0)
    if meas.reg_count is not None:
        _strict_non_bool_int(meas.reg_count, "measurement.reg_count", min_val=0)
    if meas.shmem_bytes is not None:
        _strict_non_bool_int(meas.shmem_bytes, "measurement.shmem_bytes", min_val=0)
    if meas.stack_bytes is not None:
        _strict_non_bool_int(meas.stack_bytes, "measurement.stack_bytes", min_val=0)
    _strict_non_bool_float(meas.nmse, "measurement.nmse", min_val=0.0)
    _strict_non_bool_float(meas.max_abs, "measurement.max_abs", min_val=0.0)
    _strict_non_bool_float(meas.gflops, "measurement.gflops", min_val=0.0)
    ci_lo = _strict_optional_float(meas.ci95_low_pct, "measurement.ci95_low_pct")
    ci_hi = _strict_optional_float(meas.ci95_high_pct, "measurement.ci95_high_pct")
    if ci_lo is not None and ci_hi is not None and ci_lo > ci_hi:
        raise ValueError(f"measurement.ci95_low_pct ({ci_lo}) > ci95_high_pct ({ci_hi})")
    _strict_non_bool_float(meas.random_control_speedup_pct, "measurement.random_control_speedup_pct")
    _strict_bool(meas.random_control_completed, "measurement.random_control_completed")
    if meas.random_control_evals is not None:
        _strict_non_bool_int(meas.random_control_evals, "measurement.random_control_evals", min_val=1)
    if meas.random_control_budget is not None:
        _strict_non_bool_int(meas.random_control_budget, "measurement.random_control_budget", min_val=1)
    if meas.random_control_ok is not None:
        _strict_bool(meas.random_control_ok, "measurement.random_control_ok")
    if meas.random_control_parity_ok is not None:
        _strict_bool(meas.random_control_parity_ok, "measurement.random_control_parity_ok")
    if meas.cold_pool_bytes is not None:
        _strict_non_bool_int(meas.cold_pool_bytes, "measurement.cold_pool_bytes", min_val=0)
    _strict_str(meas.eval_source, "measurement.eval_source")
    if type(meas.error) is not str:
        raise ValueError(f"measurement.error must be str, got {type(meas.error).__name__}")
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
        out = {
            "candidate": self.candidate.to_dict(),
            "formal_gate": self.formal_gate.to_dict(),
            "measurement": None if self.measurement is None else self.measurement.to_dict(),
            "admission": None if self.admission is None else self.admission.to_dict(),
            "admitted": self.admitted,
            "archive_inserted": self.archive_inserted,
            "reasons": list(self.reasons),
        }
        _assert_all_finite_json(out, "CandidateOutcome")
        return out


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
        out = {
            "generation": self.generation,
            "evaluated_count": self.evaluated_count,
            "formal_rejected_count": self.formal_rejected_count,
            "admitted_count": self.admitted_count,
            "best_candidate_id": self.best_candidate_id,
            "best_speedup_pct": self.best_speedup_pct,
            "best_sol_ratio": self.best_sol_ratio,
            "stagnation_streak": self.stagnation_streak,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }
        _assert_all_finite_json(out, "GenerationReport")
        return out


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
        _strict_str(self.op, "config.op")
        if self.op not in VALID_OPS:
            raise ValueError(f"Unsupported config.op {self.op!r}")
        _strict_str(self.quant_type, "config.quant_type")
        if self.quant_type not in QUANT_SPECS:
            raise ValueError(f"Unsupported config.quant_type {self.quant_type!r}")
        _strict_non_bool_int(self.m, "config.m", min_val=1)
        _strict_non_bool_int(self.n, "config.n", min_val=1)
        _strict_non_bool_int(self.k, "config.k", min_val=1)
        _strict_non_bool_float(self.baseline_us, "config.baseline_us", strictly_positive=True)
        if self.reference_probe_name is not None:
            _strict_str(self.reference_probe_name, "config.reference_probe_name")
        if self.probe_json is not None and not isinstance(self.probe_json, (Path, str)):
            raise ValueError(f"config.probe_json must be Path or str, got {type(self.probe_json).__name__}")
        _strict_non_bool_float(self.floor_sol_ratio, "config.floor_sol_ratio", strictly_positive=True)
        _strict_non_bool_float(self.target_sol_ratio, "config.target_sol_ratio", strictly_positive=True)
        _strict_non_bool_float(self.min_speedup_pct, "config.min_speedup_pct", min_val=0.0)
        _strict_non_bool_float(self.aa_noise_floor_pct, "config.aa_noise_floor_pct", min_val=0.0)
        _strict_non_bool_int(self.max_generations, "config.max_generations", min_val=1)
        _strict_non_bool_int(self.candidates_per_generation, "config.candidates_per_generation", min_val=1)
        _strict_non_bool_int(self.stagnation_limit, "config.stagnation_limit", min_val=1)
        _strict_non_bool_int(self.max_island_resets, "config.max_island_resets", min_val=0)
        _strict_non_bool_int(self.max_allowed_spills, "config.max_allowed_spills", min_val=0)
        _strict_non_bool_int(self.seed, "config.seed")
        _strict_bool(self.compile_spirv, "config.compile_spirv")
        if self.use_glslc_opt is not None:
            _strict_bool(self.use_glslc_opt, "config.use_glslc_opt")
        if self.out_dir is not None and not isinstance(self.out_dir, Path):
            raise ValueError(f"config.out_dir must be Path or None, got {type(self.out_dir).__name__}")
        if not isinstance(self.include_dir, Path):
            raise ValueError(f"config.include_dir must be Path, got {type(self.include_dir).__name__}")
        if self.export_patch_path is not None and not isinstance(self.export_patch_path, Path):
            raise ValueError(f"config.export_patch_path must be Path or None, got {type(self.export_patch_path).__name__}")
        _strict_optional_float(self.measured_stream_bw_gbs, "config.measured_stream_bw_gbs", strictly_positive=True)
        _strict_optional_float(self.native_roof_bw_gbs, "config.native_roof_bw_gbs", strictly_positive=True)
        _strict_optional_float(self.measured_peak_tflops, "config.measured_peak_tflops", strictly_positive=True)
        _strict_bool(self.allow_missing_pipeline_stats, "config.allow_missing_pipeline_stats")
        if self.eval_host is not None:
            _strict_str(self.eval_host, "config.eval_host")
        _strict_non_bool_int(self.eval_gpu_index, "config.eval_gpu_index", min_val=0)
        _strict_optional_float(self.max_vram_mib, "config.max_vram_mib", strictly_positive=True)
        _strict_non_bool_int(self.warmup, "config.warmup", min_val=0)
        _strict_non_bool_int(self.iters, "config.iters", min_val=1)
        _strict_non_bool_int(self.rounds, "config.rounds", min_val=1)
        _strict_non_bool_int(self.cold_pool_mib, "config.cold_pool_mib", min_val=0)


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
        out = {
            "stopped_reason": self.stopped_reason,
            "diagnosis": self.diagnosis.to_dict(),
            "generations": [g.to_dict() for g in self.generations],
            "best_outcome": None if self.best_outcome is None else self.best_outcome.to_dict(),
            "best_sol_ratio": self.best_sol_ratio,
            "best_speedup_pct": self.best_speedup_pct,
            "exported_patch_path": self.exported_patch_path,
            "exported_patch_sha256": self.exported_patch_sha256,
            "git_apply_check_ok": self.git_apply_check_ok,
            "e2e_kill_gate_updated": self.e2e_kill_gate_updated,
            "sealed_profile_sha256": self.sealed_profile_sha256,
            "db_admitted_count": self.db_admitted_count,
            "db_rejected_count": self.db_rejected_count,
            "archive_regimes": sorted(self.archive.regimes.keys()),
            "island_migrations": list(self.island_migrations),
            "donor_migrations_consumed": self.donor_migrations_consumed,
            "operator_bandit_stats": self.operator_bandit_stats,
            "surrogate_observations": self.surrogate_observations,
            "surrogate_fitted": self.surrogate_fitted,
            "neutral_dedup_skipped": self.neutral_dedup_skipped,
        }
        _assert_all_finite_json(out, "FlywheelResult")
        return out

    def to_json(self, *, indent: int = 2) -> str:
        return canonical_json_dumps(self.to_dict(), indent=indent)


def raw_probe_from_device_profile(profile: DeviceProfile, *, driver_name: str = "") -> RawProbeData:
    """Convert a static DeviceProfile into a validated RawProbeData fixture."""
    dev_type = "cpu" if profile.is_cpu else ("discrete_gpu" if profile.is_nvidia else "integrated_gpu")
    uma = (dev_type != "discrete_gpu")
    cpu_arch = "arm64" if profile.is_agx else "x86_64"
    cpu_isa = "neon" if profile.is_agx else "avx2"
    return RawProbeData(
        device_name=profile.name,
        vulkan_vendor_id=int(profile.vulkan_vendor_id),
        device_type=dev_type,
        driver_name=driver_name,
        api_version="1.3.0",
        max_workgroup_size=int(profile.max_workgroup_size),
        min_subgroup_size=int(profile.min_subgroup_size),
        max_subgroup_size=int(profile.max_subgroup_size),
        warp_size=int(profile.warp_size),
        max_shmem_bytes=int(profile.max_shmem_bytes),
        shmem_banks=int(profile.shmem_banks),
        shmem_bank_width_bytes=int(profile.shmem_bank_width_bytes),
        broadcast_tg_sram=bool(profile.broadcast_tg_sram),
        regs_per_sm=int(profile.regs_per_sm),
        max_warps_per_sm=int(profile.max_warps_per_sm),
        max_blocks_per_sm=int(profile.max_blocks_per_sm),
        reg_alloc_granularity=int(profile.reg_alloc_granularity),
        warp_alloc_granularity=int(profile.warp_alloc_granularity),
        max_regs_per_thread=int(profile.max_regs_per_thread),
        sm_count=int(profile.sm_count),
        coopmat_support=bool(profile.coopmat_support),
        coopmat_m=int(profile.coopmat_m),
        coopmat_n=int(profile.coopmat_n),
        coopmat_k=int(profile.coopmat_k),
        coopmat_int_support=bool(profile.coopmat_int_support),
        int_dot_product=bool(profile.int_dot_product),
        fp16_dot2=bool(profile.fp16_dot2),
        fp16_support=bool(profile.fp16_support),
        peak_bw_gbs=float(profile.peak_bw_gbs),
        peak_fp16_tflops=float(profile.peak_fp16_tflops),
        cache_line_bytes=int(profile.cache_line_bytes),
        vram_guard_mib=float(profile.vram_guard_mib),
        uma=uma,
        cpu_arch=cpu_arch,
        cpu_isa=cpu_isa,
        cpu_cores=8,
        cpu_peak_bw_gbs=40.0,
        cpu_peak_fp16_tflops=0.5,
        cpu_l1d_bytes=65536,
        notes=profile.notes,
    )


def canonical_export_device_name(profile: DeviceProfile) -> str:
    """Map runtime DeviceProfile to canonical ConstrainedMapElitesArchive / export_patch key without collapsing distinct architectures."""
    name_low = (profile.name or "").strip().lower()
    notes_low = (profile.notes or "").strip().lower()
    arch_up = (profile.arch or "").strip().upper()
    arch_low = arch_up.lower()
    backend_low = (profile.driver_backend or "").strip().lower()
    if backend_low == "apple_metal" and name_low.endswith("_metal"):
        return profile.name
    if profile.is_intel and not profile.coopmat_support and not profile.int_dot_product:
        return "intel_uhd_gen9"
    if profile.is_amd and not profile.coopmat_support and profile.fp16_dot2:
        # Restrict amd_rdna2 strictly to verified RDNA2 hardware tokens and explicitly exclude RDNA3/RDNA4!
        haystack = f"{name_low} {notes_low} {arch_low}"
        is_rdna3_or_4 = any(
            tok in haystack
            for tok in (
                "gfx11", "gfx12", "navi3", "navi4", "rdna3", "rdna4",
                "780m", "760m", "880m", "890m", "rx 7", "rx_7", "rx 9", "rx_9",
            )
        )
        is_rdna2 = (
            not is_rdna3_or_4
            and (
                name_low in ("amd_rdna2", "unseen_amd_rdna2")
                or arch_up == "AMD_RDNA2"
                or any(
                    tok in haystack
                    for tok in (
                        "vangogh", "steam deck", "steam_deck", "gfx103",
                        "navi21", "navi22", "navi23", "navi24",
                        "rembrandt", "mendocino", "rx 6", "rx_6", "rdna2",
                    )
                )
            )
        )
        if is_rdna2:
            return "amd_rdna2"
        return profile.name
    if profile.is_agx or profile.vendor == "apple":
        # Always include canonical driver_backend in Apple archive/export keys so
        # MoltenVK, KosmicKrisp, and Honeykrisp on the same chip NEVER collide!
        eff_backend = backend_low
        if not eff_backend:
            hay = f"{name_low} {notes_low} {arch_low}"
            if "moltenvk" in hay:
                eff_backend = "moltenvk"
            elif "kosmickrisp" in hay:
                eff_backend = "kosmickrisp"
            elif "honeykrisp" in hay or name_low == "apple_agx_m1":
                eff_backend = "honeykrisp"
        if eff_backend:
            base_name = profile.name
            stale_suffixes = ("_moltenvk", "_kosmickrisp", "_honeykrisp", "_metal", f"_{eff_backend}")
            stripped = True
            while stripped:
                stripped = False
                for stale_sfx in stale_suffixes:
                    if base_name.lower().endswith(stale_sfx):
                        base_name = base_name[: -len(stale_sfx)]
                        stripped = True
            if not base_name.lower().endswith(f"_{eff_backend}"):
                return f"{base_name}_{eff_backend}"
            return base_name
        return profile.name
    if profile.is_nvidia:
        # Only canonicalize verified Turing targets to nvidia_turing; Ampere/Orin/Ada/Pascal stay distinct!
        is_explicit_non_turing = any(
            tok in name_low or tok in notes_low
            for tok in ("ampere", "orin", "ada", "pascal", "hopper", "blackwell", "3060", "3070", "3080", "3090", "4060", "4070", "4080", "4090", "1060", "1070", "1080", "a100", "h100")
        )
        is_turing = (
            not is_explicit_non_turing
            and (
                name_low in ("nvidia_turing", "unseen_nvidia_turing")
                or arch_up == "NVIDIA_TURING"
                or any(tok in name_low or tok in notes_low for tok in ("turing", "2060", "2070", "2080", "1650", "1660"))
            )
        )
        if is_turing:
            return "nvidia_turing"
        return profile.name
    return profile.name


def _archive_device_name(profile: DeviceProfile) -> str:
    """Alias for canonical_export_device_name preserving archive/exporter alignment."""
    return canonical_export_device_name(profile)


def bootstrap_target_profile(
    *,
    sealed_profile: Optional[Mapping[str, Any]] = None,
    probe: Optional[Any] = None,
    probe_json: Optional[Path] = None,
    reference_probe_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], DeviceProfile, DeviceProfile, Dict[str, Any]]:
    """Probe or load device metadata, seal runtime profile, and verify fail-closed."""
    if sealed_profile is not None:
        raw_sealed = dict(sealed_profile)
    else:
        if probe is not None:
            raw_probe = probe
        elif probe_json is not None:
            raw_probe = load_probe_json(probe_json)
        elif reference_probe_name is not None:
            raw_probe = get_reference_probe(reference_probe_name)
        else:
            raw_probe = probe_host_device()
        raw_sealed = seal_runtime_profile(raw_probe)

    gpu_prof, cpu_prof, _, arbitration = verify_sealed_profile(raw_sealed)
    return raw_sealed, gpu_prof, cpu_prof, arbitration


def estimate_workload_bytes_and_flops(
    op: str,
    quant_type: str,
    m: int,
    n: int,
    k: int,
    b_type: str = "f32",
) -> Tuple[float, float]:
    """Compute physical weight + activation + output bytes and MAC FLOPs for MxNxK."""
    m_i = _strict_non_bool_int(m, "m", min_val=1)
    n_i = _strict_non_bool_int(n, "n", min_val=1)
    k_i = _strict_non_bool_int(k, "k", min_val=1)
    if quant_type not in QUANT_SPECS:
        raise ValueError(f"Unsupported quant_type {quant_type!r}")
    qspec = QUANT_SPECS[quant_type]
    a_blocks = (m_i * ((k_i + qspec["block_k"] - 1) // qspec["block_k"]))
    a_bytes = float(a_blocks * qspec["block_bytes"])
    if op in ("mul_mat_vecq", "mul_mmq") or b_type == "q8_1_x4":
        b_elem_blocks = (k_i + 127) // 128
        b_bytes = float(n_i * b_elem_blocks * 144)
    elif b_type == "f16":
        b_bytes = float(k_i * n_i * 2)
    else:
        b_bytes = float(k_i * n_i * 4)
    d_bytes = float(m_i * n_i * 4)
    total_bytes = a_bytes + b_bytes + d_bytes
    total_flops = float(2 * m_i * n_i * k_i)
    return total_bytes, total_flops


def diagnose_ceiling_gap(
    profile: DeviceProfile,
    op: str,
    quant_type: str,
    m: int,
    n: int,
    k: int,
    baseline_us: float,
    *,
    target_sol_ratio: float = 0.999,
    floor_sol_ratio: float = 0.990,
    bytes_moved: Optional[float] = None,
    flops: Optional[float] = None,
    measured_stream_bw_gbs: Optional[float] = None,
    native_roof_bw_gbs: Optional[float] = None,
    measured_peak_tflops: Optional[float] = None,
    cold_pool_bytes: Optional[int] = None,
    roof_receipt: Optional[Mapping[str, Any]] = None,
    max_receipt_age_hours: float = roof.DEFAULT_MAX_RECEIPT_AGE_HOURS,
    samples_us: Sequence[float] = (),
    fp16_accumulation: Optional[bool] = None,
    activation_type: Optional[str] = None,
) -> CeilingDiagnosis:
    """Measure baseline gap vs datasheet and measured hardware roofs while keeping denominators independent."""
    base_us = _strict_non_bool_float(baseline_us, "baseline_us", strictly_positive=True)
    target_sol = _strict_non_bool_float(target_sol_ratio, "target_sol_ratio", strictly_positive=True)
    floor_sol = _strict_non_bool_float(floor_sol_ratio, "floor_sol_ratio", strictly_positive=True)
    stream_bw = _strict_optional_float(measured_stream_bw_gbs, "measured_stream_bw_gbs", strictly_positive=True)
    native_bw = _strict_optional_float(native_roof_bw_gbs, "native_roof_bw_gbs", strictly_positive=True)
    peak_tflops_ov = _strict_optional_float(measured_peak_tflops, "measured_peak_tflops", strictly_positive=True)
    if cold_pool_bytes is not None:
        _strict_non_bool_int(cold_pool_bytes, "cold_pool_bytes", min_val=0)

    metal = profile.driver_backend == "apple_metal"
    fp16 = quant_type == "f16" if fp16_accumulation is None else fp16_accumulation
    if roof_receipt is not None:
        from .device_profiles import matches_roof_device
        receipt = roof.validate_independent_roof(roof_receipt, "metal" if metal else "vulkan", max_receipt_age_hours)
        if not matches_roof_device(profile, receipt["device"]):
            raise ValueError("roof device mismatch")
        stream_bw = roof.get_empirical_dram_roof_gbps(receipt)
        if metal and not profile.device_name and stream_bw > profile.peak_bw_gbs * (roof.ROOF_ANOMALY_PCT / 100.0):
            raise ValueError("STREAM exceeds physical bandwidth guard")
        _, bw_upper, _, tf_upper = roof.independent_rates(
            receipt, fp16=metal and fp16,
            cold_threshold_bytes=profile.slc_bytes // 2 + 1 if metal else roof.COLD_DRAM_THRESHOLD_BYTES,
        )
        peak_tflops_ov = receipt["measured_peak_tflops"] if metal and fp16 else (
            None if fp16 or op in ("mul_mmq", "mul_mat_vecq", "mul_mm_cm1") else receipt["peak_fp32_gflops"] / 1000
        )
        floor_sol = max(0.990, floor_sol)
        target_sol = max(0.999, floor_sol, target_sol)

    b_type = "q8_1_x4" if op in ("mul_mat_vecq", "mul_mmq") else ("f16" if op == "mul_mm_cm1" else "f32")
    b_type = quant_type if metal else (activation_type or b_type)
    est_bytes, est_flops = estimate_workload_bytes_and_flops(op, quant_type, m, n, k, b_type=b_type)
    eff_bytes = est_bytes if bytes_moved is None else _strict_non_bool_float(bytes_moved, "bytes_moved", min_val=0.0)
    eff_flops = est_flops if flops is None else _strict_non_bool_float(flops, "flops", min_val=0.0)

    # Datasheet SOL is ALWAYS computed strictly against profile datasheet peaks (invariant to measured_stream_bw_gbs).
    datasheet_sol = compute_sol_score(base_us, eff_bytes, eff_flops, profile)
    datasheet_sol_ratio = datasheet_sol.sol_ratio

    # Measured SOL uses measured_stream_bw_gbs and/or measured_peak_tflops when supplied, controlling stopping score.
    if roof_receipt is not None and peak_tflops_ov is None:
        # Only the memory axis was measured for this instruction type.
        sol = compute_sol_score(base_us, eff_bytes, 0., replace(profile, peak_bw_gbs=stream_bw))
        measured_sol_ratio = sol.sol_ratio
        sol_basis = "measured_stream_bw_roofline"
    elif stream_bw is not None or peak_tflops_ov is not None:
        eff_prof = replace(
            profile,
            peak_bw_gbs=stream_bw if stream_bw is not None else profile.peak_bw_gbs,
            peak_fp16_tflops=peak_tflops_ov if peak_tflops_ov is not None else profile.peak_fp16_tflops,
        )
        sol = compute_sol_score(base_us, eff_bytes, eff_flops, eff_prof)
        measured_sol_ratio: Optional[float] = sol.sol_ratio
        if stream_bw is not None and peak_tflops_ov is not None:
            sol_basis = "measured_stream_and_compute_roofline"
        elif stream_bw is not None:
            sol_basis = "measured_stream_bw_roofline"
        else:
            sol_basis = "measured_peak_tflops_roofline"
    else:
        sol = datasheet_sol
        measured_sol_ratio = None
        sol_basis = "device_spec_roofline"

    achieved_bw_gbs = eff_bytes / (base_us * 1e3)
    achieved_tflops = eff_flops / (base_us * 1e6)

    vs_spec_bw_pct = (achieved_bw_gbs / profile.peak_bw_gbs) * 100.0
    vs_spec_compute_pct = (achieved_tflops / profile.peak_fp16_tflops) * 100.0
    vs_meas_compute_pct = None if peak_tflops_ov is None else (achieved_tflops / peak_tflops_ov) * 100.0
    vs_stream_pct = None if stream_bw is None else (achieved_bw_gbs / stream_bw) * 100.0
    vs_native_pct = None if native_bw is None else (achieved_bw_gbs / native_bw) * 100.0

    # Preserve the legacy workload estimate for search diagnostics only.
    # Certification below always requires observed, visited bytes.
    eff_cold_bytes = int(eff_bytes) if cold_pool_bytes is None and roof_receipt is None else cold_pool_bytes
    low_ratio = None
    roof_verdict = "uncalibrated"
    cal_status = "uncalibrated_no_independent_roof"
    if roof_receipt is not None:
        samples = [_strict_non_bool_float(t, "sample_us", strictly_positive=True) for t in samples_us]
        pool = cold_pool_bytes or 0
        if metal:
            cold = pool > profile.slc_bytes
        else:
            minimum = roof.COLD_DRAM_THRESHOLD_BYTES
            if roof.has_small_vulkan_cold_evidence(receipt):
                minimum = min(minimum, receipt["config"]["size_bytes"])
            minimum = max(minimum, profile.slc_bytes_override)
            cold = min(pool, receipt["config"]["size_bytes"]) >= minimum
        if sol.sol_ratio > (roof.ROOF_ANOMALY_PCT / 100.0) or (not cold and sol.sol_ratio > 1.0):
            cal_status = "roof_under_calibrated" if cold else "cache_assisted_over_100"
            roof_verdict = "anomaly_over_100"
        elif not cold:
            cal_status = "uncalibrated_cold_pool"
        elif sol.bound_regime == "compute_bound" and peak_tflops_ov is None:
            cal_status = "uncalibrated_no_compute_roof"
        elif len(samples) < 7:
            cal_status = "uncalibrated_insufficient_samples"
        else:
            if not math.isclose(statistics.median(samples), base_us, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError("candidate median disagrees with ABBA samples")
            low_ratio = max(eff_bytes / (bw_upper * 1e3),
                            eff_flops / (tf_upper * 1e6) if peak_tflops_ov else 0.0) / max(samples)
            cal_status = "valid_dram_bound" if sol.bound_regime == "memory_bound" else "valid_compute_bound"
            roof_verdict = classify_roof_attainment(sol.sol_ratio, ci95_low_ratio=low_ratio,
                                                    floor_ratio=floor_sol, goal_ratio=target_sol)
    floor_met = roof_verdict in ("floor_met", "goal_met")
    goal_met = ceiling_reached = roof_verdict == "goal_met"
    if ceiling_reached or roof_verdict == "anomaly_over_100":
        axes: Tuple[str, ...] = ()
    else:
        axes = ("dispatch_env", "glsl_variant", "hybrid_crossover")

    return CeilingDiagnosis(
        profile_name=profile.name,
        op=op,
        quant_type=quant_type,
        shape=(m, n, k),
        baseline_us=base_us,
        bytes_moved=eff_bytes,
        flops=eff_flops,
        achieved_bw_gbs=achieved_bw_gbs,
        spec_bw_gbs=float(profile.peak_bw_gbs),
        achieved_vs_spec_bw_pct=vs_spec_bw_pct,
        measured_stream_bw_gbs=stream_bw,
        achieved_vs_measured_stream_bw_pct=vs_stream_pct,
        native_roof_bw_gbs=native_bw,
        achieved_vs_native_roof_bw_pct=vs_native_pct,
        achieved_tflops=achieved_tflops,
        spec_fp16_tflops=float(profile.peak_fp16_tflops),
        achieved_vs_spec_compute_pct=vs_spec_compute_pct,
        sol_score=sol,
        sol_denominator_basis=sol_basis,
        bound_regime=sol.bound_regime,
        headroom_pct=sol.headroom_pct,
        target_sol_ratio=target_sol,
        ceiling_reached=ceiling_reached,
        recommended_axes=axes,
        measured_peak_tflops=peak_tflops_ov,
        achieved_vs_measured_compute_pct=vs_meas_compute_pct,
        datasheet_sol_ratio=datasheet_sol_ratio,
        measured_sol_ratio=measured_sol_ratio,
        floor_sol_ratio=floor_sol,
        floor_met=floor_met,
        goal_met=goal_met,
        roof_verdict=roof_verdict,
        ceiling_proven=goal_met,
        ci95_low_ratio=low_ratio,
        cold_pool_bytes=eff_cold_bytes,
        calibration_status=cal_status,
    )


def cert_profile_for_device(profile: DeviceProfile) -> str:
    """Map runtime DeviceProfile onto a verified cert_checker TARGET_PROFILE_CONTRACTS key without backend collapse."""
    if profile.driver_backend == "apple_metal":
        raise ValueError("no native Metal certificate profile")
    if canonical_export_device_name(profile) == "nvidia_turing":
        return "nvidia_turing_vulkan"
    if profile.is_intel and not profile.coopmat_support:
        return "intel_uhd_gen9_anv"
    if profile.is_agx:
        drv = (profile.driver_backend or "").strip().lower()
        arch = (profile.arch or "").strip().upper()
        if drv in ("moltenvk", "kosmickrisp") or "MOLTENVK" in arch or "KOSMICKRISP" in arch:
            return "vulkan_fp16_strict_ieee"
        if profile.coopmat_support:
            return "apple_agx_0x6f_coopmat"
        return "vulkan_fp16_strict_ieee"
    return "vulkan_fp16_strict_ieee"


def _layout_witness_from_genome(genome: KernelGenome) -> Tuple[str, int, Any, Dict[str, Any]]:
    """Extract invertible GF(2) matrix & schema-valid params for genome's active layout."""
    for swz in (genome.swizzle_a, genome.swizzle_b):
        if swizzle_is_active(swz):
            mat = swz.to_matrix()
            inv = mat.inverse()
            if isinstance(swz, GeneralShearGF2):
                params: Dict[str, Any] = {
                    "row_bits": swz.row_bits,
                    "col_bits": swz.col_bits,
                    "col_shear_masks": list(swz.col_shear_masks),
                    "max_rows": 1 << swz.row_bits,
                    "max_cols": 1 << swz.col_bits,
                    "min_contiguous_elems": 1,
                }
                return "general_shear", mat.n_bits, (mat, inv), params
            if isinstance(swz, CuTeSwizzle):
                params = {
                    "b_bits": swz.b_bits,
                    "m_base": swz.m_base,
                    "s_shift": swz.s_shift,
                    "row_bits": swz.row_bits,
                    "col_bits": swz.col_bits,
                    "max_rows": 1 << swz.row_bits,
                    "max_cols": 1 << swz.col_bits,
                    "min_contiguous_elems": 1 << swz.m_base,
                }
                return "cute_swizzle", mat.n_bits, (mat, inv), params

    if genome.lane_perm is not None and not genome.lane_perm.matrix.is_identity():
        lp: WarpLanePermGF2 = genome.lane_perm
        mat = lp.matrix
        inv = mat.inverse()
        return (
            "warp_lane_perm",
            mat.n_bits,
            (mat, inv),
            {"lane_bits": lp.lane_bits, "warp_size": genome.warp_size},
        )

    n_bits = max(1, int(math.log2(max(2, genome.warp_size))))
    mat = WarpLanePermGF2.identity(n_bits).matrix
    return "identity", n_bits, (mat, mat), {}


def build_candidate_proof_cert(
    genome: KernelGenome,
    profile: DeviceProfile,
    cand_spv_bytes: bytes,
    base_spv_bytes: bytes,
    *,
    env_overrides: Tuple[Tuple[str, str], ...] = (),
) -> Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]:
    """Construct a real sandrune.proof_cert.v1 certificate bound to compiled SPIR-V bytes."""
    target_cert_profile = cert_profile_for_device(profile)
    arith_spec = cert_checker.TARGET_PROFILE_CONTRACTS[target_cert_profile]

    gf2_kind, n_bits, (mat, inv), gf2_params = _layout_witness_from_genome(genome)
    demanded_mask = (1 << n_bits) - 1

    cand_sha = hashlib.sha256(cand_spv_bytes).hexdigest()
    base_sha = hashlib.sha256(base_spv_bytes).hexdigest()
    spec_id = f"{genome.op}_{genome.quant_type}_{genome.genome_id()}"
    spec_bytes = canonical_json_dumps(
        {
            "spec_id": spec_id,
            "kind": gf2_kind,
            "genome": genome.canonical_dict(),
            "env_overrides": [list(pair) for pair in sorted(env_overrides)],
        }
    ).encode("utf-8")
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()

    exp_min = arith_spec.min_exponent
    exp_max = arith_spec.max_exponent
    max_abs = arith_spec.max_abs_fp16_limit
    min_sub = -14 if arith_spec.subnormals == "ftz" else exp_min
    if arith_spec.subnormals == "preserved" and exp_min < -24:
        min_sub = -24

    spv_sem_ok, spv_sem_reasons = validate_matmul_spirv_semantics(cand_spv_bytes, op=genome.op)
    cert_status = "proved" if spv_sem_ok else "unresolved"
    unresolved_items = [] if spv_sem_ok else [f"spv_semantic:{r}" for r in spv_sem_reasons]

    cert: Dict[str, Any] = {
        "schema_version": cert_checker.SCHEMA_VERSION,
        "cert_id": f"flywheel::{spec_id}",
        "target_profile": target_cert_profile,
        "witness_kind": "gf2_layout",
        "status": cert_status,
        "artifacts": {
            "spec_id": spec_id,
            "candidate_spv_sha256": cand_sha,
            "baseline_spv_sha256": base_sha,
            "canonical_spec_sha256": spec_sha,
            "candidate_spv_size_bytes": len(cand_spv_bytes),
            "baseline_spv_size_bytes": len(base_spv_bytes),
        },
        "gf2_layout": {
            "kind": gf2_kind,
            "n_bits": n_bits,
            "rows": list(mat.rows),
            "inv_rows": list(inv.rows),
            "claimed_rank": n_bits,
            "rank_witness": {
                "pivot_cols": list(range(n_bits)),
                "row_transform_u": list(inv.rows),
                "row_transform_u_inv": list(mat.rows),
                "rref_rows": [1 << i for i in range(n_bits)],
            },
            "xor_gate_cost": mat.xor_gate_cost(),
            "params": gf2_params,
        },
        "bit_domain": {
            "domain_lo": 0,
            "domain_hi": n_bits - 1,
            "declared_demanded_mask": f"0x{demanded_mask:x}",
            "partitions": [
                {
                    "id": f"{gf2_kind}_lanes",
                    "lo": 0,
                    "hi": n_bits - 1,
                    "bitmask": f"0x{demanded_mask:x}",
                    "demanded": True,
                    "role": "demanded_payload",
                    "status": "verified",
                    "witness_ref": f"flywheel:{spec_id}:{gf2_kind}",
                }
            ],
        },
        "arithmetic_contract": {
            "fp16_overflow": arith_spec.fp16_overflow,
            "subnormals": arith_spec.subnormals,
            "signed_zero": arith_spec.signed_zero,
            "fma_contraction": arith_spec.fma_contraction,
            "rounding_mode": arith_spec.rounding_mode,
            "input_bounds": {
                "exponent_min": exp_min,
                "exponent_max": exp_max,
                "max_abs_fp16": max_abs,
                "min_positive_subnormal_exp": min_sub,
                "input_mask": f"0x{demanded_mask:08x}",
                "disallow_nan_inf": arith_spec.require_disallow_nan_inf,
            },
        },
        "witnesses": {
            "unresolved_items": unresolved_items,
            "host_guards": [],
            "failure_reasons": [],
            "gf2_witness_ref": f"gf2_layout:{gf2_kind}:exact_rank",
        },
        "metadata": {"source": "sandrune.evolve.flywheel"},
    }
    bindings = cert_checker.ArtifactBindings(
        spec_id=spec_id,
        target_profile=target_cert_profile,
        candidate_spv_sha256=cand_sha,
        baseline_spv_sha256=base_sha,
        canonical_spec_sha256=spec_sha,
        candidate_spv_bytes=cand_spv_bytes,
        baseline_spv_bytes=base_spv_bytes,
        canonical_spec_bytes=spec_bytes,
    )
    return cert, bindings, target_cert_profile


def build_candidate_event_trace(
    genome: KernelGenome,
    profile: DeviceProfile,
    cand_spv_sha256: str,
    *,
    shmem_bytes: int,
    m: int,
    n: int,
    k: int,
) -> event_verifier.KernelTrace:
    """Build a canonical KernelTrace anchored to compiled candidate SPIR-V SHA-256."""
    sg = min(genome.block_size, max(1, genome.warp_size))
    if genome.op == "mul_mm_cm1" and genome.stage_alias_buf_a == 1 and genome.f16acc == 1 and genome.quant_type != "bf16":
        loc = event_verifier.SourceLocation(file="mul_mm.comp", line=286, col=4, spv_id=101)
        stride = genome.bk // 2 + genome.shmem_pad
        num_warps = max(1, genome.block_size // max(1, genome.warp_size))
        buf_a_elems = max(genome.bm * stride, num_warps * (genome.tm * genome.tn // 2))
        buf_a_bytes = buf_a_elems * 4
        stage_bytes = num_warps * genome.tm * genome.tn * 2
        return event_verifier.KernelTrace(
            launch=event_verifier.KernelLaunchConfig(
                kernel_name=f"{genome.op}_{genome.quant_type}",
                kernel_class="coopmat_alias",
                workgroups=(2, 1, 1),
                workgroup_size=(genome.block_size, 1, 1),
                subgroup_size=sg,
            ),
            bindings=[
                event_verifier.BufferBinding(0, "data_a", "uint", 4, 16, 4096),
                event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 256),
            ],
            shared_regions=[
                event_verifier.SharedMemRegion("buf_a", 0, max(64, buf_a_bytes), alias_group="agx_stage", elem_align=4),
                event_verifier.SharedMemRegion("coopmat_stage", 0, max(16, stage_bytes), alias_group="agx_stage", elem_align=2),
            ],
            events=[
                event_verifier.MemoryEvent(
                    op="load", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=0, view_name="data_a", region_name=None,
                    byte_offset=0, access_bytes=16, align_bytes=16, barrier_phase=0,
                    predicate=True, source_loc=loc,
                ),
                event_verifier.MemoryEvent(
                    op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=None, view_name="", region_name="buf_a",
                    byte_offset=0, access_bytes=4, align_bytes=4, barrier_phase=0,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                ),
                event_verifier.BarrierEvent(
                    workgroup_id=(0, 0, 0), barrier_phase_before=0, barrier_phase_after=1,
                    memory_semantics="workgroup_acquire_release", source_loc=loc,
                ),
                event_verifier.MemoryEvent(
                    op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=None, view_name="", region_name="coopmat_stage",
                    byte_offset=0, access_bytes=4, align_bytes=4, barrier_phase=1,
                    predicate=True, source_loc=loc,
                ),
                event_verifier.MemoryEvent(
                    op="store", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=2, view_name="data_d", region_name=None,
                    byte_offset=0, access_bytes=4, align_bytes=4, barrier_phase=1,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                ),
                event_verifier.MemoryEvent(
                    op="store", space="storage", workgroup_id=(1, 0, 0), subgroup_id=0, lane_id=0,
                    binding=2, view_name="data_d", region_name=None,
                    byte_offset=4, access_bytes=4, align_bytes=4, barrier_phase=0,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                ),
            ],
            params={
                "is_bf16": genome.quant_type == "bf16",
                "is_f32acc": genome.f16acc == 0,
                "use_coopmat_alias": True,
                "BM": genome.bm,
                "BK": genome.bk,
                "PAD": genome.shmem_pad,
                "SHMEM_STRIDE": stride,
                "NUM_WARPS": num_warps,
                "TM": genome.tm,
                "TN": genome.tn,
                "elem_bytes": 4,
                "max_shmem_bytes": profile.max_shmem_bytes,
                "declared_shmem_bytes": shmem_bytes,
            },
            spv_sha256=cand_spv_sha256,
        )

    if genome.op.startswith("mul_mm"):
        loc = event_verifier.SourceLocation(file="mul_mm.comp", line=496, col=8, spv_id=112)
        stride_a = genome.bk // 2 + genome.shmem_pad
        buf_a_bytes = max(64, genome.bm * stride_a * 8)
        buf_b_bytes = max(64, genome.bn * stride_a * 8)
        return event_verifier.KernelTrace(
            launch=event_verifier.KernelLaunchConfig(
                kernel_name=f"{genome.op}_{genome.quant_type}",
                kernel_class="mul_mm_tail",
                workgroups=(2, 1, 1),
                workgroup_size=(genome.block_size, 1, 1),
                subgroup_size=sg,
            ),
            bindings=[
                event_verifier.BufferBinding(0, "data_a", "uint", 4, 16, max(256, m * k)),
                event_verifier.BufferBinding(1, "data_b", "float", 4, 16, max(256, k * n * 4)),
                event_verifier.BufferBinding(2, "data_d", "float", 4, 4, max(256, m * n * 4)),
            ],
            shared_regions=[
                event_verifier.SharedMemRegion("buf_a", 0, buf_a_bytes, elem_align=4),
                event_verifier.SharedMemRegion("buf_b", buf_a_bytes, buf_b_bytes, elem_align=4),
            ],
            events=[
                event_verifier.MemoryEvent(
                    op="load", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=0, view_name="data_a", region_name=None,
                    byte_offset=0, access_bytes=16, align_bytes=16, barrier_phase=0,
                    predicate=True, source_loc=loc,
                    logical_coords={"global_m": 0, "global_k": 0, "k_local": 0},
                ),
                event_verifier.MemoryEvent(
                    op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=None, view_name="", region_name="buf_a",
                    byte_offset=0, access_bytes=8, align_bytes=4, barrier_phase=0,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                    logical_coords={"dst_row_a": 0, "k_local": 0},
                ),
                event_verifier.MemoryEvent(
                    op="load", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=1, view_name="data_b", region_name=None,
                    byte_offset=0, access_bytes=16, align_bytes=16, barrier_phase=0,
                    predicate=True, source_loc=loc,
                    logical_coords={"loadc_b": 0, "l": 0, "global_n": 0, "global_k": 0, "k_local": 0},
                ),
                event_verifier.MemoryEvent(
                    op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=None, view_name="", region_name="buf_b",
                    byte_offset=0, access_bytes=8, align_bytes=4, barrier_phase=0,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                    logical_coords={"loadc_b": 0, "l": 0, "k_local": 0},
                ),
                event_verifier.BarrierEvent(
                    workgroup_id=(0, 0, 0), barrier_phase_before=0, barrier_phase_after=1,
                    memory_semantics="workgroup_acquire_release", source_loc=loc,
                ),
                event_verifier.MemoryEvent(
                    op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=None, view_name="", region_name="buf_a",
                    byte_offset=0, access_bytes=8, align_bytes=4, barrier_phase=1,
                    predicate=True, source_loc=loc,
                ),
                event_verifier.MemoryEvent(
                    op="store", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                    binding=2, view_name="data_d", region_name=None,
                    byte_offset=0, access_bytes=4, align_bytes=4, barrier_phase=1,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                    logical_coords={"global_m": 0, "global_n": 0},
                ),
                event_verifier.MemoryEvent(
                    op="store", space="storage", workgroup_id=(1, 0, 0), subgroup_id=0, lane_id=0,
                    binding=2, view_name="data_d", region_name=None,
                    byte_offset=4, access_bytes=4, align_bytes=4, barrier_phase=0,
                    predicate=True, source_loc=loc, owner_lane_id=0,
                    logical_coords={"global_m": 1 if m > 1 else 0, "global_n": 0},
                ),
            ],
            params={"BM": genome.bm, "BN": genome.bn, "BK": genome.bk, "M": m, "N": n, "K": k},
            spv_sha256=cand_spv_sha256,
        )

    loc = event_verifier.SourceLocation(file="mul_mat_vecq.comp", line=47, col=4, spv_id=120)
    kclass = "q1_0_sb8" if genome.quant_type == "q1_0" else (
        "mxfp4_sb16" if genome.quant_type == "mxfp4" else "iq_packed_view"
    )
    if kclass == "q1_0_sb8":
        view_a, b_stride, b_sz, lc = "data_a_sb8", 144, 144 * 4, {"sb": 0}
    elif kclass == "mxfp4_sb16":
        view_a, b_stride, b_sz, lc = "data_a_mxfp4_sb16", 272, 272 * 4, {"blk": 0}
    else:
        qspec = QUANT_SPECS[genome.quant_type]
        view_a, b_stride, b_sz, lc = "data_a", qspec["block_bytes"], qspec["block_bytes"] * 8, None
    return event_verifier.KernelTrace(
        launch=event_verifier.KernelLaunchConfig(
            kernel_name=f"{genome.op}_{genome.quant_type}",
            kernel_class=kclass,
            workgroups=(2, 1, 1),
            workgroup_size=(genome.block_size, 1, 1),
            subgroup_size=sg,
        ),
        bindings=[
            event_verifier.BufferBinding(0, view_a, f"block_{genome.quant_type}", b_stride, b_stride, b_sz),
            event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 256),
        ],
        shared_regions=[],
        events=[
            event_verifier.MemoryEvent(
                op="load", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                binding=0, view_name=view_a, region_name=None,
                byte_offset=0, access_bytes=min(16, b_stride), align_bytes=min(16, b_stride),
                barrier_phase=0, predicate=True, source_loc=loc, logical_coords=lc,
            ),
            event_verifier.MemoryEvent(
                op="store", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                binding=2, view_name="data_d", region_name=None,
                byte_offset=0, access_bytes=4, align_bytes=4, barrier_phase=0,
                predicate=True, source_loc=loc, owner_lane_id=0,
            ),
            event_verifier.MemoryEvent(
                op="store", space="storage", workgroup_id=(1, 0, 0), subgroup_id=0, lane_id=0,
                binding=2, view_name="data_d", region_name=None,
                byte_offset=4, access_bytes=4, align_bytes=4, barrier_phase=0,
                predicate=True, source_loc=loc, owner_lane_id=0,
            ),
        ],
        spv_sha256=cand_spv_sha256,
    )


def _glsl_mutation_expected(cand: KernelGenome, base: KernelGenome) -> bool:
    if cand.op in ("mul_mm_cm1", "mul_mm_scalar"):
        return any(getattr(cand, fld) != getattr(base, fld) for fld in _GLSL_MUTATING_MM_FIELDS)
    if cand.op == "mul_mat_vecq":
        if cand.reduction == "subgroup_no_shmem" and cand.block_size > cand.warp_size:
            if not (base.reduction == "subgroup_no_shmem" and base.block_size > base.warp_size):
                return True
        return any(getattr(cand, fld) != getattr(base, fld) for fld in _GLSL_MUTATING_VEC_FIELDS)
    if cand.op == "mul_mat_vec_fp":
        if (cand.extra or {}).get("b_type") != (base.extra or {}).get("b_type"):
            return True
        if cand.quant_type.lower() == "f16" and cand.use_hoist != base.use_hoist:
            return True
    return cand.reduction != base.reduction


def verify_candidate_static_and_formal(
    candidate: FlywheelCandidate,
    profile: DeviceProfile,
    *,
    base_genome: KernelGenome,
    m: int,
    n: int,
    k: int,
    compile_spirv: bool = True,
    max_allowed_spills: int = 0,
    use_glslc_opt: Optional[bool] = None,
    out_dir: Optional[Path] = None,
    include_dir: Path = SHADERS_DIR,
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
) -> FormalGateResult:
    """Run static prefilter, GLSL/SPIR-V observability check, cert_checker, and event_verifier."""
    reasons: List[str] = []
    prefilter_v: Optional[PrefilterVerdict] = None
    em_cand: Optional[EmittedShader] = None
    em_base: Optional[EmittedShader] = None

    env_ok, env_reason = validate_env_overrides_for_target(
        candidate.env_overrides,
        candidate.genome,
        profile,
        forwarded_env_keys=forwarded_env_keys,
    )
    if not env_ok:
        reasons.append(env_reason)

    req_zero = (max_allowed_spills == 0)
    prefilter_v = static_prefilter(
        candidate.genome,
        profile,
        m=m,
        n=n,
        k=k,
        compile_spirv=False,
        require_zero_spills=req_zero,
        use_glslc_opt=use_glslc_opt,
        out_dir=out_dir,
    )
    if not prefilter_v.passed:
        reasons.append(f"static_prefilter_failed:{prefilter_v.stage_failed}:{prefilter_v.reason}")
        return FormalGateResult(
            candidate_id=candidate.candidate_id,
            passed=False,
            reasons=tuple(reasons),
            prefilter=prefilter_v,
            emitted=None,
            baseline_emitted=None,
            cert=None,
            bindings=None,
            trace=None,
            event_cert=None,
            cert_status="failed",
            event_status="failed",
            candidate_spv_sha256="",
            baseline_spv_sha256="",
        )

    try:
        cand_glsl, cand_defs, _, _ = emit_glsl_source(candidate.genome, profile, include_dir=include_dir)
        base_glsl, base_defs, _, _ = emit_glsl_source(base_genome, profile, include_dir=include_dir)
    except Exception as exc:
        reasons.append(f"glsl_emit_failed:{exc}")
        return FormalGateResult(
            candidate_id=candidate.candidate_id,
            passed=False,
            reasons=tuple(reasons),
            prefilter=prefilter_v,
            emitted=None,
            baseline_emitted=None,
            cert=None,
            bindings=None,
            trace=None,
            event_cert=None,
            cert_status="failed",
            event_status="failed",
            candidate_spv_sha256="",
            baseline_spv_sha256="",
        )

    cand_spv_bytes = b""
    base_spv_bytes = b""
    cand_sha = ""
    base_sha = ""
    if compile_spirv and not profile.is_cpu:
        try:
            em_base = emit_and_compile(
                base_genome,
                profile=profile,
                use_glslc_opt=use_glslc_opt,
                out_dir=out_dir,
                include_dir=include_dir,
            )
            em_cand = emit_and_compile(
                candidate.genome,
                profile=profile,
                use_glslc_opt=use_glslc_opt,
                out_dir=out_dir,
                include_dir=include_dir,
            )
        except Exception as exc:
            reasons.append(f"spirv_compile_exception:{exc}")
            em_cand = None

        if em_base is None or not em_base.spirv_valid or not em_base.spv_path.is_file():
            msg = "baseline_spirv_missing" if em_base is None else em_base.validation_msg
            reasons.append(f"baseline_spirv_failed:{msg}")
        else:
            raw_base = em_base.spv_path.read_bytes()
            actual_base_sha = hashlib.sha256(raw_base).hexdigest()
            if not is_valid_spirv_bytes(raw_base) or (em_base.spv_sha256 and actual_base_sha != em_base.spv_sha256):
                reasons.append("baseline_spirv_failed:corrupt_or_mismatched_spv")
            else:
                base_spv_bytes = raw_base
                base_sha = actual_base_sha

        if em_cand is None or not em_cand.spirv_valid or not em_cand.spv_path.is_file():
            msg = "candidate_spirv_missing" if em_cand is None else em_cand.validation_msg
            reasons.append(f"candidate_spirv_failed:{msg}")
        else:
            raw_cand = em_cand.spv_path.read_bytes()
            actual_cand_sha = hashlib.sha256(raw_cand).hexdigest()
            if not is_valid_spirv_bytes(raw_cand) or (em_cand.spv_sha256 and actual_cand_sha != em_cand.spv_sha256):
                reasons.append("candidate_spirv_failed:corrupt_or_mismatched_spv")
            else:
                cand_spv_bytes = raw_cand
                cand_sha = actual_cand_sha

        # Observability guard: reject silent no-op mutations
        glsl_expected = _glsl_mutation_expected(candidate.genome, base_genome)
        same_shader_src = (cand_glsl == base_glsl and cand_defs == base_defs)
        if glsl_expected and (same_shader_src or (cand_sha and base_sha and cand_sha == base_sha)):
            reasons.append("unobservable_mutation:glsl_mutated_flag_produced_identical_shader")
        elif em_cand is not None and em_base is not None:
            has_effective_env = bool(candidate.env_overrides) and env_ok
            same_glsl = same_shader_src
            same_spec = (
                em_cand.spec_constants == em_base.spec_constants
                and em_cand.workgroup_size == em_base.workgroup_size
                and em_cand.wg_denoms == em_base.wg_denoms
            )
            same_spv = bool(cand_sha and base_sha and cand_sha == base_sha)
            if same_glsl and same_spec and same_spv and not has_effective_env:
                reasons.append("unobservable_mutation:identical_to_baseline")
    else:
        reasons.append("compile_spirv_required_for_formal_gate")

    cert_obj: Optional[Dict[str, Any]] = None
    bindings: Optional[cert_checker.ArtifactBindings] = None
    cert_status = "failed"
    if cand_spv_bytes and base_spv_bytes:
        try:
            actual_cert_profile = cert_profile_for_device(profile)
            if cert_builder is not None:
                cert_obj, bindings, expected_prof = cert_builder(
                    candidate.genome, profile, cand_spv_bytes, base_spv_bytes
                )
            else:
                cert_obj, bindings, expected_prof = build_candidate_proof_cert(
                    candidate.genome,
                    profile,
                    cand_spv_bytes,
                    base_spv_bytes,
                    env_overrides=candidate.env_overrides,
                )
            if expected_prof != actual_cert_profile:
                reasons.append(f"cert_rejected:expected_profile_mismatch:{expected_prof}!={actual_cert_profile}")
            if bindings is None:
                reasons.append("cert_rejected:missing_bindings")
                verify_bindings = cert_checker.ArtifactBindings(
                    spec_id=f"{candidate.genome.op}_{candidate.genome.quant_type}_{candidate.genome.genome_id()}",
                    target_profile=actual_cert_profile,
                    candidate_spv_sha256=cand_sha,
                    baseline_spv_sha256=base_sha,
                    candidate_spv_bytes=cand_spv_bytes,
                    baseline_spv_bytes=base_spv_bytes,
                )
            else:
                if bindings.candidate_spv_sha256 != cand_sha:
                    reasons.append("cert_rejected:bindings_candidate_spv_sha256_mismatch")
                if bindings.baseline_spv_sha256 != base_sha:
                    reasons.append("cert_rejected:bindings_baseline_spv_sha256_mismatch")
                if bindings.candidate_spv_bytes is not None and hashlib.sha256(bindings.candidate_spv_bytes).hexdigest() != cand_sha:
                    reasons.append("cert_rejected:bindings_candidate_spv_bytes_mismatch")
                if bindings.baseline_spv_bytes is not None and hashlib.sha256(bindings.baseline_spv_bytes).hexdigest() != base_sha:
                    reasons.append("cert_rejected:bindings_baseline_spv_bytes_mismatch")
                if bindings.target_profile is not None and bindings.target_profile != actual_cert_profile:
                    reasons.append("cert_rejected:bindings_target_profile_mismatch")
                verify_bindings = replace(
                    bindings,
                    target_profile=actual_cert_profile,
                    candidate_spv_sha256=cand_sha,
                    baseline_spv_sha256=base_sha,
                    candidate_spv_bytes=cand_spv_bytes,
                    baseline_spv_bytes=base_spv_bytes,
                )
            cv = cert_checker.verify_certificate(
                cert_obj,
                bindings=verify_bindings,
                expected_profile=actual_cert_profile,
            )
            cert_status = cv.status or "failed"
            if not cv.ok:
                codes = ",".join(cv.rejection_codes) or "check_failed"
                reasons.append(f"cert_rejected:{codes}")
            if cv.status != "proved":
                reasons.append(f"cert_status_not_proved:{cv.status}")
            spv_sem_ok, spv_sem_reasons = validate_matmul_spirv_semantics(
                cand_spv_bytes, op=candidate.genome.op
            )
            if not spv_sem_ok:
                cert_status = "unresolved"
                for sr in spv_sem_reasons:
                    reasons.append(f"spv_semantic_failed:{sr}")
            bindings = verify_bindings
        except Exception as exc:
            reasons.append(f"cert_exception:{exc}")
    else:
        reasons.append("missing_compiled_spv_bytes_for_cert")

    trace_obj: Optional[event_verifier.KernelTrace] = None
    event_cert: Optional[Dict[str, Any]] = None
    event_status = "failed"
    if cand_sha:
        try:
            shmem_b = prefilter_v.shmem_bytes if prefilter_v is not None else 0
            if trace_builder is not None:
                trace_obj = trace_builder(candidate.genome, profile, cand_sha, shmem_b)
            else:
                trace_obj = build_candidate_event_trace(
                    candidate.genome,
                    profile,
                    cand_sha,
                    shmem_bytes=shmem_b,
                    m=m,
                    n=n,
                    k=k,
                )
            ev_res = event_verifier.verify_trace(trace_obj)
            event_status = ev_res.verdict
            if not (ev_res.holds_par_eq and ev_res.issues_with_eq):
                reasons.append("event_dual_path_parity_failed")
            if ev_res.verdict != "proved":
                codes = ",".join(dict.fromkeys(iss.code for iss in ev_res.issues)) or ev_res.verdict
                reasons.append(f"event_not_proved:{ev_res.verdict}:{codes}")
            if trace_obj.spv_sha256 != cand_sha:
                reasons.append("ERR_TRACE_SPV_SHA256_MISMATCH")
            if ev_res.verdict == "proved":
                event_cert = event_verifier.build_certificate(trace_obj, ev_res)
                if not event_verifier.verify_certificate(event_cert):
                    reasons.append("event_cert_invalid")
        except Exception as exc:
            reasons.append(f"event_exception:{exc}")
    else:
        reasons.append("missing_candidate_spv_sha256_for_trace")

    dedup = tuple(dict.fromkeys(reasons))
    return FormalGateResult(
        candidate_id=candidate.candidate_id,
        passed=len(dedup) == 0,
        reasons=dedup,
        prefilter=prefilter_v,
        emitted=em_cand,
        baseline_emitted=em_base,
        cert=cert_obj,
        bindings=bindings,
        trace=trace_obj,
        event_cert=event_cert,
        cert_status=cert_status,
        event_status=event_status,
        candidate_spv_sha256=cand_sha,
        baseline_spv_sha256=base_sha,
    )


def generate_flywheel_candidates(
    profile: DeviceProfile,
    op: str,
    quant_type: str,
    m: int,
    n: int,
    k: int,
    *,
    generation: int,
    elites: Sequence[FlywheelCandidate],
    seen_signatures: set[str],
    budget: int,
    seed: int,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
    operator_bandit: Optional[UCB1OperatorBandit] = None,
    include_dir: Path = SHADERS_DIR,
    seen_exec_signatures: Optional[set[str]] = None,
    neutral_dedup_counter: Optional[List[int]] = None,
) -> List[FlywheelCandidate]:
    """Generate 3x over-sampled, exec-signature-deduplicated candidates ranked by UCB surrogate before hardware eval."""
    _strict_non_bool_int(generation, "generation", min_val=0)
    _strict_non_bool_int(budget, "budget", min_val=1)
    rng = random.Random(seed + generation * 7919)
    base_g = baseline_genome(profile, op, quant_type, m, n, k)
    exec_seen = seen_exec_signatures if seen_exec_signatures is not None else set()

    def _safe_exec_sig(g: KernelGenome, env_ov: Tuple[Tuple[str, str], ...]) -> str:
        try:
            return executable_signature(g, profile, env_overrides=env_ov, include_dir=include_dir)
        except Exception:
            sig_payload = canonical_json_dumps(
                {"genome": g.canonical_dict(), "env": [list(pair) for pair in sorted(env_ov)]}
            )
            return hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:24]

    raw_pool: List[Tuple[str, KernelGenome, Tuple[Tuple[str, str], ...], Optional[str], str, str]] = []

    if generation == 0:
        # Axis 1: Structured net-new GLSL/tile candidates distinct from baseline_genome
        if op == "mul_mm_scalar" and profile.is_intel and not profile.coopmat_support:
            if n <= 32:
                raw_pool.append((
                    "glsl_variant",
                    replace(
                        base_g,
                        block_size=128, warp_size=16, bm=128, bn=32, bk=32,
                        wm=32, wn=16, wmiter=2, tm=2, tn=2, k_loop_unroll=0, origin="seeded",
                    ),
                    (),
                    base_g.genome_id(),
                    "Gen9 balanced 128x32 alternative tile (wm=32,wn=16)",
                ))
            else:
                raw_pool.append((
                    "glsl_variant",
                    replace(
                        base_g,
                        block_size=256, warp_size=32, bm=128, bn=64,
                        bk=32 if quant_type in ("f16", "f32") else 64,
                        wm=32, wn=32, wmiter=1, tm=4, tn=2, k_loop_unroll=0, origin="seeded",
                    ),
                    (),
                    base_g.genome_id(),
                    "Gen9 balanced 128x64 alternative tile (wm=32,wn=32)",
                ))
            swz_seed = replace(
                base_g,
                block_size=256, warp_size=32, bm=64, bn=64, bk=32,
                wm=16, wn=32, wmiter=1, tm=4, tn=2, shmem_pad=0,
                k_loop_unroll=1, load_unroll=0,
                swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4),
                swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
                origin="gf2_seed",
            )
            raw_pool.append((
                "glsl_variant",
                swz_seed,
                (),
                base_g.genome_id(),
                "Gen9 zero-spill 64x64 GF(2) CuTe swizzle + rolled B-load",
            ))
        elif op == "mul_mat_vecq":
            if quant_type == "q8_0" and profile.is_nvidia:
                raw_pool.append((
                    "glsl_variant",
                    replace(
                        base_g,
                        block_size=128, num_rows=4, reduction="hybrid",
                        k_unroll=1, use_hoist=0, origin="seeded",
                    ),
                    (),
                    base_g.genome_id(),
                    "Turing 4-warp hybrid Q8_0 k_unroll=1",
                ))
                raw_pool.append((
                    "glsl_variant",
                    replace(
                        base_g,
                        block_size=64, num_rows=4, reduction="subgroup_no_shmem",
                        k_unroll=2, use_hoist=1, origin="seeded",
                    ),
                    (),
                    base_g.genome_id(),
                    "Turing multi-subgroup 64t no-shmem Q8_0 hoist=1",
                ))
            elif quant_type == "q4_K" and profile.is_nvidia:
                raw_pool.append((
                    "glsl_variant",
                    replace(
                        base_g,
                        block_size=64, num_rows=4, reduction="subgroup_no_shmem",
                        k_unroll=2, use_hoist=1, origin="seeded",
                    ),
                    (),
                    base_g.genome_id(),
                    "Turing 2-subgroup Q4_K no-shmem k_unroll=2",
                ))
                raw_pool.append((
                    "glsl_variant",
                    replace(
                        base_g,
                        block_size=128, num_rows=4, reduction="hybrid",
                        k_unroll=1, use_hoist=0, origin="seeded",
                    ),
                    (),
                    base_g.genome_id(),
                    "Turing 4-warp Q4_K hybrid k_unroll=1 allow_hoist=0",
                ))
            elif profile.is_agx:
                ws = profile.warp_size
                for bs, rows, reduc, ku, hoist, desc in (
                    (ws * 4, 8, "hybrid", 1, 0, "Apple AGX 4-warp hybrid rows=8 k_unroll=1 use_hoist=0"),
                    (ws * 4, 8, "hybrid", 2, 0, "Apple AGX 4-warp hybrid rows=8 k_unroll=2 use_hoist=0"),
                    (ws * 2, 8, "shmem", 1, 0, "Apple AGX 2-warp shmem rows=8 k_unroll=1 use_hoist=0"),
                    (ws, 8, "shmem", 2, 0, "Apple AGX 1-warp shmem rows=8 k_unroll=2 use_hoist=0"),
                    (ws * 4, 6, "hybrid", 1, 1, "Apple AGX 4-warp hybrid rows=6 k_unroll=1"),
                    (ws, 6, "shmem", 1, 1, "Apple AGX 1-warp shmem rows=6 k_unroll=1"),
                ):
                    raw_pool.append((
                        "glsl_variant",
                        replace(
                            base_g,
                            block_size=bs, num_rows=rows, reduction=reduc,
                            k_unroll=ku, use_hoist=hoist,
                            q8_0_load_u32=1 if (quant_type == "q8_0" and hoist == 0) else 0,
                            origin="agx_decode_seed",
                        ),
                        (),
                        base_g.genome_id(),
                        desc,
                    ))
            else:
                lane_bits = int(math.log2(max(2, profile.warp_size)))
                if lane_bits >= 4:
                    raw_pool.append((
                        "glsl_variant",
                        replace(
                            base_g,
                            block_size=profile.warp_size * 2,
                            num_rows=4,
                            reduction="subgroup_no_shmem",
                            k_unroll=2,
                            lane_perm=WarpLanePermGF2.xor_swap_groups(lane_bits, 1, 0, 2),
                            origin="gf2_seed",
                        ),
                        (),
                        base_g.genome_id(),
                        "Multi-subgroup GF(2) lane perm + k_unroll=2",
                    ))
        elif op == "mul_mm_cm1":
            if (
                profile.is_nvidia
                and profile.coopmat_support
                and n > 64
                and profile.warp_size == 32
                and profile.coopmat_m == 16
                and profile.coopmat_n == 16
                and profile.coopmat_k == 16
            ):
                alias_ok = 1 if (base_g.f16acc == 1 and quant_type != "bf16") else 0
                for bk_s, desc in (
                    (64, "Turing 8-warp 128x128 BK=64 WM=32 WN=64 coopmat tile"),
                    (32, "Turing 8-warp 128x128 BK=32 WM=32 WN=64 coopmat tile"),
                ):
                    raw_pool.append((
                        "glsl_variant",
                        replace(
                            base_g,
                            block_size=256,
                            bm=128,
                            bn=128,
                            bk=bk_s,
                            wm=32,
                            wn=64,
                            wmiter=2,
                            shmem_pad=4,
                            b_row_major=1,
                            stage_alias_buf_a=alias_ok,
                            load_unroll=1,
                            k_loop_unroll=1,
                            swizzle_a=None,
                            swizzle_b=None,
                            origin="turing_cm1_8warp_seed",
                        ),
                        (),
                        base_g.genome_id(),
                        desc,
                    ))
            if not profile.is_nvidia:
                raw_pool.append((
                    "glsl_variant",
                    replace(base_g, k_loop_unroll=0, origin="seeded"),
                    (),
                    base_g.genome_id(),
                    "Coopmat rolled inner K loop to bound VGPRs",
                ))
                raw_pool.append((
                    "glsl_variant",
                    replace(base_g, load_unroll=0, origin="seeded"),
                    (),
                    base_g.genome_id(),
                    "Coopmat rolled global-to-shmem B/A loads",
                ))

        # Axis 2: Safe runtime dispatch/env toggles (only when applicable AND forwarded by adapter)
        if op.startswith("mul_mm") and not profile.is_cpu and quant_type in _MM_WIDE_P16_QUANTS:
            cur_wide = "1" if not profile.is_nvidia else "0"
            alt_wide = "0" if cur_wide == "1" else "1"
            cand_env = (("GGML_VK_MM_WIDE_P16", alt_wide),)
            ok_env, _ = validate_env_overrides_for_target(
                cand_env, base_g, profile, forwarded_env_keys=forwarded_env_keys
            )
            if ok_env:
                raw_pool.append((
                    "dispatch_env",
                    base_g,
                    cand_env,
                    base_g.genome_id(),
                    f"Toggle GGML_VK_MM_WIDE_P16={alt_wide} for sector-replay/BW balance",
                ))
        if profile.is_agx:
            for env_pair, env_desc in (
                ((("GGML_VK_AGX_ID_BK", "64"),), "Test AGX MoE BK=64 dispatch override"),
                ((("GGML_VK_AGX_SMALL_M_LARGE", "0"),), "Test AGX small-M subgroup vs large-WG tradeoff"),
            ):
                ok_env, _ = validate_env_overrides_for_target(
                    env_pair, base_g, profile, forwarded_env_keys=forwarded_env_keys
                )
                if ok_env:
                    raw_pool.append(("dispatch_env", base_g, env_pair, base_g.genome_id(), env_desc))

    # Normalize any 5-tuple structured seeds to 6-tuple with operator_category="seed"
    norm_pool: List[Tuple[str, KernelGenome, Tuple[Tuple[str, str], ...], Optional[str], str, str]] = []
    for item in raw_pool:
        if len(item) == 5:  # type: ignore[arg-type]
            norm_pool.append((item[0], item[1], item[2], item[3], item[4], "seed"))  # type: ignore[index]
        else:
            norm_pool.append(item)
    raw_pool = norm_pool

    # Iterative evolution from elites + baseline via UCB1 operator bandit mutate & crossover (3x over-generation)
    parents: List[FlywheelCandidate] = list(elites) or [
        FlywheelCandidate(
            candidate_id=f"base_{base_g.genome_id()}",
            axis="dispatch_env",
            genome=base_g,
            env_overrides=(),
            generation=0,
            parent_id=None,
            rationale="Baseline anchor",
            operator_category="seed",
        )
    ]

    allowed_ops = _allowed_operators_for_op(op)
    for idx in range(budget * 6):
        p = parents[idx % len(parents)]
        if len(parents) >= 2 and idx % 3 == 2:
            p2 = parents[(idx + 1) % len(parents)]
            g_child = crossover(p.genome, p2.genome, rng, profile)
            raw_pool.append((
                "hybrid_crossover",
                g_child,
                p.env_overrides,
                p.candidate_id,
                f"Crossover({p.candidate_id}, {p2.candidate_id})",
                "pipeline",
            ))
        else:
            sel_op = (
                operator_bandit.select(rng, allowed=allowed_ops)
                if operator_bandit is not None
                else rng.choice(allowed_ops)
            )
            g_mut, actual_op = mutate_with_operator(p.genome, rng, profile, n_cols=n, operator=sel_op)
            raw_pool.append((
                "glsl_variant",
                g_mut,
                p.env_overrides,
                p.candidate_id,
                f"Mutate[{actual_op}]({p.candidate_id})",
                actual_op,
            ))

    # Diverse global exploratory immigrants (sample_random_genome) prevent premature exhaustion on
    # compact op spaces (e.g. mul_mat_vec_fp) and under-exploration vs equal-budget random_control.
    immigrant_pool: List[Tuple[str, KernelGenome, Tuple[Tuple[str, str], ...], Optional[str], str, str]] = []
    immigrant_attempts = max(budget * 8, 32)
    base_extra = dict(base_g.extra) if base_g.extra else {}
    for _ in range(immigrant_attempts):
        g_rnd = sample_random_genome(rng, profile, op, quant_type, m=m, n=n, k=k)
        if base_extra and not g_rnd.extra:
            g_rnd = replace(g_rnd, extra=dict(base_extra))
        imm_op = rng.choice(allowed_ops)
        immigrant_pool.append((
            "glsl_variant",
            g_rnd,
            (),
            None,
            f"Exploratory immigrant ({op})",
            imm_op,
        ))

    base_sig = hashlib.sha256(
        canonical_json_dumps({"genome": base_g.canonical_dict(), "env": []}).encode("utf-8")
    ).hexdigest()[:16]
    base_exec_sig = _safe_exec_sig(base_g, ())

    # Deduplicate by BOTH canonical genome signature and executable_signature (neutral mutations cost 0 HW evals!)
    pool_cap = budget * 3
    scored_structured: List[Tuple[int, float, int, str, str, FlywheelCandidate]] = []
    scored_immigrants: List[Tuple[int, float, int, str, str, FlywheelCandidate]] = []
    local_exec_seen: set[str] = set()

    def _collect_pool(
        src_pool: Sequence[Tuple[str, KernelGenome, Tuple[Tuple[str, str], ...], Optional[str], str, str]],
        dst_pool: List[Tuple[int, float, int, str, str, FlywheelCandidate]],
        cap: int,
    ) -> None:
        for order_idx, (axis, g, env_ov, parent_id, rationale, op_cat) in enumerate(src_pool):
            if len(dst_pool) >= cap:
                break
            if is_falsified_on_device(g, profile) is not None:
                continue
            if op == "mul_mm_scalar" and (g.bm // max(1, g.wm)) * (g.bn // max(1, g.wn)) != (g.block_size // max(1, g.warp_size)):
                continue
            if op == "mul_mm_scalar" and not _valid_scalar_warp_tiles(g.bm, g.bn, g.block_size, g.warp_size) and g.genome_id() != base_g.genome_id():
                continue
            sig_payload = canonical_json_dumps(
                {"genome": g.canonical_dict(), "env": [list(pair) for pair in sorted(env_ov)]}
            )
            sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
            if sig == base_sig and not env_ov:
                continue
            if sig in seen_signatures:
                continue
            esig = _safe_exec_sig(g, tuple(sorted(env_ov)))
            if esig == base_exec_sig and not env_ov:
                if neutral_dedup_counter is not None:
                    neutral_dedup_counter[0] += 1
                continue
            if esig in exec_seen or esig in local_exec_seen:
                if neutral_dedup_counter is not None:
                    neutral_dedup_counter[0] += 1
                continue
            local_exec_seen.add(esig)

            # Prefilter + UCB surrogate acquisition score when surrogate is fitted (or static score otherwise)
            is_gen0_seed = 1 if (generation == 0 and op_cat == "seed") else 0
            acq_score = 0.0
            if surrogate is not None and surrogate.is_fitted:
                try:
                    feats = SpirvStaticFeatureExtractor.extract_vector(spv_bytes=None, genome=g)
                    pred = surrogate.predict(feats)
                    if pred is not None and math.isfinite(pred):
                        ucb_bonus = (
                            0.5 * math.sqrt(max(0.0, surrogate.cv_mse) / max(1.0, float(surrogate.observation_count)))
                            if surrogate.cv_mse is not None
                            else 0.0
                        )
                        acq_score = pred + ucb_bonus
                except ValueError:
                    acq_score = 0.0
            elif surrogate is not None:
                pf = static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=False, require_zero_spills=False)
                acq_score = pf.static_score if pf.passed else -1e9

            cid = f"fw_g{generation}_{axis[:3]}_{sig[:10]}"
            cand_obj = FlywheelCandidate(
                candidate_id=cid,
                axis=axis,
                genome=g,
                env_overrides=tuple(sorted(env_ov)),
                generation=generation,
                parent_id=parent_id,
                rationale=rationale,
                operator_category=op_cat,
            )
            dst_pool.append((is_gen0_seed, acq_score, -order_idx, sig, esig, cand_obj))

    _collect_pool(raw_pool, scored_structured, pool_cap)
    _collect_pool(immigrant_pool, scored_immigrants, max(budget * 2, 8))

    if surrogate is not None and surrogate.is_fitted:
        scored_structured.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        scored_immigrants.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    else:
        # Preserve structured gen0 seeds first, then static/generation order
        scored_structured.sort(key=lambda item: (item[0], item[2]), reverse=True)
        scored_immigrants.sort(key=lambda item: (item[0], item[2]), reverse=True)

    # Mix structured gen0 seeds + structured mutations + 25-30% exploratory immigrant quota,
    # backfilling from either pool if the other is depleted so search never exhausts prematurely.
    gen0_seeds = [item for item in scored_structured if item[0] == 1]
    non_seed_structured = [item for item in scored_structured if item[0] == 0]

    selected: List[Tuple[int, float, int, str, str, FlywheelCandidate]] = []
    selected.extend(gen0_seeds[:budget])
    rem = budget - len(selected)
    if rem > 0:
        explore_quota = min(len(scored_immigrants), max(1, (budget * 3 + 5) // 10)) if budget >= 3 else (1 if (budget == 2 and rem >= 2 and scored_immigrants) else 0)
        explore_quota = min(explore_quota, rem)
        struct_quota = rem - explore_quota
        picked_struct = non_seed_structured[:struct_quota]
        picked_imm = scored_immigrants[:explore_quota]
        selected.extend(picked_struct)
        selected.extend(picked_imm)
        # Backfill any unfilled slots from unused structured or exploratory candidates
        if len(selected) < budget:
            selected.extend(non_seed_structured[len(picked_struct) : len(picked_struct) + (budget - len(selected))])
        if len(selected) < budget:
            selected.extend(scored_immigrants[len(picked_imm) : len(picked_imm) + (budget - len(selected))])

    out: List[FlywheelCandidate] = []
    for _, _, _, sig, esig, cand_obj in selected[:budget]:
        seen_signatures.add(sig)
        exec_seen.add(esig)
        out.append(cand_obj)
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
    cand: FlywheelCandidate,
    formal_gate: FormalGateResult,
    diagnosis: CeilingDiagnosis,
    config: FlywheelConfig,
    base_genome: KernelGenome,
    *,
    profile: Optional[DeviceProfile] = None,
    remote_random_control: Optional[RemoteRandomControlResult] = None,
) -> AbbaMeasurement:
    """Adapter bridging hardware_eval.run_remote_abba into Flywheel AbbaMeasurement."""
    if formal_gate.emitted is None or formal_gate.baseline_emitted is None:
        raise RuntimeError("Missing compiled EmittedShader for remote ABBA evaluation")
    if cand.env_overrides:
        unsupported = [k_env for k_env, _ in cand.env_overrides if k_env not in REMOTE_FORWARDED_ENV_KEYS]
        if unsupported:
            raise ValueError(f"Remote adapter does not forward env_overrides: {unsupported}")
    cold_kw: Dict[str, Any] = {"cold_pool_mib": config.cold_pool_mib} if config.cold_pool_mib > 0 else {}
    res: AbbaResult = run_remote_abba(
        base_genome,
        formal_gate.baseline_emitted,
        cand.genome,
        formal_gate.emitted,
        config.m,
        config.n,
        config.k,
        host=config.eval_host or get_remote_host(),
        gpu_index=config.eval_gpu_index,
        max_vram_mib=config.max_vram_mib,
        warmup=config.warmup,
        iters=config.iters,
        rounds=config.rounds,
        seed=config.seed + cand.generation,
        profile=profile,
        env_overrides=cand.env_overrides,
        **cold_kw,
    )
    eval_source = f"remote_ssh:{config.eval_host or get_remote_host()}:gpu{config.eval_gpu_index}"
    if not res.ok:
        fallback_us = _strict_non_bool_float(diagnosis.baseline_us, "diagnosis.baseline_us", strictly_positive=True)
        a_us = (
            float(res.a_median_us)
            if (type(res.a_median_us) in (int, float) and math.isfinite(float(res.a_median_us)) and float(res.a_median_us) > 0.0)
            else fallback_us
        )
        b_us = (
            float(res.b_median_us)
            if (type(res.b_median_us) in (int, float) and math.isfinite(float(res.b_median_us)) and float(res.b_median_us) > 0.0)
            else fallback_us
        )
        err_msg = res.error.strip() if isinstance(res.error, str) else str(res.error or "").strip()
        nmse_val = (
            float(res.b_nmse)
            if (type(res.b_nmse) in (int, float) and math.isfinite(float(res.b_nmse)) and float(res.b_nmse) >= 0.0)
            else 1.0
        )
        max_abs_val = (
            float(res.max_ab_diff)
            if (type(res.max_ab_diff) in (int, float) and math.isfinite(float(res.max_ab_diff)) and float(res.max_ab_diff) >= 0.0)
            else 0.0
        )
        return AbbaMeasurement(
            ok=False,
            baseline_us=a_us,
            candidate_us=b_us,
            a_parity_ok=bool(res.a_parity_ok),
            b_parity_ok=bool(res.b_parity_ok),
            ab_parity_ok=bool(res.ab_parity_ok),
            spills=None,
            reg_count=res.b_reg_count,
            shmem_bytes=res.b_shmem_bytes,
            stack_bytes=res.b_stack_bytes,
            nmse=nmse_val,
            max_abs=max_abs_val,
            gflops=0.0,
            ci95_low_pct=None,
            ci95_high_pct=None,
            random_control_speedup_pct=0.0 if remote_random_control is None else float(remote_random_control.speedup_pct),
            random_control_completed=False if remote_random_control is None else bool(remote_random_control.completed),
            random_control_evals=None if remote_random_control is None else int(remote_random_control.evals_used),
            random_control_budget=None if remote_random_control is None else int(remote_random_control.budget),
            random_control_ok=None if remote_random_control is None else bool(remote_random_control.ok),
            random_control_parity_ok=None if remote_random_control is None else bool(remote_random_control.parity_ok),
            cold_pool_bytes=res.cold_pool_bytes,
            eval_source=eval_source,
            error=err_msg or "remote_abba_failed",
        )
    a_us = _strict_non_bool_float(res.a_median_us, "abba.a_median_us", strictly_positive=True)
    b_us = _strict_non_bool_float(res.b_median_us, "abba.b_median_us", strictly_positive=True)
    spills: Optional[int] = res.b_spill_count
    if res.b_stack_bytes is not None and res.b_stack_bytes > 0:
        spills = (spills or 0) + max(1, res.b_stack_bytes // 4)
    elif spills is None and res.b_stack_bytes == 0:
        spills = 0
    return AbbaMeasurement(
        ok=res.ok,
        baseline_us=a_us,
        candidate_us=b_us,
        a_parity_ok=res.a_parity_ok,
        b_parity_ok=res.b_parity_ok,
        ab_parity_ok=res.ab_parity_ok,
        spills=spills,
        reg_count=res.b_reg_count,
        shmem_bytes=res.b_shmem_bytes,
        stack_bytes=res.b_stack_bytes,
        nmse=res.b_nmse,
        max_abs=res.max_ab_diff,
        gflops=res.b_gflops,
        ci95_low_pct=res.ci95_low_pct,
        ci95_high_pct=res.ci95_high_pct,
        random_control_speedup_pct=0.0 if remote_random_control is None else float(remote_random_control.speedup_pct),
        random_control_completed=False if remote_random_control is None else bool(remote_random_control.completed),
        random_control_evals=None if remote_random_control is None else int(remote_random_control.evals_used),
        random_control_budget=None if remote_random_control is None else int(remote_random_control.budget),
        random_control_ok=None if remote_random_control is None else bool(remote_random_control.ok),
        random_control_parity_ok=None if remote_random_control is None else bool(remote_random_control.parity_ok),
        cold_pool_bytes=res.cold_pool_bytes,
        eval_source=eval_source,
        error="",
    )


def _run_remote_random_control(
    *,
    profile: DeviceProfile,
    base_genome: KernelGenome,
    config: FlywheelConfig,
    out_dir: Path,
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
) -> Optional[RemoteRandomControlResult]:
    """Execute an equal-budget paired random-search hardware control on config.eval_host (fail-closed)."""
    rng = random.Random(config.seed + 9973)
    rc_budget = int(config.max_generations * config.candidates_per_generation)
    valid_evals = 0
    best_speedup = 0.0
    best_random_genome: KernelGenome = base_genome
    b_parity_failures = 0
    seen_random: List[KernelGenome] = []
    max_attempts = max(rc_budget * 25, 250)
    max_b_parity_failures = max(rc_budget, 2)

    for trial in range(max_attempts):
        if valid_evals >= rc_budget:
            break
        rg = sample_random_genome(rng, profile, config.op, config.quant_type, m=config.m, n=config.n, k=config.k)
        if rg == base_genome or rg in seen_random:
            continue
        seen_random.append(rg)
        rc_cand = FlywheelCandidate(
            candidate_id=f"rc_trial_{trial}",
            axis="glsl_variant",
            genome=rg,
            generation=0,
            rationale="Paired random-search hardware control",
        )
        fg = verify_candidate_static_and_formal(
            rc_cand,
            profile,
            base_genome=base_genome,
            m=config.m,
            n=config.n,
            k=config.k,
            compile_spirv=config.compile_spirv,
            max_allowed_spills=config.max_allowed_spills,
            use_glslc_opt=config.use_glslc_opt,
            out_dir=out_dir,
            include_dir=config.include_dir,
            cert_builder=cert_builder,
            trace_builder=trace_builder,
            forwarded_env_keys=forwarded_env_keys,
        )
        if not fg.passed or fg.emitted is None or fg.baseline_emitted is None:
            continue
        rc_cold_kw: Dict[str, Any] = {"cold_pool_mib": config.cold_pool_mib} if config.cold_pool_mib > 0 else {}
        res = run_remote_abba(
            base_genome,
            fg.baseline_emitted,
            rg,
            fg.emitted,
            config.m,
            config.n,
            config.k,
            host=config.eval_host or get_remote_host(),
            gpu_index=config.eval_gpu_index,
            max_vram_mib=config.max_vram_mib,
            warmup=config.warmup,
            iters=config.iters,
            rounds=config.rounds,
            seed=config.seed + 777 + trial,
            profile=profile,
            **rc_cold_kw,
        )
        # Fail closed immediately on any runner/SSH/OOM/timeout failure or baseline A parity failure.
        if not res.ok or not res.a_parity_ok:
            return None
        # Do not count failed B/AB-parity random mutations toward equal-budget evals_used;
        # draw replacement random candidates instead (fail closed if retries are exhausted).
        if not (res.b_parity_ok and res.ab_parity_ok):
            b_parity_failures += 1
            if b_parity_failures >= max_b_parity_failures:
                return None
            continue
        valid_evals += 1
        if float(res.speedup_pct) > best_speedup:
            best_speedup = float(res.speedup_pct)
            best_random_genome = rg

    # Fail closed unless all rc_budget slots were filled by genuine valid random trials (no silent A/A backfill).
    if valid_evals != rc_budget:
        return None
    return RemoteRandomControlResult(
        completed=True,
        ok=True,
        parity_ok=True,
        evals_used=valid_evals,
        budget=rc_budget,
        speedup_pct=best_speedup,
        best_genome=best_random_genome,
    )


def apply_e2e_kill_gate_feedback(
    archive: ConstrainedMapElitesArchive,
    e2e_entries: Sequence[Dict[str, Any]],
) -> int:
    """Propagate E2E Kill-Gate feedback onto archive.abba_receipts via export_patch."""
    return record_e2e_kill_gate_feedback(archive, e2e_entries)


def export_verified_flywheel_patch(
    archive: ConstrainedMapElitesArchive,
    profile: DeviceProfile,
    out_patch: Path,
    *,
    min_speedup_pct: float = 5.0,
    repo_root: Path = REPO_ROOT,
    require_hardware: bool = True,
) -> Tuple[Optional[Path], Optional[str], Optional[bool]]:
    """Export verified archive winners to a git-apply-checked unified diff if supported."""
    exported_path: Optional[Path] = None
    if (
        profile.is_intel
        and not profile.coopmat_support
        and get_verified_intel_gen9_winners(
            archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware
        )
    ):
        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "archive.json"
            archive.save(arch_p)
            exported_path = export_intel_gen9_patch(
                arch_p, out_patch, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware
            )
    elif profile.is_nvidia and get_verified_turing_winners(
        archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware
    ):
        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "archive.json"
            archive.save(arch_p)
            exported_path = export_turing_patch(
                arch_p, out_patch, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware
            )
    elif (
        profile.is_amd
        and not profile.coopmat_support
        and get_verified_amd_rdna2_winners(
            archive, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware
        )
    ):
        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "archive.json"
            archive.save(arch_p)
            exported_path = export_amd_rdna2_patch(
                arch_p, out_patch, min_speedup_pct=min_speedup_pct, require_hardware=require_hardware
            )
    else:
        return None, None, None

    patch_text = exported_path.read_text(encoding="utf-8")
    _ensure_ascii_text(patch_text, "exported_flywheel_patch")
    sha = patch_sha256(exported_path)
    if not patch_text.strip():
        # All verified winners are already applied verbatim in the target tree (idempotent no-op).
        return exported_path, sha, True
    chk = subprocess.run(
        ["git", "apply", "--check", str(exported_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    apply_ok = (chk.returncode == 0)
    if not apply_ok:
        raise RuntimeError(f"git apply --check failed on {exported_path}: {chk.stderr.strip()}")
    return exported_path, sha, apply_ok


_UNSET_REMOTE_RC: Any = object()


def run_flywheel_generation(
    *,
    generation: int,
    candidates: Sequence[FlywheelCandidate],
    profile: DeviceProfile,
    db: BootstrapIslandEvolutionDB,
    archive: ConstrainedMapElitesArchive,
    diagnosis: CeilingDiagnosis,
    config: FlywheelConfig,
    base_genome: KernelGenome,
    evaluator: Optional[Callable[[FlywheelCandidate, FormalGateResult, CeilingDiagnosis], AbbaMeasurement]],
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    out_dir: Optional[Path] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
    remote_random_control: Any = _UNSET_REMOTE_RC,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
    operator_bandit: Optional[UCB1OperatorBandit] = None,
) -> Tuple[GenerationReport, Optional[CandidateOutcome], float, float]:
    """Execute one complete compile -> prove -> eval -> admit generation."""
    outcomes: List[CandidateOutcome] = []
    evaluated_count = 0
    formal_rejected = 0
    admitted_count = 0
    best_out: Optional[CandidateOutcome] = None
    best_speedup = 0.0
    best_sol = diagnosis.sol_score.sol_ratio

    arch_dev = _archive_device_name(profile)
    rkey = regime_key(arch_dev, config.op, config.quant_type, config.m, config.n, config.k)
    s_reg = f"{config.op}_{config.quant_type}_{config.m}x{config.n}x{config.k}"
    arch_base = replace(base_genome, device_profile=arch_dev)
    rc_resolved = remote_random_control is not _UNSET_REMOTE_RC
    eff_remote_rc: Optional[RemoteRandomControlResult] = remote_random_control if rc_resolved else None

    for cand in candidates:
        fg = verify_candidate_static_and_formal(
            cand,
            profile,
            base_genome=base_genome,
            m=config.m,
            n=config.n,
            k=config.k,
            compile_spirv=config.compile_spirv,
            max_allowed_spills=config.max_allowed_spills,
            use_glslc_opt=config.use_glslc_opt,
            out_dir=out_dir or config.out_dir,
            include_dir=config.include_dir,
            cert_builder=cert_builder,
            trace_builder=trace_builder,
            forwarded_env_keys=forwarded_env_keys,
        )
        if not fg.passed:
            formal_rejected += 1
            if operator_bandit is not None:
                operator_bandit.update(cand.operator_category, 0.0, won=False)
            db._step += 1
            db.rejected_log.append(
                GateDecision(
                    candidate_id=cand.candidate_id,
                    island=profile.name,
                    shape_regime=s_reg,
                    eligible=False,
                    reasons=fg.reasons or ("formal_gate_rejected",),
                )
            )
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    formal_gate=fg,
                    measurement=None,
                    admission=None,
                    admitted=False,
                    archive_inserted=False,
                    reasons=fg.reasons,
                )
            )
            continue

        if evaluator is not None:
            meas_raw = evaluator(cand, fg, diagnosis)
        elif config.eval_host is not None:
            if not rc_resolved:
                rc_resolved = True
                rc_out_dir = out_dir or config.out_dir
                if rc_out_dir is None:
                    with tempfile.TemporaryDirectory() as tmp_rc_dir:
                        eff_remote_rc = _run_remote_random_control(
                            profile=profile,
                            base_genome=base_genome,
                            config=config,
                            out_dir=Path(tmp_rc_dir),
                            cert_builder=cert_builder,
                            trace_builder=trace_builder,
                            forwarded_env_keys=forwarded_env_keys,
                        )
                else:
                    eff_remote_rc = _run_remote_random_control(
                        profile=profile,
                        base_genome=base_genome,
                        config=config,
                        out_dir=rc_out_dir,
                        cert_builder=cert_builder,
                        trace_builder=trace_builder,
                        forwarded_env_keys=forwarded_env_keys,
                    )
            meas_raw = _eval_candidate_remote_abba(
                cand,
                fg,
                diagnosis,
                config,
                base_genome,
                profile=profile,
                remote_random_control=eff_remote_rc,
            )
        else:
            raise RuntimeError("No ABBA evaluator or eval_host configured for flywheel run")

        evaluated_count += 1
        meas = validate_abba_measurement(meas_raw)
        reasons: List[str] = []

        allow_missing_stats_ok = bool(
            config.allow_missing_pipeline_stats
            and fg.prefilter is not None
            and fg.prefilter.passed
            and fg.prefilter.est_spills <= config.max_allowed_spills
            and meas.stack_bytes in (None, 0)
            and meas.ci95_low_pct is not None
            and meas.ci95_low_pct > 0.0
        )

        if not meas.ok:
            reasons.append("abba_eval_failed")
            if meas.error:
                reasons.append(f"abba_eval_error:{meas.error}")
        if not (meas.a_parity_ok and meas.b_parity_ok and meas.ab_parity_ok):
            reasons.append("parity_failed")
        if meas.spills is None and not allow_missing_stats_ok:
            reasons.append("unknown_spill_counter")
        if meas.reg_count is None:
            if not allow_missing_stats_ok:
                reasons.append("unknown_reg_counter")
        elif meas.reg_count <= 0:
            reasons.append("invalid_zero_reg_counter")

        if meas.ci95_low_pct is None or meas.ci95_high_pct is None:
            reasons.append("missing_ci95_bounds")
        elif meas.ci95_low_pct > meas.ci95_high_pct:
            reasons.append("invalid_ci95_bounds")
        elif meas.ci95_low_pct <= config.aa_noise_floor_pct:
            reasons.append(
                f"ci95_below_aa_noise_floor:{meas.ci95_low_pct:.2f}%<={config.aa_noise_floor_pct:.2f}%"
            )
        if not meas.random_control_completed:
            reasons.append("random_control_not_completed")

        spd = meas.speedup_pct()
        if config.min_speedup_pct > 0.0 and spd < config.min_speedup_pct:
            reasons.append(f"speedup_below_threshold:{spd:.2f}%<{config.min_speedup_pct:.2f}%")
        if not beats_random_control(spd, meas.random_control_speedup_pct):
            reasons.append(
                f"did_not_beat_random_control:{spd:.2f}%<={meas.random_control_speedup_pct:.2f}%"
            )

        # Feed valid measured runtime observations into the online 5-fold CV Ridge surrogate
        if (
            surrogate is not None
            and meas.ok
            and meas.a_parity_ok
            and meas.b_parity_ok
            and meas.ab_parity_ok
            and meas.candidate_us > 0.0
        ):
            eff_gf_obs = meas.gflops if meas.gflops > 0.0 else (diagnosis.flops / (meas.candidate_us * 1e3))
            if math.isfinite(eff_gf_obs) and eff_gf_obs > 0.0:
                spv_b_obs: Optional[bytes] = None
                if fg.emitted is not None and fg.emitted.spv_path.is_file():
                    try:
                        spv_b_obs = fg.emitted.spv_path.read_bytes()
                    except OSError:
                        spv_b_obs = None
                try:
                    feats_obs = SpirvStaticFeatureExtractor.extract_vector(
                        spv_bytes=spv_b_obs if spv_b_obs is not None else None,
                        genome=cand.genome,
                    )
                    surrogate.add_observation(feats_obs, float(eff_gf_obs))
                    surrogate.fit()
                except ValueError:
                    pass

        spills_val = (
            meas.spills
            if meas.spills is not None
            else (int(fg.prefilter.est_spills) if (allow_missing_stats_ok and fg.prefilter is not None) else (config.max_allowed_spills + 1))
        )
        parity_all = bool(meas.a_parity_ok and meas.b_parity_ok and meas.ab_parity_ok and meas.ok)
        non_reg = bool(meas.candidate_us <= meas.baseline_us)
        eval_kind = "hardware" if meas.eval_source.startswith(("remote_ssh:", "hardware:")) else "replay"

        verdict = admit_evolved_candidate(
            candidate_id=cand.candidate_id,
            island=profile.name,
            shape_regime=s_reg,
            kernel_family=f"{config.op}_{config.quant_type}_{cand.axis}",
            profile=profile,
            cert=fg.cert,
            trace=fg.trace,
            measured_us=meas.candidate_us,
            bytes_moved=diagnosis.bytes_moved,
            flops=diagnosis.flops,
            baseline_us=meas.baseline_us,
            spills=spills_val,
            max_allowed_spills=config.max_allowed_spills,
            compiler_ok=bool(fg.emitted is not None and fg.emitted.spirv_valid),
            numerical_pass=parity_all,
            non_regression_pass=non_reg,
            bindings=fg.bindings,
            expected_cert_profile=cert_profile_for_device(profile),
            event_cert=fg.event_cert,
            genome=None,
            m=config.m,
            n=config.n,
            k=config.k,
            compile_spirv=False,
            gate=db.gate,
            lineage={"axis": cand.axis, "generation": generation, "parent_id": cand.parent_id},
            diagnostics={
                "env_overrides": cand.env_dict(),
                "spv_sha256": fg.candidate_spv_sha256,
                "reg_count": meas.reg_count,
                "speedup_pct": spd,
                "eval_kind": eval_kind,
                "eval_source": meas.eval_source,
                "genome": cand.genome.to_dict(),
            },
        )
        for r in verdict.reasons:
            if r not in reasons:
                reasons.append(r)

        cand_sol_r = verdict.sol_score.sol_ratio if verdict.sol_score is not None else 0.0
        cand_ws_bytes = int(meas.cold_pool_bytes) if meas.cold_pool_bytes is not None else None
        cand_anomaly_limit = (
            (roof.ROOF_ANOMALY_PCT / 100.0) if (cand_ws_bytes is not None and cand_ws_bytes >= 64 * 1024 * 1024) else 1.000
        )
        if cand_sol_r > cand_anomaly_limit:
            if "roof_calibration_anomaly_over_100" not in reasons:
                reasons.append("roof_calibration_anomaly_over_100")

        admitted = bool(verdict.admitted and len(reasons) == 0 and verdict.candidate is not None)
        inserted = False
        reg_ok = (meas.reg_count is not None and meas.reg_count > 0) or (
            meas.reg_count is None and allow_missing_stats_ok
        )
        if (
            admitted
            and verdict.candidate is not None
            and reg_ok
            and meas.ci95_low_pct is not None
            and meas.ci95_high_pct is not None
            and meas.random_control_completed
        ):
            db.add(verdict.candidate)
            admitted_count += 1
            sol_r = verdict.sol_score.sol_ratio if verdict.sol_score is not None else 0.0
            occ_val = fg.prefilter.occupancy.occupancy if fg.prefilter is not None else 0.5
            stat_sc = fg.prefilter.static_score if fg.prefilter is not None else 1.0
            eff_gflops = meas.gflops if meas.gflops > 0.0 else (diagnosis.flops / (meas.candidate_us * 1e3))
            arch_genome = replace(cand.genome, device_profile=arch_dev)
            bd_shmem = meas.shmem_bytes if meas.shmem_bytes is not None else (
                fg.prefilter.shmem_bytes if fg.prefilter is not None else 0
            )
            bd = (occupancy_bin(occ_val), shmem_bin(bd_shmem), arch_genome.layout_class_bin())
            entry = ArchiveEntry(
                genome=arch_genome,
                feasible=True,
                eval_kind=eval_kind,
                fitness=eff_gflops,
                median_us=meas.candidate_us,
                gflops=eff_gflops,
                reg_count=meas.reg_count,
                shmem_bytes=meas.shmem_bytes,
                stack_bytes=meas.stack_bytes,
                nmse=meas.nmse,
                occupancy=occ_val,
                bd=bd,
                static_score=stat_sc,
            )
            inserted = archive.insert(rkey, entry)
            archive.regimes[rkey] = dict(sorted(archive.regimes[rkey].items()))
            arch_best = archive.best_entry(rkey, feasible_only=True)
            if arch_best is not None and arch_best.genome.genome_id() == arch_genome.genome_id():
                rnd_abba_rcpt: Dict[str, Any] = {"speedup_pct": meas.random_control_speedup_pct}
                if meas.random_control_ok is not None:
                    rnd_abba_rcpt["ok"] = meas.random_control_ok
                if meas.random_control_parity_ok is not None:
                    rnd_abba_rcpt["parity_ok"] = meas.random_control_parity_ok
                rnd_best_g = (
                    replace(eff_remote_rc.best_genome, device_profile=arch_dev)
                    if (eff_remote_rc is not None and eff_remote_rc.best_genome is not None)
                    else arch_base
                )
                rnd_rcpt: Dict[str, Any] = {
                    "completed": bool(meas.random_control_completed),
                    "best_genome": rnd_best_g.to_dict(),
                    "abba_vs_baseline": rnd_abba_rcpt,
                }
                if meas.random_control_evals is not None:
                    rnd_rcpt["evals_used"] = meas.random_control_evals
                if meas.random_control_budget is not None:
                    rnd_rcpt["budget"] = meas.random_control_budget
                rcpt_payload: Dict[str, Any] = {
                    "regime": rkey,
                    "device": arch_dev,
                    "device_identity": {
                        "profile_name": profile.name,
                        "canonical_export_key": arch_dev,
                        "vendor": profile.vendor,
                        "arch": profile.arch,
                        "driver_backend": profile.driver_backend,
                    },
                    "quant": config.quant_type,
                    "op": config.op,
                    "eval_kind": eval_kind,
                    "eval_source": meas.eval_source,
                    "baseline": {"genome": arch_base.to_dict()},
                    "map_elites_best": {"genome": arch_genome.to_dict(), "gflops": eff_gflops},
                    "map_elites_abba": {
                        "ok": True,
                        "a_parity_ok": meas.a_parity_ok,
                        "b_parity_ok": meas.b_parity_ok,
                        "ab_parity_ok": meas.ab_parity_ok,
                        "speedup_pct": spd,
                        "ci95_low_pct": meas.ci95_low_pct,
                        "ci95_high_pct": meas.ci95_high_pct,
                    },
                    "random_search_control": rnd_rcpt,
                    "spv_sha256": fg.candidate_spv_sha256,
                }
                if meas.random_control_budget is not None:
                    rcpt_payload["budget"] = meas.random_control_budget
                archive.abba_receipts[rkey] = rcpt_payload
            if operator_bandit is not None:
                operator_bandit.update(cand.operator_category, max(0.01, spd), won=True)
            out_item = CandidateOutcome(
                candidate=cand,
                formal_gate=fg,
                measurement=meas,
                admission=verdict,
                admitted=True,
                archive_inserted=inserted,
                reasons=(),
            )
            if best_out is None or spd > best_speedup:
                best_out = out_item
                best_speedup = spd
                best_sol = max(best_sol, sol_r)
        else:
            if operator_bandit is not None:
                operator_bandit.update(cand.operator_category, 0.0, won=False)
            db._step += 1
            rej_reasons = tuple(reasons) or ("admission_rejected",)
            db.rejected_log.append(
                GateDecision(
                    candidate_id=cand.candidate_id,
                    island=profile.name,
                    shape_regime=s_reg,
                    eligible=False,
                    reasons=rej_reasons,
                )
            )
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    formal_gate=fg,
                    measurement=meas,
                    admission=verdict,
                    admitted=False,
                    archive_inserted=False,
                    reasons=rej_reasons,
                )
            )
            continue

        outcomes.append(out_item)

    rep = GenerationReport(
        generation=generation,
        evaluated_count=evaluated_count,
        formal_rejected_count=formal_rejected,
        admitted_count=admitted_count,
        best_candidate_id=None if best_out is None else best_out.candidate.candidate_id,
        best_speedup_pct=best_speedup,
        best_sol_ratio=best_sol,
        stagnation_streak=0 if admitted_count > 0 else 1,
        outcomes=tuple(outcomes),
    )
    return rep, best_out, best_speedup, best_sol


def run_flywheel_loop(
    config: FlywheelConfig,
    *,
    evaluator: Optional[Callable[[FlywheelCandidate, FormalGateResult, CeilingDiagnosis], AbbaMeasurement]] = None,
    sealed_profile: Optional[Mapping[str, Any]] = None,
    cert_builder: Optional[Callable[[KernelGenome, DeviceProfile, bytes, bytes], Tuple[Dict[str, Any], cert_checker.ArtifactBindings, str]]] = None,
    trace_builder: Optional[Callable[[KernelGenome, DeviceProfile, str, int], event_verifier.KernelTrace]] = None,
    e2e_kill_gate_entries: Optional[Sequence[Dict[str, Any]]] = None,
    e2e_kill_gate_evaluator: Optional[Callable[[ConstrainedMapElitesArchive], Sequence[Dict[str, Any]]]] = None,
    forwarded_env_keys: Optional[AbstractSet[str]] = None,
    initial_db: Optional[BootstrapIslandEvolutionDB] = None,
) -> FlywheelResult:
    """Execute full closed-loop bootstrap -> diagnose -> generate -> compile+prove -> eval -> admit -> export."""
    raw_sealed, gpu_prof, _, _ = bootstrap_target_profile(
        sealed_profile=sealed_profile,
        probe_json=config.probe_json,
        reference_probe_name=config.reference_probe_name,
    )
    db = initial_db if initial_db is not None else build_bootstrap_evolution_db(raw_sealed, seed=config.seed)
    archive = ConstrainedMapElitesArchive()

    if config.cold_pool_mib > 0:
        if config.max_vram_mib is not None:
            capped_cold_mib = min(int(config.cold_pool_mib), max(0, int(config.max_vram_mib) - 8))
        else:
            capped_cold_mib = int(config.cold_pool_mib)
    else:
        capped_cold_mib = 0
    diagnosis = diagnose_ceiling_gap(
        gpu_prof,
        config.op,
        config.quant_type,
        config.m,
        config.n,
        config.k,
        config.baseline_us,
        target_sol_ratio=config.target_sol_ratio,
        floor_sol_ratio=config.floor_sol_ratio,
        measured_stream_bw_gbs=config.measured_stream_bw_gbs,
        native_roof_bw_gbs=config.native_roof_bw_gbs,
        measured_peak_tflops=config.measured_peak_tflops,
        cold_pool_bytes=(capped_cold_mib * 1024 * 1024) if capped_cold_mib > 0 else None,
    )

    # Keep the existing plausibility stop separate from certification.
    limit = (roof.ROOF_ANOMALY_PCT / 100.0) if (diagnosis.cold_pool_bytes or diagnosis.bytes_moved) >= roof.COLD_DRAM_THRESHOLD_BYTES else 1.0
    if diagnosis.roof_verdict == "anomaly_over_100" or diagnosis.sol_score.sol_ratio > limit:
        return FlywheelResult(
            stopped_reason="roof_calibration_anomaly_over_100",
            diagnosis=diagnosis,
            generations=(),
            best_outcome=None,
            best_sol_ratio=diagnosis.sol_score.sol_ratio,
            best_speedup_pct=0.0,
            exported_patch_path=None,
            exported_patch_sha256=None,
            git_apply_check_ok=None,
            e2e_kill_gate_updated=0,
            sealed_profile_sha256=str(raw_sealed["profile_sha256"]),
            db_admitted_count=len(db.retained_candidates()),
            db_rejected_count=len(db.rejected_log),
            db=db,
            archive=archive,
        )

    if diagnosis.sol_score.sol_ratio >= config.target_sol_ratio:
        return FlywheelResult(
            stopped_reason="baseline_search_target_reached",
            diagnosis=diagnosis,
            generations=(),
            best_outcome=None,
            best_sol_ratio=diagnosis.sol_score.sol_ratio,
            best_speedup_pct=0.0,
            exported_patch_path=None,
            exported_patch_sha256=None,
            git_apply_check_ok=None,
            e2e_kill_gate_updated=0,
            sealed_profile_sha256=str(raw_sealed["profile_sha256"]),
            db_admitted_count=len(db.retained_candidates()),
            db_rejected_count=len(db.rejected_log),
            db=db,
            archive=archive,
        )

    eff_gpu_prof = replace(
        gpu_prof,
        peak_bw_gbs=(
            config.measured_stream_bw_gbs
            if config.measured_stream_bw_gbs is not None
            else gpu_prof.peak_bw_gbs
        ),
        peak_fp16_tflops=(
            config.measured_peak_tflops
            if config.measured_peak_tflops is not None
            else gpu_prof.peak_fp16_tflops
        ),
    )
    base_genome = baseline_genome(eff_gpu_prof, config.op, config.quant_type, config.m, config.n, config.k)
    elites: List[FlywheelCandidate] = []
    stepping_stones: List[Tuple[float, FlywheelCandidate]] = []
    seen_signatures: set[str] = set()
    seen_exec_signatures: set[str] = set()
    neutral_dedup_counter: List[int] = [0]
    surrogate = OnlineRidgeSurrogate(min_observations=5, n_folds=5, seed=config.seed)
    op_bandit = UCB1OperatorBandit(operators=_allowed_operators_for_op(config.op))
    island_migrations: List[Dict[str, Any]] = []
    island_resets_used = 0
    donor_migrations_consumed = 0
    pending_donor_candidates: List[FlywheelCandidate] = []
    generations: List[GenerationReport] = []
    global_best: Optional[CandidateOutcome] = None
    global_best_speedup = 0.0
    global_best_sol = diagnosis.sol_score.sol_ratio
    stagnation_streak = 0
    stopped_reason = "max_generations_reached"

    with tempfile.TemporaryDirectory() as tmp_spv_dir:
        eff_out_dir = config.out_dir or Path(tmp_spv_dir)
        remote_rc: Optional[RemoteRandomControlResult] = None
        if evaluator is None and config.eval_host is not None:
            remote_rc = _run_remote_random_control(
                profile=eff_gpu_prof,
                base_genome=base_genome,
                config=config,
                out_dir=eff_out_dir,
                cert_builder=cert_builder,
                trace_builder=trace_builder,
                forwarded_env_keys=forwarded_env_keys,
            )
        for gen in range(config.max_generations):
            parent_pool = list(elites) if elites else [cand_s for _, cand_s in stepping_stones[:4]]
            cands = generate_flywheel_candidates(
                eff_gpu_prof,
                config.op,
                config.quant_type,
                config.m,
                config.n,
                config.k,
                generation=gen,
                elites=parent_pool,
                seen_signatures=seen_signatures,
                budget=config.candidates_per_generation,
                seed=config.seed,
                forwarded_env_keys=forwarded_env_keys,
                surrogate=surrogate,
                operator_bandit=op_bandit,
                include_dir=config.include_dir,
                seen_exec_signatures=seen_exec_signatures,
                neutral_dedup_counter=neutral_dedup_counter,
            )
            if pending_donor_candidates:
                merged: List[FlywheelCandidate] = []
                merged_sigs: set[str] = set()
                for dc in pending_donor_candidates:
                    dsig = f"{dc.axis}|{dc.genome.genome_id()}|{dc.env_overrides}"
                    if dsig not in merged_sigs:
                        merged.append(dc)
                        merged_sigs.add(dsig)
                        seen_signatures.add(dsig)
                for gc in cands:
                    if len(merged) >= config.candidates_per_generation:
                        break
                    gsig = f"{gc.axis}|{gc.genome.genome_id()}|{gc.env_overrides}"
                    if gsig not in merged_sigs:
                        merged.append(gc)
                        merged_sigs.add(gsig)
                cands = merged[: config.candidates_per_generation]
                pending_donor_candidates = []
            if not cands:
                stopped_reason = "no_feasible_candidates"
                break

            rep, gen_best, gen_spd, gen_sol = run_flywheel_generation(
                generation=gen,
                candidates=cands,
                profile=eff_gpu_prof,
                db=db,
                archive=archive,
                diagnosis=diagnosis,
                config=config,
                base_genome=base_genome,
                evaluator=evaluator,
                cert_builder=cert_builder,
                trace_builder=trace_builder,
                out_dir=eff_out_dir,
                forwarded_env_keys=forwarded_env_keys,
                remote_random_control=remote_rc,
                surrogate=surrogate,
                operator_bandit=op_bandit,
            )
            improved = (gen_best is not None and gen_spd > global_best_speedup)
            # Track parity-clean, zero-spill faster-than-baseline stepping stones so search can
            # hill-climb past random_control even before the first candidate is admitted.
            for out_c in rep.outcomes:
                m_c = out_c.measurement
                if (
                    m_c is not None
                    and m_c.ok
                    and m_c.a_parity_ok
                    and m_c.b_parity_ok
                    and m_c.ab_parity_ok
                    and (m_c.spills is None or m_c.spills <= config.max_allowed_spills)
                    and m_c.candidate_us < m_c.baseline_us
                ):
                    spd_c = m_c.speedup_pct()
                    if all(
                        existing.genome.genome_id() != out_c.candidate.genome.genome_id()
                        for _, existing in stepping_stones
                    ):
                        stepping_stones.append((spd_c, out_c.candidate))
            stepping_stones.sort(key=lambda pair: pair[0], reverse=True)
            stepping_stones = stepping_stones[:4]
            if improved and gen_best is not None:
                global_best = gen_best
                global_best_speedup = gen_spd
                global_best_sol = max(global_best_sol, gen_sol)
                elites.insert(0, gen_best.candidate)
                elites = elites[:4]
                stagnation_streak = 0
            else:
                stagnation_streak += 1

            rep = replace(rep, stagnation_streak=stagnation_streak)
            generations.append(rep)

            any_candidate_anomaly = False
            for out_c in rep.outcomes:
                if "roof_calibration_anomaly_over_100" in out_c.reasons:
                    any_candidate_anomaly = True
                    break
                c_adm = out_c.admission
                c_sol = (
                    float(c_adm.sol_score.sol_ratio)
                    if (c_adm is not None and c_adm.sol_score is not None)
                    else 0.0
                )
                c_ws = (
                    int(out_c.measurement.cold_pool_bytes)
                    if (out_c.measurement is not None and out_c.measurement.cold_pool_bytes is not None)
                    else None
                )
                c_lim = (roof.ROOF_ANOMALY_PCT / 100.0) if (c_ws is not None and c_ws >= 64 * 1024 * 1024) else 1.000
                if c_sol > c_lim:
                    any_candidate_anomaly = True
                    break

            measured_ws_bytes: Optional[int] = None
            if (
                global_best is not None
                and global_best.measurement is not None
                and global_best.measurement.cold_pool_bytes is not None
            ):
                measured_ws_bytes = int(global_best.measurement.cold_pool_bytes)
            anomaly_limit = (roof.ROOF_ANOMALY_PCT / 100.0) if (measured_ws_bytes is not None and measured_ws_bytes >= 64 * 1024 * 1024) else 1.000
            if any_candidate_anomaly or global_best_sol > anomaly_limit:
                stopped_reason = "roof_calibration_anomaly_over_100"
                break
            if global_best_sol >= config.target_sol_ratio:
                stopped_reason = "search_target_reached"
                break
            if stagnation_streak >= config.stagnation_limit:
                # Wire BootstrapIslandEvolutionDB stagnation reset + donor migration before giving up!
                can_migrate = (
                    island_resets_used < config.max_island_resets
                    and bool(db.islands.get(eff_gpu_prof.name))
                )
                if can_migrate:
                    reset_evt = dict(db.reset_island(eff_gpu_prof.name, reason="stagnation_migration"))
                    island_resets_used += 1
                    stagnation_streak = 0
                    mig_rng = random.Random(config.seed + 104729 * island_resets_used + gen)
                    fresh_anchors: List[FlywheelCandidate] = elites[:1]
                    consumed_donor_ids: List[str] = []

                    # Consume db.island_donor_inspirations populated by reset_island()
                    donors = list(db.island_donor_inspirations.get(eff_gpu_prof.name, []))
                    for d_idx, donor in enumerate(donors):
                        hydrated: Optional[KernelGenome] = None
                        for container in (donor.diagnostics, donor.lineage):
                            raw_g = container.get("genome") if isinstance(container, Mapping) else None
                            if isinstance(raw_g, Mapping):
                                try:
                                    cand_g = KernelGenome.from_dict(dict(raw_g))
                                    cand_g = replace(
                                        cand_g,
                                        device_profile=eff_gpu_prof.name,
                                        op=config.op,
                                        quant_type=config.quant_type,
                                        origin=f"donor_{donor.candidate_id}",
                                    )
                                    if is_falsified_on_device(cand_g, eff_gpu_prof) is None:
                                        hydrated = cand_g
                                        break
                                except (KeyError, TypeError, ValueError):
                                    hydrated = None
                        if hydrated is None:
                            # Foreign-island donor without compatible GPU KernelGenome: derive donor-seeded mutation
                            anchor_g = elites[0].genome if elites else base_genome
                            d_seed = int(hashlib.sha256(f"{donor.candidate_id}:{donor.island}:{gen}".encode("utf-8")).hexdigest()[:8], 16)
                            d_rng = random.Random(d_seed)
                            mut_g, _ = mutate_with_operator(
                                anchor_g, d_rng, eff_gpu_prof, n_cols=config.n, category=None
                            )
                            if mut_g.genome_id() == anchor_g.genome_id():
                                mut_g = sample_random_genome(
                                    d_rng, eff_gpu_prof, config.op, config.quant_type, m=config.m, n=config.n, k=config.k
                                )
                            if is_falsified_on_device(mut_g, eff_gpu_prof) is None:
                                hydrated = replace(mut_g, origin=f"donor_{donor.candidate_id}")
                        if hydrated is not None:
                            donor_cand = FlywheelCandidate(
                                candidate_id=f"donor_r{island_resets_used}_{d_idx}_{hydrated.genome_id()[:8]}",
                                axis="glsl_variant",
                                genome=hydrated,
                                generation=gen + 1,
                                parent_id=donor.candidate_id,
                                rationale=f"Island donor migration from {donor.island}:{donor.candidate_id}",
                                operator_category="tile",
                            )
                            fresh_anchors.append(donor_cand)
                            pending_donor_candidates.append(donor_cand)
                            consumed_donor_ids.append(donor.candidate_id)
                            donor_migrations_consumed += 1

                    # Fill remaining anchor slots with fresh exploration anchors to escape local optimum
                    for m_idx in range(max(0, 4 - len(fresh_anchors))):
                        rg = sample_random_genome(
                            mig_rng, eff_gpu_prof, config.op, config.quant_type, m=config.m, n=config.n, k=config.k
                        )
                        if is_falsified_on_device(rg, eff_gpu_prof) is None:
                            fresh_anchors.append(
                                FlywheelCandidate(
                                    candidate_id=f"mig_r{island_resets_used}_{m_idx}_{rg.genome_id()[:8]}",
                                    axis="glsl_variant",
                                    genome=rg,
                                    generation=gen + 1,
                                    parent_id=elites[0].candidate_id if elites else None,
                                    rationale="Island stagnation reset + exploration anchor",
                                    operator_category="tile",
                                )
                            )
                    reset_evt["consumed_donor_ids"] = consumed_donor_ids
                    island_migrations.append(reset_evt)
                    elites = fresh_anchors[:4]
                    continue
                stopped_reason = "stagnation_early_abort"
                break

    kg_updated = 0
    if e2e_kill_gate_entries:
        kg_updated += apply_e2e_kill_gate_feedback(archive, e2e_kill_gate_entries)
    if e2e_kill_gate_evaluator is not None:
        live_entries = list(e2e_kill_gate_evaluator(archive))
        if live_entries:
            kg_updated += apply_e2e_kill_gate_feedback(archive, live_entries)

    exp_path_str: Optional[str] = None
    exp_sha: Optional[str] = None
    apply_ok: Optional[bool] = None
    if config.export_patch_path is not None and stopped_reason != "roof_calibration_anomaly_over_100":
        exp_p, exp_sha, apply_ok = export_verified_flywheel_patch(
            archive,
            gpu_prof,
            config.export_patch_path,
            min_speedup_pct=config.min_speedup_pct,
            require_hardware=(evaluator is None),
        )
        if exp_p is not None:
            exp_path_str = str(exp_p)

    return FlywheelResult(
        stopped_reason=stopped_reason,
        diagnosis=diagnosis,
        generations=tuple(generations),
        best_outcome=global_best,
        best_sol_ratio=global_best_sol,
        best_speedup_pct=global_best_speedup,
        exported_patch_path=exp_path_str,
        exported_patch_sha256=exp_sha,
        git_apply_check_ok=apply_ok,
        e2e_kill_gate_updated=kg_updated,
        sealed_profile_sha256=str(raw_sealed["profile_sha256"]),
        db_admitted_count=len(db.retained_candidates()),
        db_rejected_count=len(db.rejected_log),
        db=db,
        archive=archive,
        island_migrations=tuple(island_migrations),
        donor_migrations_consumed=donor_migrations_consumed,
        operator_bandit_stats=op_bandit.to_dict(),
        surrogate_observations=surrogate.observation_count,
        surrogate_fitted=surrogate.is_fitted,
        neutral_dedup_skipped=neutral_dedup_counter[0],
    )


def _deterministic_self_test_evaluator(
    cand: FlywheelCandidate,
    fg: FormalGateResult,
    diag: CeilingDiagnosis,
) -> AbbaMeasurement:
    """Offline deterministic replay evaluator for `--self-test` verification only."""
    sp = fg.emitted
    if sp is None or not sp.spirv_valid:
        raise RuntimeError("Self-test evaluator should never receive uncompiled SPIR-V")
    if cand.axis == "glsl_variant":
        gain = 1.22 if cand.genome.k_loop_unroll == 0 else 1.15
    elif cand.axis == "hybrid_crossover":
        gain = 1.19
    else:
        gain = 1.07
    cand_us = diag.baseline_us / gain
    spd = ((diag.baseline_us - cand_us) / cand_us) * 100.0
    return AbbaMeasurement(
        ok=True,
        baseline_us=diag.baseline_us,
        candidate_us=cand_us,
        a_parity_ok=True,
        b_parity_ok=True,
        ab_parity_ok=True,
        spills=0,
        reg_count=84,
        shmem_bytes=fg.prefilter.shmem_bytes if fg.prefilter is not None else 0,
        stack_bytes=0,
        nmse=1e-6,
        max_abs=1e-4,
        gflops=diag.flops / (cand_us * 1e3),
        ci95_low_pct=round(spd - 0.8, 2),
        ci95_high_pct=round(spd + 0.8, 2),
        random_control_speedup_pct=2.0,
        random_control_completed=True,
        eval_source="self_test_replay",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SandRunes-Evolve autonomous closed-loop flywheel controller")
    ap.add_argument("--self-test", action="store_true", help="Run fail-closed end-to-end flywheel self-test")
    ap.add_argument("--probe-ref", type=str, default=None, help="Named reference probe fixture (e.g., adreno830, apple_m4_kk)")
    ap.add_argument("--probe-json", type=Path, default=None, help="Path to device probe JSON")
    ap.add_argument("--op", type=str, default="mul_mm_scalar")
    ap.add_argument("--quant", type=str, default="q4_K")
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--baseline-us", type=float, default=16500.0)
    ap.add_argument("--measured-stream-bw", type=float, default=None)
    ap.add_argument("--native-roof-bw", type=float, default=None)
    ap.add_argument("--measured-peak-tflops", type=float, default=None)
    ap.add_argument("--allow-missing-pipeline-stats", action="store_true")
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--stagnation-limit", type=int, default=4)
    ap.add_argument("--floor-sol", type=float, default=0.990)
    ap.add_argument("--target-sol", type=float, default=0.999)
    ap.add_argument("--min-speedup", type=float, default=0.0)
    ap.add_argument("--aa-noise-floor", type=float, default=0.0)
    ap.add_argument("--export-patch", type=Path, default=None)
    ap.add_argument("--eval-host", type=str, default=None)
    ap.add_argument("--gpu-index", type=int, default=1)
    ap.add_argument("--max-vram-mib", type=float, default=None)
    ap.add_argument("--cold-pool-mib", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--json", action="store_true", help="Emit canonical finite ASCII JSON output")
    return ap


def _run_cli_self_test(as_json: bool) -> int:
    compiler_bin = find_glslc()
    if compiler_bin is None:
        raise RuntimeError("glslc/glslangValidator required for flywheel --self-test (set SANDRUNE_GLSLC or PATH)")

    intel = get_device_profile("intel_uhd_gen9")
    probe_intel = raw_probe_from_device_profile(intel, driver_name="anv")
    sealed_i = seal_runtime_profile(probe_intel)

    with tempfile.TemporaryDirectory() as td:
        patch_p = Path(td) / "self_test_gen9.patch"
        cfg = FlywheelConfig(
            op="mul_mm_scalar",
            quant_type="q4_K",
            m=4096,
            n=64,
            k=4096,
            baseline_us=18000.0,
            max_generations=2,
            candidates_per_generation=4,
            stagnation_limit=2,
            target_sol_ratio=0.95,
            min_speedup_pct=5.0,
            export_patch_path=patch_p,
            measured_stream_bw_gbs=38.0,
            native_roof_bw_gbs=41.0,
        )
        res = run_flywheel_loop(cfg, evaluator=_deterministic_self_test_evaluator, sealed_profile=sealed_i)
        if res.db_admitted_count < 1:
            raise RuntimeError("Flywheel --self-test expected >= 1 admitted winner")
        if not res.git_apply_check_ok or not patch_p.is_file():
            raise RuntimeError("Flywheel --self-test failed to export git-apply-clean patch")

    if as_json:
        print(res.to_json())
    else:
        print(
            f"[flywheel self-test PASS] stopped={res.stopped_reason} "
            f"admitted={res.db_admitted_count} best_speedup=+{res.best_speedup_pct:.2f}% "
            f"sol={res.best_sol_ratio:.4f} patch_sha256={res.exported_patch_sha256}"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return _run_cli_self_test(args.json)

    if args.eval_host is None:
        raise SystemExit("Either --self-test or --eval-host <configured-remote-host> is required")

    cfg = FlywheelConfig(
        op=args.op,
        quant_type=args.quant,
        m=args.m,
        n=args.n,
        k=args.k,
        baseline_us=args.baseline_us,
        probe_json=args.probe_json,
        reference_probe_name=args.probe_ref,
        max_generations=args.generations,
        candidates_per_generation=args.candidates,
        stagnation_limit=args.stagnation_limit,
        floor_sol_ratio=args.floor_sol,
        target_sol_ratio=args.target_sol,
        min_speedup_pct=args.min_speedup,
        aa_noise_floor_pct=args.aa_noise_floor,
        export_patch_path=args.export_patch,
        measured_stream_bw_gbs=args.measured_stream_bw,
        native_roof_bw_gbs=args.native_roof_bw,
        measured_peak_tflops=args.measured_peak_tflops,
        allow_missing_pipeline_stats=args.allow_missing_pipeline_stats,
        eval_host=args.eval_host,
        eval_gpu_index=args.gpu_index,
        max_vram_mib=args.max_vram_mib,
        cold_pool_mib=args.cold_pool_mib,
        seed=args.seed,
    )
    est_mib = estimate_vram_mib(cfg.op, cfg.quant_type, cfg.m, cfg.n, cfg.k)
    if cfg.max_vram_mib is not None and est_mib > cfg.max_vram_mib:
        raise RuntimeError(f"Estimated VRAM {est_mib:.1f} MiB > max_vram_mib={cfg.max_vram_mib:.1f} MiB")

    res = run_flywheel_loop(cfg)
    if args.json:
        print(res.to_json())
    else:
        print(
            f"[flywheel DONE] stopped={res.stopped_reason} admitted={res.db_admitted_count} "
            f"best_speedup=+{res.best_speedup_pct:.2f}% best_sol={res.best_sol_ratio:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
