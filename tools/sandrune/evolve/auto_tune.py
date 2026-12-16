"""Autonomous zero-knowledge unseen-chip diagnosis, ABBA evaluation, and closed-loop admission."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import shlex
import struct
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .. import sandrune_evolve
from .bootstrap import (
    RawProbeData,
    _assert_all_finite_json,
    _canonical_sha256,
    _is_valid_sha256_hex,
    _reject_json_constant,
    get_reference_probe,
    seal_runtime_profile,
    verify_sealed_profile,
)
from .device_profiles import DeviceProfile
from .glsl_emitter import validate_matmul_spirv_semantics
from .unified_gate import (
    BootstrapIslandEvolutionDB,
    SOLScore,
    build_bootstrap_evolution_db,
    canonical_json_dumps,
    compute_sol_score,
)

AUTOTUNE_RECEIPT_VERSION = "sandrunes.autotune_receipt.v1"

ALLOWED_OPS = frozenset({"MUL_MAT", "MUL_MAT_ID"})

# Explicit bounded hypothesis catalog paired with opt-in override toggles.
HYPOTHESIS_SPECS: Dict[str, Dict[str, Any]] = {
    "GGML_VK_DISABLE_Q4_0_SB8=1": {
        "env_vars": {"GGML_VK_DISABLE_Q4_0_SB8": "1"},
        "opt_in_override_env": "GGML_VK_FORCE_Q4_0_SB8=1",
        "target_file": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "backend": "gpu",
        "description": "Disable Q4_0_SB8 SoA repacking when high VGPR pressure caps wave occupancy.",
    },
    "GGML_VK_DISABLE_Q6_K_SB8=1": {
        "env_vars": {"GGML_VK_DISABLE_Q6_K_SB8": "1"},
        "opt_in_override_env": "GGML_VK_FORCE_Q6_K_SB8=1",
        "target_file": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "backend": "gpu",
        "description": "Disable Q6_K_SB8 repacking when L1/L2 locality or VGPR pressure degrades.",
    },
    "GGML_VK_DISABLE_F16_B_MMV=1": {
        "env_vars": {"GGML_VK_DISABLE_F16_B_MMV": "1"},
        "opt_in_override_env": "GGML_VK_FORCE_F16_B_MMV=1",
        "target_file": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "backend": "gpu",
        "description": "Disable FP16 B-vector staging in matvec when conversion stalls or spills occur.",
    },
    "GGML_VK_DISABLE_MMVQ=1": {
        "env_vars": {"GGML_VK_DISABLE_MMVQ": "1"},
        "opt_in_override_env": "GGML_VK_FORCE_MMVQ=1",
        "target_file": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "backend": "gpu",
        "description": "Bypass integer-dot MMVQ in favor of native FP16 / dot2 matvec.",
    },
    "GGML_VK_FORCE_MMVQ=1": {
        "env_vars": {"GGML_VK_FORCE_MMVQ": "1"},
        "opt_in_override_env": "GGML_VK_DISABLE_MMVQ=1",
        "target_file": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "backend": "gpu",
        "description": "Force DP4A integer-dot MMVQ when scalar FP16 matvec underperforms BW SOL.",
    },
    "GGML_VK_DISABLE_DOT2=1": {
        "env_vars": {"GGML_VK_DISABLE_DOT2": "1"},
        "opt_in_override_env": "GGML_VK_FORCE_DOT2=1",
        "target_file": "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "backend": "gpu",
        "description": "Disable fp16_dot2 packed path when driver lowering increases register pressure.",
    },
    "cpu_fallback": {
        "env_vars": {"SANDRUNE_BACKEND": "cpu_fallback"},
        "opt_in_override_env": "SANDRUNE_FORCE_GPU=1",
        "target_file": "tools/sandrune/sandrune",
        "backend": "cpu",
        "description": "Route regime to host CPU NEON/AVX2 SIMD island when GPU bus SOL loses to CPU.",
    },
}


def _strict_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a strict str, got {type(val).__name__}")
    if not allow_empty and not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def _strict_int(
    val: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be a strict int, got {type(val).__name__}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def _strict_non_bool_float(
    val: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    exclusive_min: Optional[float] = None,
) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be int or float (non-bool), got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if exclusive_min is not None and fval <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {fval}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def _strict_float_only(val: Any, name: str) -> float:
    if type(val) is not float:
        raise ValueError(f"{name} must be a strict float, got {type(val).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return val


def _strict_dict(val: Any, name: str) -> Dict[str, Any]:
    if type(val) is not dict:
        raise ValueError(f"{name} must be a dict, got {type(val).__name__}")
    return val


def _strict_env_map(env_vars: Any, name: str) -> Dict[str, str]:
    if not isinstance(env_vars, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(env_vars).__name__}")
    out: Dict[str, str] = {}
    for k, v in env_vars.items():
        ks = _strict_str(k, f"{name}.key")
        vs = _strict_str(v, f"{name}[{ks!r}]")
        out[ks] = vs
    if not out:
        raise ValueError(f"{name} must contain at least one environment variable entry")
    return out


def _normalize_float_tuple(vals: Any, name: str, *, min_len: int = 1) -> Tuple[float, ...]:
    if isinstance(vals, (str, bytes, bytearray)) or not isinstance(vals, Sequence):
        raise ValueError(f"{name} must be a sequence of positive finite numbers")
    if len(vals) < min_len:
        raise ValueError(f"{name} must have length >= {min_len} (got {len(vals)})")
    return tuple(
        _strict_non_bool_float(v, f"{name}[{idx}]", exclusive_min=0.0)
        for idx, v in enumerate(vals)
    )


def _geomean(values: Sequence[float], weights: Sequence[float]) -> float:
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty and equal length")
    total_w = 0.0
    acc = 0.0
    for val, w in zip(values, weights):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"geometric mean value must be positive and finite, got {val!r}")
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"geometric mean weight must be positive and finite, got {w!r}")
        acc += w * math.log(val)
        total_w += w
    return math.exp(acc / total_w)


@dataclass(frozen=True)
class ProfRecord:
    """Single parsed SANDRUNE_PROF=1 telemetry observation for one pipeline + shape regime."""

    pipeline: str
    vgprs: int
    sgprs: int
    spills_s: int
    spills_v: int
    lds_bytes: int
    waves_per_simd: float
    us_per_run: float
    bytes_moved: float
    flops: float
    regime: str
    quant: str
    op: str = "MUL_MAT"
    n_cols: int = 1
    max_waves_per_simd: Optional[float] = None

    def __post_init__(self) -> None:
        _strict_str(self.pipeline, "ProfRecord.pipeline")
        _strict_int(self.vgprs, "ProfRecord.vgprs", min_value=0)
        _strict_int(self.sgprs, "ProfRecord.sgprs", min_value=0)
        _strict_int(self.spills_s, "ProfRecord.spills_s", min_value=0)
        _strict_int(self.spills_v, "ProfRecord.spills_v", min_value=0)
        _strict_int(self.lds_bytes, "ProfRecord.lds_bytes", min_value=0)
        object.__setattr__(
            self,
            "waves_per_simd",
            _strict_non_bool_float(self.waves_per_simd, "ProfRecord.waves_per_simd", min_value=0.0),
        )
        object.__setattr__(
            self,
            "us_per_run",
            _strict_non_bool_float(self.us_per_run, "ProfRecord.us_per_run", exclusive_min=0.0),
        )
        b_moved = _strict_non_bool_float(self.bytes_moved, "ProfRecord.bytes_moved", min_value=0.0)
        n_flops = _strict_non_bool_float(self.flops, "ProfRecord.flops", min_value=0.0)
        if b_moved == 0.0 and n_flops == 0.0:
            raise ValueError("ProfRecord requires bytes_moved > 0 or flops > 0")
        object.__setattr__(self, "bytes_moved", b_moved)
        object.__setattr__(self, "flops", n_flops)
        _strict_str(self.regime, "ProfRecord.regime")
        q_norm = _strict_str(self.quant, "ProfRecord.quant").strip().lower()
        object.__setattr__(self, "quant", q_norm)
        op_str = _strict_str(self.op, "ProfRecord.op")
        if op_str not in ALLOWED_OPS:
            raise ValueError(f"ProfRecord.op must be one of {sorted(ALLOWED_OPS)}, got {op_str!r}")
        _strict_int(self.n_cols, "ProfRecord.n_cols", min_value=1)
        if self.max_waves_per_simd is not None:
            object.__setattr__(
                self,
                "max_waves_per_simd",
                _strict_non_bool_float(
                    self.max_waves_per_simd, "ProfRecord.max_waves_per_simd", exclusive_min=0.0
                ),
            )

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["waves_per_simd"] = float(self.waves_per_simd)
        raw["us_per_run"] = float(self.us_per_run)
        raw["bytes_moved"] = float(self.bytes_moved)
        raw["flops"] = float(self.flops)
        if self.max_waves_per_simd is not None:
            raw["max_waves_per_simd"] = float(self.max_waves_per_simd)
        _assert_all_finite_json(raw, "ProfRecord")
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProfRecord":
        obj = _strict_dict(dict(data), "ProfRecord")
        req = {
            "pipeline",
            "vgprs",
            "sgprs",
            "spills_s",
            "spills_v",
            "lds_bytes",
            "waves_per_simd",
            "us_per_run",
            "bytes_moved",
            "flops",
            "regime",
            "quant",
        }
        allowed = req | {"op", "n_cols", "max_waves_per_simd"}
        missing = sorted(req - set(obj.keys()))
        extra = sorted(set(obj.keys()) - allowed)
        if missing:
            raise ValueError(f"ProfRecord missing fields: {missing}")
        if extra:
            raise ValueError(f"ProfRecord unexpected fields: {extra}")
        return cls(
            pipeline=obj["pipeline"],
            vgprs=obj["vgprs"],
            sgprs=obj["sgprs"],
            spills_s=obj["spills_s"],
            spills_v=obj["spills_v"],
            lds_bytes=obj["lds_bytes"],
            waves_per_simd=obj["waves_per_simd"],
            us_per_run=obj["us_per_run"],
            bytes_moved=obj["bytes_moved"],
            flops=obj["flops"],
            regime=obj["regime"],
            quant=obj["quant"],
            op=obj.get("op", "MUL_MAT"),
            n_cols=obj.get("n_cols", 1),
            max_waves_per_simd=obj.get("max_waves_per_simd"),
        )


@dataclass(frozen=True)
class KernelFinding:
    """Per-kernel SOL + hardware occupancy diagnostic produced by diagnose_unseen_chip."""

    pipeline: str
    op: str
    regime: str
    quant: str
    n_cols: int
    vgprs: int
    sgprs: int
    spills_total: int
    lds_bytes: int
    waves_per_simd: float
    ref_max_waves: float
    wave_occupancy_ratio: float
    us_per_run: float
    achieved_bw_gbs: float
    bw_util_ratio: float
    bound_regime: str
    sol_pct: float
    headroom_pct: float
    arbitration_winner: str
    bottlenecks: Tuple[str, ...]
    proposed_hypotheses: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        for k in (
            "waves_per_simd",
            "ref_max_waves",
            "wave_occupancy_ratio",
            "us_per_run",
            "achieved_bw_gbs",
            "bw_util_ratio",
            "sol_pct",
            "headroom_pct",
        ):
            out[k] = float(out[k])
        out["bottlenecks"] = list(self.bottlenecks)
        out["proposed_hypotheses"] = list(self.proposed_hypotheses)
        _assert_all_finite_json(out, "KernelFinding")
        return out


@dataclass(frozen=True)
class TuningHypothesis:
    """Bounded, device-agnostic tuning hypothesis triggered by hardware/SOL evidence."""

    hypothesis_id: str
    env_vars: Dict[str, str]
    opt_in_override_env: str
    target_file: str
    backend: str
    priority_score: float
    triggered_by_pipelines: Tuple[str, ...]
    trigger_reasons: Tuple[str, ...]
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "hypothesis_id": self.hypothesis_id,
            "env_vars": dict(self.env_vars),
            "opt_in_override_env": self.opt_in_override_env,
            "target_file": self.target_file,
            "backend": self.backend,
            "priority_score": float(self.priority_score),
            "triggered_by_pipelines": list(self.triggered_by_pipelines),
            "trigger_reasons": list(self.trigger_reasons),
            "rationale": self.rationale,
        }
        _assert_all_finite_json(out, "TuningHypothesis")
        return out


@dataclass(frozen=True)
class ChipDiagnosis:
    """Complete zero-knowledge bottleneck diagnosis for a sealed unseen-chip profile."""

    profile_sha256: str
    gpu_island: Optional[str]
    cpu_island: str
    device_name: str
    overall_arbitration_winner: str
    findings: Tuple[KernelFinding, ...]
    hypotheses: Tuple[TuningHypothesis, ...]

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "profile_sha256": self.profile_sha256,
            "gpu_island": self.gpu_island,
            "cpu_island": self.cpu_island,
            "device_name": self.device_name,
            "overall_arbitration_winner": self.overall_arbitration_winner,
            "findings": [f.to_dict() for f in self.findings],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
        }
        _assert_all_finite_json(out, "ChipDiagnosis")
        return out


def _parse_prof_kv_line(line: str, line_no: int) -> ProfRecord:
    tokens = shlex.split(line)
    if not tokens:
        raise ValueError(f"Empty SANDRUNE_PROF line at line {line_no}")
    raw: Dict[str, Any] = {}
    int_fields = {"vgprs", "sgprs", "spills_s", "spills_v", "lds_bytes", "n_cols"}
    float_fields = {"waves_per_simd", "us_per_run", "bytes_moved", "flops", "max_waves_per_simd"}
    for tok in tokens:
        if "=" not in tok:
            continue
        key, val = tok.split("=", 1)
        if key in int_fields:
            if val.lower() in ("true", "false"):
                raise ValueError(f"line {line_no}: bool literal invalid for int field {key}")
            try:
                raw[key] = int(val)
            except ValueError as exc:
                raise ValueError(f"line {line_no}: invalid int for {key}: {val!r}") from exc
        elif key in float_fields:
            if val.lower() in ("true", "false"):
                raise ValueError(f"line {line_no}: bool literal invalid for float field {key}")
            try:
                fval = float(val)
            except ValueError as exc:
                raise ValueError(f"line {line_no}: invalid float for {key}: {val!r}") from exc
            if not math.isfinite(fval):
                raise ValueError(f"line {line_no}: non-finite float for {key}: {val!r}")
            raw[key] = fval
        elif key in {"pipeline", "regime", "quant", "op"}:
            raw[key] = val
    return ProfRecord.from_dict(raw)


def parse_prof_records(
    source: Union[str, Sequence[Union[ProfRecord, Mapping[str, Any]]]],
) -> Tuple[ProfRecord, ...]:
    """
    Parse SANDRUNE_PROF=1 records from a sequence of ProfRecord/dicts or raw text
    (JSON array, JSON lines, or key=value lines). Fail-closed on malformed records.
    """
    if isinstance(source, str):
        stripped = source.strip()
        if not stripped:
            raise ValueError("SANDRUNE_PROF input string is empty")
        if stripped.startswith("["):
            parsed = json.loads(stripped, parse_constant=_reject_json_constant)
            if type(parsed) is not list:
                raise ValueError("JSON root must be a list of ProfRecord objects")
            return parse_prof_records(parsed)
        out: List[ProfRecord] = []
        for idx, raw_line in enumerate(source.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("{"):
                obj = json.loads(line, parse_constant=_reject_json_constant)
                out.append(ProfRecord.from_dict(obj))
            else:
                out.append(_parse_prof_kv_line(line, idx))
        if not out:
            raise ValueError("No valid SANDRUNE_PROF records parsed from text")
        return tuple(out)

    if isinstance(source, (bytes, bytearray)) or not isinstance(source, Sequence):
        raise ValueError(f"prof_records must be str or sequence, got {type(source).__name__}")
    if len(source) == 0:
        raise ValueError("prof_records must contain at least 1 record")
    parsed_list: List[ProfRecord] = []
    for idx, item in enumerate(source):
        if isinstance(item, ProfRecord):
            parsed_list.append(item)
        elif isinstance(item, Mapping):
            parsed_list.append(ProfRecord.from_dict(item))
        else:
            raise ValueError(
                f"prof_records[{idx}] must be ProfRecord or Mapping, got {type(item).__name__}"
            )
    return tuple(parsed_list)


def _arbitration_regime_for_record(rec: ProfRecord) -> str:
    if rec.quant in {"q1_0", "tq1_0", "tq2_0"} and rec.n_cols <= 8:
        return "decode_q1"
    if rec.n_cols >= 64 or "prefill" in rec.regime.lower():
        return "prefill"
    return "decode_kquant"


def _add_hypothesis_vote(
    votes: Dict[str, Dict[str, Any]],
    hyp_id: str,
    pipeline: str,
    reason: str,
    priority: float,
    found_on_record: List[str],
) -> None:
    if hyp_id not in HYPOTHESIS_SPECS:
        raise ValueError(f"Unknown hypothesis spec: {hyp_id!r}")
    if hyp_id not in found_on_record:
        found_on_record.append(hyp_id)
    entry = votes.setdefault(
        hyp_id,
        {
            "priority": priority,
            "pipelines": [],
            "reasons": [],
        },
    )
    if priority > entry["priority"]:
        entry["priority"] = priority
    if pipeline not in entry["pipelines"]:
        entry["pipelines"].append(pipeline)
    if reason not in entry["reasons"]:
        entry["reasons"].append(reason)


def diagnose_unseen_chip(
    sealed_profile: Mapping[str, Any],
    prof_records: Union[str, Sequence[Union[ProfRecord, Mapping[str, Any]]]],
    *,
    bw_sol_threshold: float = 0.65,
    compute_sol_threshold: float = 0.50,
    occupancy_cap_threshold: float = 0.65,
) -> ChipDiagnosis:
    """
    Diagnose unseen-chip register/occupancy/SOL bottlenecks from a verified
    sandrunes.device_profile.v1 payload and SANDRUNE_PROF=1 telemetry.
    """
    bw_thresh = _strict_non_bool_float(
        bw_sol_threshold, "bw_sol_threshold", exclusive_min=0.0, max_value=1.0
    )
    comp_thresh = _strict_non_bool_float(
        compute_sol_threshold, "compute_sol_threshold", exclusive_min=0.0, max_value=1.0
    )
    occ_thresh = _strict_non_bool_float(
        occupancy_cap_threshold, "occupancy_cap_threshold", exclusive_min=0.0, max_value=1.0
    )

    gpu_prof, cpu_prof, probe, arbitration = verify_sealed_profile(sealed_profile)
    records = parse_prof_records(prof_records)
    profile_sha = _strict_str(sealed_profile["profile_sha256"], "profile_sha256")
    eval_prof = cpu_prof if gpu_prof.is_cpu else gpu_prof

    findings: List[KernelFinding] = []
    votes: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        sol: SOLScore = compute_sol_score(rec.us_per_run, rec.bytes_moved, rec.flops, eval_prof)
        achieved_bw_gbs = rec.bytes_moved / (rec.us_per_run * 1e3)
        bw_util = achieved_bw_gbs / eval_prof.peak_bw_gbs
        ref_max_waves = (
            rec.max_waves_per_simd
            if rec.max_waves_per_simd is not None
            else float(eval_prof.max_warps_per_sm)
        )
        wave_occ = min(1.0, rec.waves_per_simd / ref_max_waves) if ref_max_waves > 0.0 else 0.0
        spills_total = rec.spills_s + rec.spills_v

        bottlenecks: List[str] = []
        if spills_total > 0:
            bottlenecks.append("spill_bound")
        vgpr_pressure_thresh = max(32, int(0.40 * float(eval_prof.max_regs_per_thread)))
        if (rec.waves_per_simd > 0.0 and wave_occ < occ_thresh) or (
            rec.vgprs >= vgpr_pressure_thresh and wave_occ < 0.75
        ):
            bottlenecks.append("occupancy_capped")
        if rec.lds_bytes > int(0.50 * float(eval_prof.max_shmem_bytes)):
            bottlenecks.append("lds_limited")
        if sol.bound_regime == "memory_bound" and bw_util < bw_thresh:
            bottlenecks.append("bw_underperforming")
        if sol.bound_regime == "compute_bound" and sol.sol_ratio < comp_thresh:
            bottlenecks.append("compute_underperforming")

        arb_regime = _arbitration_regime_for_record(rec)
        arb_winner = arbitration["regimes"][arb_regime]["winner"]
        if arb_winner == cpu_prof.name or arbitration["overall_winner"] == cpu_prof.name:
            bottlenecks.append("cpu_fallback_preferred")

        proposed_for_rec: List[str] = []
        pipe_lower = rec.pipeline.lower()
        has_gpu_perf_issue = any(
            b in bottlenecks
            for b in ("spill_bound", "occupancy_capped", "lds_limited", "bw_underperforming", "compute_underperforming")
        )
        has_decode_issue = has_gpu_perf_issue and rec.n_cols <= 8
        headroom = max(0.0, 100.0 - sol.sol_pct)

        if rec.quant == "q4_0" and has_gpu_perf_issue:
            _add_hypothesis_vote(
                votes,
                "GGML_VK_DISABLE_Q4_0_SB8=1",
                rec.pipeline,
                f"q4_0_{'+'.join(bottlenecks)}",
                80.0 + headroom + (25.0 if "occupancy_capped" in bottlenecks else 0.0),
                proposed_for_rec,
            )

        if rec.quant == "q6_k" and has_gpu_perf_issue:
            _add_hypothesis_vote(
                votes,
                "GGML_VK_DISABLE_Q6_K_SB8=1",
                rec.pipeline,
                f"q6_k_{'+'.join(bottlenecks)}",
                78.0 + headroom + (20.0 if "occupancy_capped" in bottlenecks else 0.0),
                proposed_for_rec,
            )

        if has_decode_issue and eval_prof.fp16_support:
            _add_hypothesis_vote(
                votes,
                "GGML_VK_DISABLE_F16_B_MMV=1",
                rec.pipeline,
                f"decode_f16_b_staging_{'+'.join(bottlenecks)}",
                55.0 + headroom + (15.0 if "spill_bound" in bottlenecks else 0.0),
                proposed_for_rec,
            )

        is_mmvq_pipe = ("mmvq" in pipe_lower) or ("mul_mat_vecq" in pipe_lower)
        if has_gpu_perf_issue and (is_mmvq_pipe or (eval_prof.int_dot_product and rec.n_cols <= 8)):
            _add_hypothesis_vote(
                votes,
                "GGML_VK_DISABLE_MMVQ=1",
                rec.pipeline,
                f"mmvq_{'+'.join(bottlenecks)}",
                62.0 + headroom + (15.0 if is_mmvq_pipe else 0.0),
                proposed_for_rec,
            )

        if (
            has_decode_issue
            and not is_mmvq_pipe
            and (eval_prof.int_dot_product or eval_prof.fp16_dot2)
        ):
            _add_hypothesis_vote(
                votes,
                "GGML_VK_FORCE_MMVQ=1",
                rec.pipeline,
                f"scalar_decode_try_mmvq_{'+'.join(bottlenecks)}",
                50.0 + headroom,
                proposed_for_rec,
            )

        if eval_prof.fp16_dot2 and has_gpu_perf_issue:
            _add_hypothesis_vote(
                votes,
                "GGML_VK_DISABLE_DOT2=1",
                rec.pipeline,
                f"fp16_dot2_{'+'.join(bottlenecks)}",
                45.0 + headroom,
                proposed_for_rec,
            )

        if "cpu_fallback_preferred" in bottlenecks:
            _add_hypothesis_vote(
                votes,
                "cpu_fallback",
                rec.pipeline,
                f"arbitration_{arb_regime}_prefers_{cpu_prof.name}",
                120.0 + headroom,
                proposed_for_rec,
            )

        findings.append(
            KernelFinding(
                pipeline=rec.pipeline,
                op=rec.op,
                regime=rec.regime,
                quant=rec.quant,
                n_cols=rec.n_cols,
                vgprs=rec.vgprs,
                sgprs=rec.sgprs,
                spills_total=spills_total,
                lds_bytes=rec.lds_bytes,
                waves_per_simd=rec.waves_per_simd,
                ref_max_waves=ref_max_waves,
                wave_occupancy_ratio=wave_occ,
                us_per_run=rec.us_per_run,
                achieved_bw_gbs=achieved_bw_gbs,
                bw_util_ratio=bw_util,
                bound_regime=sol.bound_regime,
                sol_pct=sol.sol_pct,
                headroom_pct=sol.headroom_pct,
                arbitration_winner=arb_winner,
                bottlenecks=tuple(bottlenecks),
                proposed_hypotheses=tuple(proposed_for_rec),
            )
        )

    ranked_hypotheses: List[TuningHypothesis] = []
    for hyp_id, info in sorted(
        votes.items(), key=lambda kv: (-float(kv[1]["priority"]), kv[0])
    ):
        spec = HYPOTHESIS_SPECS[hyp_id]
        ranked_hypotheses.append(
            TuningHypothesis(
                hypothesis_id=hyp_id,
                env_vars=dict(spec["env_vars"]),
                opt_in_override_env=str(spec["opt_in_override_env"]),
                target_file=str(spec["target_file"]),
                backend=str(spec["backend"]),
                priority_score=round(float(info["priority"]), 4),
                triggered_by_pipelines=tuple(info["pipelines"]),
                trigger_reasons=tuple(info["reasons"]),
                rationale=str(spec["description"]),
            )
        )

    gpu_island = None if gpu_prof.is_cpu else gpu_prof.name
    return ChipDiagnosis(
        profile_sha256=profile_sha,
        gpu_island=gpu_island,
        cpu_island=cpu_prof.name,
        device_name=probe.device_name,
        overall_arbitration_winner=str(arbitration["overall_winner"]),
        findings=tuple(findings),
        hypotheses=tuple(ranked_hypotheses),
    )


@dataclass(frozen=True)
class ABBARegimeSample:
    """Symmetric paired A1/B1/B2/A2 timing sample for a single (regime, op, n_cols, quant)."""

    regime: str
    op: str
    n_cols: int
    quant: str
    a1_us: Tuple[float, ...]
    b1_us: Tuple[float, ...]
    b2_us: Tuple[float, ...]
    a2_us: Tuple[float, ...]
    bytes_moved: float
    flops: float
    weight: float = 1.0
    baseline_vgprs: int = 0
    candidate_vgprs: int = 0
    baseline_spills: int = 0
    candidate_spills: int = 0
    baseline_waves: float = 0.0
    candidate_waves: float = 0.0

    def __post_init__(self) -> None:
        _strict_str(self.regime, "ABBARegimeSample.regime")
        op_s = _strict_str(self.op, "ABBARegimeSample.op")
        if op_s not in ALLOWED_OPS:
            raise ValueError(f"ABBARegimeSample.op must be in {sorted(ALLOWED_OPS)}, got {op_s!r}")
        _strict_int(self.n_cols, "ABBARegimeSample.n_cols", min_value=1)
        object.__setattr__(
            self, "quant", _strict_str(self.quant, "ABBARegimeSample.quant").strip().lower()
        )
        a1 = _normalize_float_tuple(self.a1_us, "ABBARegimeSample.a1_us", min_len=1)
        b1 = _normalize_float_tuple(self.b1_us, "ABBARegimeSample.b1_us", min_len=1)
        b2 = _normalize_float_tuple(self.b2_us, "ABBARegimeSample.b2_us", min_len=1)
        a2 = _normalize_float_tuple(self.a2_us, "ABBARegimeSample.a2_us", min_len=1)
        if not (len(a1) == len(b1) == len(b2) == len(a2)):
            raise ValueError(
                f"ABBA series lengths must match for {self.regime}: "
                f"a1={len(a1)}, b1={len(b1)}, b2={len(b2)}, a2={len(a2)}"
            )
        object.__setattr__(self, "a1_us", a1)
        object.__setattr__(self, "b1_us", b1)
        object.__setattr__(self, "b2_us", b2)
        object.__setattr__(self, "a2_us", a2)

        b_moved = _strict_non_bool_float(
            self.bytes_moved, "ABBARegimeSample.bytes_moved", min_value=0.0
        )
        n_flops = _strict_non_bool_float(self.flops, "ABBARegimeSample.flops", min_value=0.0)
        if b_moved == 0.0 and n_flops == 0.0:
            raise ValueError("ABBARegimeSample requires bytes_moved > 0 or flops > 0")
        object.__setattr__(self, "bytes_moved", b_moved)
        object.__setattr__(self, "flops", n_flops)
        object.__setattr__(
            self, "weight", _strict_non_bool_float(self.weight, "ABBARegimeSample.weight", exclusive_min=0.0)
        )
        _strict_int(self.baseline_vgprs, "ABBARegimeSample.baseline_vgprs", min_value=0)
        _strict_int(self.candidate_vgprs, "ABBARegimeSample.candidate_vgprs", min_value=0)
        _strict_int(self.baseline_spills, "ABBARegimeSample.baseline_spills", min_value=0)
        _strict_int(self.candidate_spills, "ABBARegimeSample.candidate_spills", min_value=0)
        object.__setattr__(
            self,
            "baseline_waves",
            _strict_non_bool_float(self.baseline_waves, "ABBARegimeSample.baseline_waves", min_value=0.0),
        )
        object.__setattr__(
            self,
            "candidate_waves",
            _strict_non_bool_float(self.candidate_waves, "ABBARegimeSample.candidate_waves", min_value=0.0),
        )


@dataclass(frozen=True)
class ABBACandidateSweep:
    """Candidate env/dispatch sweep paired with correctness counts and ABBA samples."""

    candidate_id: str
    hypothesis_id: str
    env_vars: Dict[str, str]
    quant: str
    samples: Tuple[ABBARegimeSample, ...]
    correctness_passed: int
    correctness_total: int
    target_island: Optional[str] = None
    max_allowed_spills: int = 0
    compiler_ok: bool = True
    cert_status: str = "proved"
    event_status: str = "proved"
    candidate_spv_bytes: Optional[bytes] = None
    kernel_op: Optional[str] = None

    def __post_init__(self) -> None:
        _strict_str(self.candidate_id, "ABBACandidateSweep.candidate_id")
        _strict_str(self.hypothesis_id, "ABBACandidateSweep.hypothesis_id")
        object.__setattr__(
            self, "env_vars", _strict_env_map(self.env_vars, "ABBACandidateSweep.env_vars")
        )
        object.__setattr__(
            self, "quant", _strict_str(self.quant, "ABBACandidateSweep.quant").strip().lower()
        )
        if isinstance(self.samples, (str, bytes, bytearray)) or not isinstance(self.samples, Sequence):
            raise ValueError("ABBACandidateSweep.samples must be a sequence")
        if len(self.samples) == 0:
            raise ValueError("ABBACandidateSweep.samples must be non-empty")
        seen_keys: set[Tuple[str, str, int, str]] = set()
        validated_samples: List[ABBARegimeSample] = []
        for idx, smp in enumerate(self.samples):
            if not isinstance(smp, ABBARegimeSample):
                raise ValueError(
                    f"ABBACandidateSweep.samples[{idx}] must be ABBARegimeSample, got {type(smp).__name__}"
                )
            key = (smp.regime, smp.op, smp.n_cols, smp.quant)
            if key in seen_keys:
                raise ValueError(f"Duplicate ABBA regime key {key!r} in candidate {self.candidate_id!r}")
            seen_keys.add(key)
            validated_samples.append(smp)
        object.__setattr__(self, "samples", tuple(validated_samples))
        _strict_int(self.correctness_passed, "ABBACandidateSweep.correctness_passed", min_value=0)
        _strict_int(self.correctness_total, "ABBACandidateSweep.correctness_total", min_value=0)
        if self.target_island is not None:
            _strict_str(self.target_island, "ABBACandidateSweep.target_island")
        _strict_int(self.max_allowed_spills, "ABBACandidateSweep.max_allowed_spills", min_value=0)
        _strict_bool(self.compiler_ok, "ABBACandidateSweep.compiler_ok")


@dataclass(frozen=True)
class ABBARegimeResult:
    """Evaluated statistical and SOL comparison for one symmetric ABBA regime."""

    regime: str
    op: str
    n_cols: int
    quant: str
    weight: float
    pair_count: int
    baseline_mean_us: float
    candidate_mean_us: float
    speedup_ratio: float
    delta_pct: float
    drift_ratio: float
    baseline_sol: SOLScore
    candidate_sol: SOLScore
    baseline_vgprs: int
    candidate_vgprs: int
    baseline_spills: int
    candidate_spills: int
    baseline_waves: float
    candidate_waves: float
    passed_veto: bool
    veto_reason: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "regime": self.regime,
            "op": self.op,
            "n_cols": self.n_cols,
            "quant": self.quant,
            "weight": float(self.weight),
            "pair_count": self.pair_count,
            "baseline_mean_us": float(self.baseline_mean_us),
            "candidate_mean_us": float(self.candidate_mean_us),
            "speedup_ratio": float(self.speedup_ratio),
            "delta_pct": float(self.delta_pct),
            "drift_ratio": float(self.drift_ratio),
            "baseline_sol": self.baseline_sol.to_dict(),
            "candidate_sol": self.candidate_sol.to_dict(),
            "baseline_vgprs": self.baseline_vgprs,
            "candidate_vgprs": self.candidate_vgprs,
            "baseline_spills": self.baseline_spills,
            "candidate_spills": self.candidate_spills,
            "baseline_waves": float(self.baseline_waves),
            "candidate_waves": float(self.candidate_waves),
            "passed_veto": self.passed_veto,
            "veto_reason": self.veto_reason,
        }
        _assert_all_finite_json(out, "ABBARegimeResult")
        return out


@dataclass(frozen=True)
class ABBAEvaluationResult:
    """Complete fail-closed ABBA evaluation verdict for one candidate sweep."""

    candidate_id: str
    hypothesis_id: str
    quant: str
    target_island: str
    env_vars: Dict[str, str]
    passed: bool
    rejection_reasons: Tuple[str, ...]
    correctness_passed: int
    correctness_total: int
    max_candidate_spills: int
    max_allowed_spills: int
    weighted_geomean_speedup: float
    weighted_baseline_sol_pct: float
    weighted_candidate_sol_pct: float
    min_regime_speedup: float
    max_drift_ratio: float
    regime_results: Tuple[ABBARegimeResult, ...]

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "candidate_id": self.candidate_id,
            "hypothesis_id": self.hypothesis_id,
            "quant": self.quant,
            "target_island": self.target_island,
            "env_vars": dict(self.env_vars),
            "passed": self.passed,
            "rejection_reasons": list(self.rejection_reasons),
            "correctness_passed": self.correctness_passed,
            "correctness_total": self.correctness_total,
            "max_candidate_spills": self.max_candidate_spills,
            "max_allowed_spills": self.max_allowed_spills,
            "weighted_geomean_speedup": float(self.weighted_geomean_speedup),
            "weighted_baseline_sol_pct": float(self.weighted_baseline_sol_pct),
            "weighted_candidate_sol_pct": float(self.weighted_candidate_sol_pct),
            "min_regime_speedup": float(self.min_regime_speedup),
            "max_drift_ratio": float(self.max_drift_ratio),
            "regime_results": [r.to_dict() for r in self.regime_results],
        }
        _assert_all_finite_json(out, "ABBAEvaluationResult")
        return out


def evaluate_abba_sweep(
    sweep: ABBACandidateSweep,
    profile: DeviceProfile,
    *,
    per_regime_veto_floor: float = 0.90,
    min_geomean_uplift: float = 1.02,
    max_drift_ratio: float = 0.25,
) -> ABBAEvaluationResult:
    """
    Evaluate paired A1/B1/B2/A2 timings against SOL rooflines and fail-closed gates.

    Enforces:
      - compiler_ok == True and full correctness pass (passed == total > 0)
      - zero spill regression above max_allowed_spills
      - thermal/order drift bounded by max_drift_ratio
      - no regime below per_regime_veto_floor
      - weighted geometric mean speedup >= min_geomean_uplift
    """
    if not isinstance(sweep, ABBACandidateSweep):
        raise ValueError(f"sweep must be ABBACandidateSweep, got {type(sweep).__name__}")
    if not isinstance(profile, DeviceProfile):
        raise ValueError(f"profile must be DeviceProfile, got {type(profile).__name__}")

    veto_floor = _strict_non_bool_float(
        per_regime_veto_floor, "per_regime_veto_floor", exclusive_min=0.0, max_value=1.0
    )
    uplift_floor = _strict_non_bool_float(
        min_geomean_uplift, "min_geomean_uplift", exclusive_min=0.0
    )
    drift_cap = _strict_non_bool_float(max_drift_ratio, "max_drift_ratio", min_value=0.0)

    reasons: List[str] = []
    if sweep.compiler_ok is not True:
        reasons.append("compiler_failed")
    if sweep.correctness_total <= 0 or sweep.correctness_passed != sweep.correctness_total:
        reasons.append(
            f"correctness_failed:{sweep.correctness_passed}/{sweep.correctness_total}"
        )

    regime_results: List[ABBARegimeResult] = []
    speedups: List[float] = []
    base_sols: List[float] = []
    cand_sols: List[float] = []
    weights: List[float] = []
    max_cand_spills = 0
    observed_max_drift = 0.0
    min_speedup: Optional[float] = None

    for smp in sweep.samples:
        n_pairs = len(smp.a1_us)
        a_pairs = [0.5 * (smp.a1_us[idx] + smp.a2_us[idx]) for idx in range(n_pairs)]
        b_pairs = [0.5 * (smp.b1_us[idx] + smp.b2_us[idx]) for idx in range(n_pairs)]
        base_mean = sum(a_pairs) / float(n_pairs)
        cand_mean = sum(b_pairs) / float(n_pairs)
        a1_mean = sum(smp.a1_us) / float(n_pairs)
        a2_mean = sum(smp.a2_us) / float(n_pairs)

        speedup = base_mean / cand_mean
        delta_pct = (speedup - 1.0) * 100.0
        drift = abs(a2_mean - a1_mean) / base_mean

        if not (math.isfinite(speedup) and math.isfinite(drift)):
            raise ValueError(f"Non-finite ABBA statistic computed in regime {smp.regime!r}")

        b_sol = compute_sol_score(base_mean, smp.bytes_moved, smp.flops, profile)
        c_sol = compute_sol_score(cand_mean, smp.bytes_moved, smp.flops, profile)

        veto_reasons_for_regime: List[str] = []
        if smp.candidate_spills > sweep.max_allowed_spills:
            msg = f"spills_exceeded:{smp.regime}:{smp.candidate_spills}>{sweep.max_allowed_spills}"
            reasons.append(msg)
            veto_reasons_for_regime.append(msg)
        if drift > drift_cap:
            msg = f"thermal_drift_exceeded:{smp.regime}:{drift:.4f}>{drift_cap:.4f}"
            reasons.append(msg)
            veto_reasons_for_regime.append(msg)
        if speedup < veto_floor:
            msg = f"regime_veto_regression:{smp.regime}:{speedup:.4f}<{veto_floor:.4f}"
            reasons.append(msg)
            veto_reasons_for_regime.append(msg)

        if smp.candidate_spills > max_cand_spills:
            max_cand_spills = smp.candidate_spills
        if drift > observed_max_drift:
            observed_max_drift = drift
        if min_speedup is None or speedup < min_speedup:
            min_speedup = speedup

        speedups.append(speedup)
        base_sols.append(b_sol.sol_pct)
        cand_sols.append(c_sol.sol_pct)
        weights.append(smp.weight)

        regime_results.append(
            ABBARegimeResult(
                regime=smp.regime,
                op=smp.op,
                n_cols=smp.n_cols,
                quant=smp.quant,
                weight=smp.weight,
                pair_count=n_pairs,
                baseline_mean_us=base_mean,
                candidate_mean_us=cand_mean,
                speedup_ratio=speedup,
                delta_pct=delta_pct,
                drift_ratio=drift,
                baseline_sol=b_sol,
                candidate_sol=c_sol,
                baseline_vgprs=smp.baseline_vgprs,
                candidate_vgprs=smp.candidate_vgprs,
                baseline_spills=smp.baseline_spills,
                candidate_spills=smp.candidate_spills,
                baseline_waves=smp.baseline_waves,
                candidate_waves=smp.candidate_waves,
                passed_veto=len(veto_reasons_for_regime) == 0,
                veto_reason=";".join(veto_reasons_for_regime) if veto_reasons_for_regime else None,
            )
        )

    geomean_speedup = _geomean(speedups, weights)
    geomean_base_sol = _geomean(base_sols, weights)
    geomean_cand_sol = _geomean(cand_sols, weights)
    if geomean_speedup < uplift_floor:
        reasons.append(
            f"insufficient_geomean_uplift:{geomean_speedup:.4f}<{uplift_floor:.4f}"
        )

    resolved_island = sweep.target_island if sweep.target_island is not None else profile.name
    return ABBAEvaluationResult(
        candidate_id=sweep.candidate_id,
        hypothesis_id=sweep.hypothesis_id,
        quant=sweep.quant,
        target_island=resolved_island,
        env_vars=dict(sweep.env_vars),
        passed=len(reasons) == 0,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
        correctness_passed=sweep.correctness_passed,
        correctness_total=sweep.correctness_total,
        max_candidate_spills=max_cand_spills,
        max_allowed_spills=sweep.max_allowed_spills,
        weighted_geomean_speedup=geomean_speedup,
        weighted_baseline_sol_pct=geomean_base_sol,
        weighted_candidate_sol_pct=geomean_cand_sol,
        min_regime_speedup=0.0 if min_speedup is None else min_speedup,
        max_drift_ratio=observed_max_drift,
        regime_results=tuple(regime_results),
    )


@dataclass(frozen=True)
class GateRecommendation:
    """Actionable ggml-vulkan.cpp or CPU-fallback dispatch gate recommendation."""

    candidate_id: str
    hypothesis_id: str
    target_island: str
    quant: str
    target_file: str
    env_vars: Dict[str, str]
    opt_in_override_env: str
    weighted_geomean_speedup: float
    min_regime_speedup: float
    baseline_sol_pct: float
    candidate_sol_pct: float
    vgpr_delta: int
    wave_delta: float
    capability_predicate: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "candidate_id": self.candidate_id,
            "hypothesis_id": self.hypothesis_id,
            "target_island": self.target_island,
            "quant": self.quant,
            "target_file": self.target_file,
            "env_vars": dict(self.env_vars),
            "opt_in_override_env": self.opt_in_override_env,
            "weighted_geomean_speedup": float(self.weighted_geomean_speedup),
            "min_regime_speedup": float(self.min_regime_speedup),
            "baseline_sol_pct": float(self.baseline_sol_pct),
            "candidate_sol_pct": float(self.candidate_sol_pct),
            "vgpr_delta": self.vgpr_delta,
            "wave_delta": float(self.wave_delta),
            "capability_predicate": dict(self.capability_predicate),
        }
        _assert_all_finite_json(out, "GateRecommendation")
        return out


def _expected_override_and_target(
    hypothesis_id: str, env_vars: Mapping[str, str]
) -> Tuple[str, str]:
    spec = HYPOTHESIS_SPECS.get(hypothesis_id)
    if spec is not None:
        return str(spec["opt_in_override_env"]), str(spec["target_file"])
    if env_vars.get("SANDRUNE_BACKEND") == "cpu_fallback":
        return "SANDRUNE_FORCE_GPU=1", "tools/sandrune/sandrune"
    first_key = sorted(env_vars.keys())[0]
    if "_DISABLE_" in first_key:
        override = first_key.replace("_DISABLE_", "_FORCE_", 1) + "=1"
    elif "_FORCE_" in first_key:
        override = first_key.replace("_FORCE_", "_DISABLE_", 1) + "=1"
    else:
        override = f"SANDRUNE_OVERRIDE_{first_key}=0"
    return override, "ggml/src/ggml-vulkan/ggml-vulkan.cpp"


def _build_capability_predicate(
    gpu_prof: DeviceProfile,
    probe: RawProbeData,
    cpu_prof: DeviceProfile,
    target_island: str,
) -> Dict[str, Any]:
    if target_island == cpu_prof.name:
        cpp_expr = (
            f"backend == CPU && cpu_isa == {probe.cpu_isa} && "
            f"gpu_peak_bw_gbs <= {probe.peak_bw_gbs:.2f}"
        )
        return {
            "backend": "cpu",
            "cpu_isa": probe.cpu_isa,
            "cpu_cores": probe.cpu_cores,
            "cpu_peak_bw_gbs": float(probe.cpu_peak_bw_gbs),
            "gpu_vendor_id": f"0x{probe.vulkan_vendor_id:04x}",
            "gpu_peak_bw_gbs": float(probe.peak_bw_gbs),
            "cpp_guard_expr": cpp_expr,
        }

    cpp_expr = (
        f"device->vendor_id == 0x{gpu_prof.vulkan_vendor_id:04x} && "
        f"device->subgroup_size == {gpu_prof.warp_size} && "
        f"device->fp16_dot2 == {str(gpu_prof.fp16_dot2).lower()} && "
        f"device->coopmat == {str(gpu_prof.coopmat_support).lower()} && "
        f"device->int_dot == {str(gpu_prof.int_dot_product).lower()}"
    )
    return {
        "backend": "vulkan",
        "vulkan_vendor_id": f"0x{gpu_prof.vulkan_vendor_id:04x}",
        "driver_name": probe.driver_name,
        "warp_size": gpu_prof.warp_size,
        "coopmat_support": gpu_prof.coopmat_support,
        "fp16_dot2": gpu_prof.fp16_dot2,
        "int_dot_product": gpu_prof.int_dot_product,
        "max_warps_per_sm": gpu_prof.max_warps_per_sm,
        "peak_bw_gbs": float(gpu_prof.peak_bw_gbs),
        "cpp_guard_expr": cpp_expr,
    }


def _resolve_sweep_island(
    sweep: ABBACandidateSweep,
    gpu_prof: DeviceProfile,
    cpu_prof: DeviceProfile,
) -> Tuple[str, DeviceProfile]:
    authorized: Dict[str, DeviceProfile] = {cpu_prof.name: cpu_prof}
    if not gpu_prof.is_cpu:
        authorized[gpu_prof.name] = gpu_prof

    if sweep.target_island is not None:
        if sweep.target_island not in authorized:
            raise ValueError(
                f"Unauthorized target_island {sweep.target_island!r} for candidate {sweep.candidate_id!r}; "
                f"expected one of {sorted(authorized)}"
            )
        return sweep.target_island, authorized[sweep.target_island]

    is_cpu_fallback = (
        sweep.hypothesis_id == "cpu_fallback"
        or sweep.env_vars.get("SANDRUNE_BACKEND") == "cpu_fallback"
    )
    if is_cpu_fallback or gpu_prof.is_cpu:
        return cpu_prof.name, cpu_prof
    return gpu_prof.name, gpu_prof


def run_unseen_chip_autotune(
    sealed_profile: Mapping[str, Any],
    prof_records: Union[str, Sequence[Union[ProfRecord, Mapping[str, Any]]]],
    candidate_sweeps: Sequence[ABBACandidateSweep],
    *,
    per_regime_veto_floor: float = 0.90,
    min_geomean_uplift: float = 1.02,
    max_drift_ratio: float = 0.25,
    capacity_per_island: int = 5,
    seed: int = 20261214,
) -> Tuple[Dict[str, Any], BootstrapIslandEvolutionDB]:
    """
    Execute the complete closed-loop unseen-chip autotuning workflow:
      1. Fail-closed verification of sealed_profile (`sandrunes.device_profile.v1`).
      2. Hardware-agnostic bottleneck diagnosis (`diagnose_unseen_chip`).
      3. Symmetric ABBA evaluation across all candidate sweeps.
      4. Isolated island evolution DB admission (`BootstrapIslandEvolutionDB`).
      5. Actionable gate synthesis + SHA-256 sealed `sandrunes.autotune_receipt.v1`.
    """
    cap = _strict_int(capacity_per_island, "capacity_per_island", min_value=1)
    seed_i = _strict_int(seed, "seed")
    veto_floor = _strict_non_bool_float(
        per_regime_veto_floor, "per_regime_veto_floor", exclusive_min=0.0, max_value=1.0
    )
    uplift_floor = _strict_non_bool_float(
        min_geomean_uplift, "min_geomean_uplift", exclusive_min=0.0
    )
    drift_cap = _strict_non_bool_float(max_drift_ratio, "max_drift_ratio", min_value=0.0)

    if isinstance(candidate_sweeps, (str, bytes, bytearray)) or not isinstance(
        candidate_sweeps, Sequence
    ):
        raise ValueError("candidate_sweeps must be a non-empty sequence of ABBACandidateSweep")
    if len(candidate_sweeps) == 0:
        raise ValueError("candidate_sweeps must contain at least 1 ABBACandidateSweep")

    gpu_prof, cpu_prof, probe, _arb = verify_sealed_profile(sealed_profile)
    profile_sha = _strict_str(sealed_profile["profile_sha256"], "profile_sha256")
    diagnosis = diagnose_unseen_chip(sealed_profile, prof_records)
    db = build_bootstrap_evolution_db(
        sealed_profile, capacity_per_island=cap, seed=seed_i
    )

    seen_cids: set[str] = set()
    evaluations: List[ABBAEvaluationResult] = []
    eval_by_cid: Dict[str, ABBAEvaluationResult] = {}
    admitted_ids: List[str] = []
    rejected_ids: List[str] = []

    for idx, raw_sweep in enumerate(candidate_sweeps):
        if not isinstance(raw_sweep, ABBACandidateSweep):
            raise ValueError(
                f"candidate_sweeps[{idx}] must be ABBACandidateSweep, got {type(raw_sweep).__name__}"
            )
        if raw_sweep.candidate_id in seen_cids:
            raise ValueError(f"Duplicate candidate_id {raw_sweep.candidate_id!r}")
        seen_cids.add(raw_sweep.candidate_id)

        target_island, target_profile = _resolve_sweep_island(raw_sweep, gpu_prof, cpu_prof)
        bound_sweep = ABBACandidateSweep(
            candidate_id=raw_sweep.candidate_id,
            hypothesis_id=raw_sweep.hypothesis_id,
            env_vars=raw_sweep.env_vars,
            quant=raw_sweep.quant,
            samples=raw_sweep.samples,
            correctness_passed=raw_sweep.correctness_passed,
            correctness_total=raw_sweep.correctness_total,
            target_island=target_island,
            max_allowed_spills=raw_sweep.max_allowed_spills,
            compiler_ok=raw_sweep.compiler_ok,
            cert_status=raw_sweep.cert_status,
            event_status=raw_sweep.event_status,
            candidate_spv_bytes=raw_sweep.candidate_spv_bytes,
            kernel_op=raw_sweep.kernel_op,
        )
        ev = evaluate_abba_sweep(
            bound_sweep,
            target_profile,
            per_regime_veto_floor=veto_floor,
            min_geomean_uplift=uplift_floor,
            max_drift_ratio=drift_cap,
        )
        spv_rej: List[str] = []
        eff_cert_status = str(bound_sweep.cert_status)
        eff_event_status = str(bound_sweep.event_status)
        eff_op = bound_sweep.kernel_op
        if eff_op is None and bound_sweep.samples:
            smp_op = str(bound_sweep.samples[0].op).strip().lower()
            if smp_op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq", "mul_mat_vecq", "mul_mat_vec_fp"):
                eff_op = smp_op
        if bound_sweep.candidate_spv_bytes is None or len(bound_sweep.candidate_spv_bytes) == 0:
            eff_cert_status = "unresolved"
            eff_event_status = "unresolved"
            spv_rej.append("missing_candidate_spv_bytes")
        else:
            spv_ok, spv_reasons = validate_matmul_spirv_semantics(
                bound_sweep.candidate_spv_bytes,
                op=eff_op,
            )
            if not spv_ok:
                eff_cert_status = "unresolved"
                eff_event_status = "unresolved"
                spv_rej.extend(f"spv_semantic_failed:{r}" for r in spv_reasons)
        if eff_cert_status != "proved":
            spv_rej.append(f"cert_status_not_proved:{eff_cert_status}")
        if eff_event_status != "proved":
            spv_rej.append(f"event_status_not_proved:{eff_event_status}")
        if spv_rej:
            ev = replace(
                ev,
                passed=False,
                rejection_reasons=tuple(dict.fromkeys(list(ev.rejection_reasons) + spv_rej)),
            )
        evaluations.append(ev)
        eval_by_cid[ev.candidate_id] = ev

        shape_regime = f"autotune_{ev.quant}"
        if ev.passed:
            numerical_ok = bool(ev.correctness_total > 0 and ev.correctness_passed == ev.correctness_total)
            non_reg_ok = bool(ev.min_regime_speedup >= veto_floor)
            cand = sandrune_evolve.Candidate(
                candidate_id=ev.candidate_id,
                island=target_island,
                shape_regime=shape_regime,
                kernel_family=f"dispatch_toggle_{ev.hypothesis_id}",
                metrics={
                    "island_score": float(ev.weighted_candidate_sol_pct),
                    "aggregate_score": float(ev.weighted_candidate_sol_pct),
                    "geomean_speedup": float(ev.weighted_geomean_speedup),
                    "min_regime_speedup": float(ev.min_regime_speedup),
                    "baseline_sol_pct": float(ev.weighted_baseline_sol_pct),
                },
                cert_status=eff_cert_status,
                event_status=eff_event_status,
                compiler_ok=bool(bound_sweep.compiler_ok),
                numerical_pass=numerical_ok,
                spills=int(ev.max_candidate_spills),
                max_allowed_spills=int(ev.max_allowed_spills),
                non_regression_pass=non_reg_ok,
                lineage={
                    "source": "auto_tune",
                    "profile_sha256": profile_sha,
                    "hypothesis_id": ev.hypothesis_id,
                    "env_vars": dict(ev.env_vars),
                },
                diagnostics={
                    "profile_name": target_profile.name,
                    "correctness_passed": ev.correctness_passed,
                    "correctness_total": ev.correctness_total,
                    "max_drift_ratio": float(ev.max_drift_ratio),
                },
            )
            dec = db.add(cand)
            if not dec.eligible:
                raise RuntimeError(
                    f"internal gate mismatch admitting passed sweep {ev.candidate_id!r}: {dec.reasons}"
                )
            admitted_ids.append(ev.candidate_id)
        else:
            db._step += 1
            db.rejected_log.append(
                sandrune_evolve.GateDecision(
                    candidate_id=ev.candidate_id,
                    island=target_island,
                    shape_regime=shape_regime,
                    eligible=False,
                    reasons=ev.rejection_reasons,
                )
            )
            rejected_ids.append(ev.candidate_id)

    recommendations: List[GateRecommendation] = []
    for (_isl, _shape), winner in sorted(db.slice_winners.items()):
        ev = eval_by_cid.get(winner.candidate_id)
        if ev is None:
            continue
        override_env, target_file = _expected_override_and_target(ev.hypothesis_id, ev.env_vars)
        primary_reg = ev.regime_results[0]
        vgpr_delta = primary_reg.candidate_vgprs - primary_reg.baseline_vgprs
        wave_delta = primary_reg.candidate_waves - primary_reg.baseline_waves
        predicate = _build_capability_predicate(gpu_prof, probe, cpu_prof, winner.island)
        recommendations.append(
            GateRecommendation(
                candidate_id=ev.candidate_id,
                hypothesis_id=ev.hypothesis_id,
                target_island=winner.island,
                quant=ev.quant,
                target_file=target_file,
                env_vars=dict(ev.env_vars),
                opt_in_override_env=override_env,
                weighted_geomean_speedup=ev.weighted_geomean_speedup,
                min_regime_speedup=ev.min_regime_speedup,
                baseline_sol_pct=ev.weighted_baseline_sol_pct,
                candidate_sol_pct=ev.weighted_candidate_sol_pct,
                vgpr_delta=vgpr_delta,
                wave_delta=wave_delta,
                capability_predicate=predicate,
            )
        )

    db_dict = db.to_dict()
    # Ensure reconstructed round-trip succeeds before sealing receipt.
    BootstrapIslandEvolutionDB.from_dict(db_dict)
    db_sha = _canonical_sha256(db_dict)

    body: Dict[str, Any] = {
        "receipt_version": AUTOTUNE_RECEIPT_VERSION,
        "profile_sha256": profile_sha,
        "gpu_island": None if gpu_prof.is_cpu else gpu_prof.name,
        "cpu_island": cpu_prof.name,
        "target_device_name": probe.device_name,
        "policy": {
            "per_regime_veto_floor": float(veto_floor),
            "min_geomean_uplift": float(uplift_floor),
            "max_drift_ratio": float(drift_cap),
            "capacity_per_island": cap,
            "seed": seed_i,
        },
        "diagnosis": diagnosis.to_dict(),
        "evaluations": [ev.to_dict() for ev in evaluations],
        "admitted_candidate_ids": admitted_ids,
        "rejected_candidate_ids": rejected_ids,
        "recommendations": [rec.to_dict() for rec in recommendations],
        "evolution_db_sha256": db_sha,
    }
    _assert_all_finite_json(body, "autotune_receipt")
    receipt = dict(body)
    receipt["receipt_sha256"] = _canonical_sha256(body)
    verify_autotune_receipt(receipt, sealed_profile=sealed_profile, evolution_db=db)
    return receipt, db


def verify_autotune_receipt(
    receipt: Any,
    *,
    sealed_profile: Optional[Mapping[str, Any]] = None,
    evolution_db: Optional[BootstrapIslandEvolutionDB] = None,
) -> Dict[str, Any]:
    """
    Fail-closed verification of a sandrunes.autotune_receipt.v1 artifact.

    Rejects tampered fields, SHA-256 mismatch, NaN/Inf, bool coercion, any
    rejected/failing candidate listed as admitted, or mismatch with a sealed
    profile / evolution DB.
    """
    obj = _strict_dict(receipt, "autotune_receipt")
    _assert_all_finite_json(obj, "autotune_receipt")

    req_keys = {
        "receipt_version",
        "profile_sha256",
        "gpu_island",
        "cpu_island",
        "target_device_name",
        "policy",
        "diagnosis",
        "evaluations",
        "admitted_candidate_ids",
        "rejected_candidate_ids",
        "recommendations",
        "evolution_db_sha256",
        "receipt_sha256",
    }
    missing = sorted(req_keys - set(obj.keys()))
    extra = sorted(set(obj.keys()) - req_keys)
    if missing:
        raise ValueError(f"autotune_receipt missing keys: {missing}")
    if extra:
        raise ValueError(f"autotune_receipt unexpected keys: {extra}")

    ver = _strict_str(obj["receipt_version"], "receipt_version")
    if ver != AUTOTUNE_RECEIPT_VERSION:
        raise ValueError(
            f"Unsupported receipt_version {ver!r}; expected {AUTOTUNE_RECEIPT_VERSION!r}"
        )

    prof_sha = _strict_str(obj["profile_sha256"], "profile_sha256")
    if not _is_valid_sha256_hex(prof_sha):
        raise ValueError("profile_sha256 must be 64 lowercase hex characters")
    db_sha = _strict_str(obj["evolution_db_sha256"], "evolution_db_sha256")
    if not _is_valid_sha256_hex(db_sha):
        raise ValueError("evolution_db_sha256 must be 64 lowercase hex characters")
    rec_sha = _strict_str(obj["receipt_sha256"], "receipt_sha256")
    if not _is_valid_sha256_hex(rec_sha):
        raise ValueError("receipt_sha256 must be 64 lowercase hex characters")

    body = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    expected_sha = _canonical_sha256(body)
    if rec_sha != expected_sha:
        raise ValueError(f"receipt_sha256 mismatch: got {rec_sha}, expected {expected_sha}")

    gpu_island_raw = obj["gpu_island"]
    gpu_island = None if gpu_island_raw is None else _strict_str(gpu_island_raw, "gpu_island")
    cpu_island = _strict_str(obj["cpu_island"], "cpu_island")
    _strict_str(obj["target_device_name"], "target_device_name")
    auth_islands = {cpu_island} | ({gpu_island} if gpu_island is not None else set())

    pol = _strict_dict(obj["policy"], "policy")
    if set(pol.keys()) != {
        "per_regime_veto_floor",
        "min_geomean_uplift",
        "max_drift_ratio",
        "capacity_per_island",
        "seed",
    }:
        raise ValueError(f"policy keys mismatch: {sorted(pol.keys())}")
    veto_floor = _strict_float_only(pol["per_regime_veto_floor"], "policy.per_regime_veto_floor")
    uplift_floor = _strict_float_only(pol["min_geomean_uplift"], "policy.min_geomean_uplift")
    drift_cap = _strict_float_only(pol["max_drift_ratio"], "policy.max_drift_ratio")
    _strict_int(pol["capacity_per_island"], "policy.capacity_per_island", min_value=1)
    _strict_int(pol["seed"], "policy.seed")

    diag = _strict_dict(obj["diagnosis"], "diagnosis")
    if diag.get("profile_sha256") != prof_sha:
        raise ValueError("diagnosis.profile_sha256 mismatch with receipt profile_sha256")

    raw_evals = obj["evaluations"]
    if type(raw_evals) is not list or not raw_evals:
        raise ValueError("evaluations must be a non-empty list")
    eval_map: Dict[str, Dict[str, Any]] = {}
    for idx, ev_raw in enumerate(raw_evals):
        ev = _strict_dict(ev_raw, f"evaluations[{idx}]")
        cid = _strict_str(ev.get("candidate_id"), f"evaluations[{idx}].candidate_id")
        if cid in eval_map:
            raise ValueError(f"Duplicate candidate_id {cid!r} in evaluations")
        ev_isl = _strict_str(ev.get("target_island"), f"evaluations[{idx}].target_island")
        if ev_isl not in auth_islands:
            raise ValueError(f"Evaluation {cid!r} target_island {ev_isl!r} unauthorized")
        passed = _strict_bool(ev.get("passed"), f"evaluations[{idx}].passed")
        rej_reasons = ev.get("rejection_reasons")
        if type(rej_reasons) is not list:
            raise ValueError(f"evaluations[{idx}].rejection_reasons must be a list")
        if passed and rej_reasons:
            raise ValueError(f"Passed evaluation {cid!r} must have empty rejection_reasons")
        if not passed and not rej_reasons:
            raise ValueError(f"Failed evaluation {cid!r} must include non-empty rejection_reasons")
        c_pass = _strict_int(ev.get("correctness_passed"), f"evaluations[{idx}].correctness_passed", min_value=0)
        c_tot = _strict_int(ev.get("correctness_total"), f"evaluations[{idx}].correctness_total", min_value=0)
        sp_max = _strict_int(ev.get("max_candidate_spills"), f"evaluations[{idx}].max_candidate_spills", min_value=0)
        sp_allow = _strict_int(ev.get("max_allowed_spills"), f"evaluations[{idx}].max_allowed_spills", min_value=0)
        gmean = _strict_float_only(ev.get("weighted_geomean_speedup"), f"evaluations[{idx}].weighted_geomean_speedup")
        min_sp = _strict_float_only(ev.get("min_regime_speedup"), f"evaluations[{idx}].min_regime_speedup")
        drift_val = _strict_float_only(ev.get("max_drift_ratio"), f"evaluations[{idx}].max_drift_ratio")
        should_pass = (
            c_tot > 0
            and c_pass == c_tot
            and sp_max <= sp_allow
            and drift_val <= drift_cap
            and min_sp >= veto_floor
            and gmean >= uplift_floor
        )
        if passed and not should_pass:
            raise ValueError(f"Inconsistent passed=True evaluation for failing candidate {cid!r}")
        eval_map[cid] = ev

    raw_adm = obj["admitted_candidate_ids"]
    raw_rej = obj["rejected_candidate_ids"]
    if type(raw_adm) is not list or type(raw_rej) is not list:
        raise ValueError("admitted_candidate_ids and rejected_candidate_ids must be lists")
    adm_set = set(_strict_str(x, "admitted_candidate_ids[]") for x in raw_adm)
    rej_set = set(_strict_str(x, "rejected_candidate_ids[]") for x in raw_rej)
    if len(adm_set) != len(raw_adm) or len(rej_set) != len(raw_rej):
        raise ValueError("Duplicate candidate_id in admitted/rejected lists")
    if adm_set & rej_set:
        raise ValueError(f"Candidate present in both admitted and rejected: {sorted(adm_set & rej_set)}")
    if (adm_set | rej_set) != set(eval_map.keys()):
        raise ValueError("admitted/rejected union does not match evaluated candidate IDs")
    for cid in adm_set:
        if eval_map[cid]["passed"] is not True:
            raise ValueError(f"Failing candidate {cid!r} found in admitted_candidate_ids")
    for cid in rej_set:
        if eval_map[cid]["passed"] is not False:
            raise ValueError(f"Passing candidate {cid!r} found in rejected_candidate_ids")

    raw_recs = obj["recommendations"]
    if type(raw_recs) is not list:
        raise ValueError("recommendations must be a list")
    for idx, r_raw in enumerate(raw_recs):
        rec = _strict_dict(r_raw, f"recommendations[{idx}]")
        rcid = _strict_str(rec.get("candidate_id"), f"recommendations[{idx}].candidate_id")
        if rcid not in adm_set:
            raise ValueError(f"Recommendation references non-admitted candidate {rcid!r}")
        r_isl = _strict_str(rec.get("target_island"), f"recommendations[{idx}].target_island")
        if r_isl not in auth_islands:
            raise ValueError(f"Recommendation target_island {r_isl!r} unauthorized")
        if r_isl != eval_map[rcid]["target_island"]:
            raise ValueError(
                f"Recommendation {rcid!r} target_island {r_isl!r} != evaluation target_island {eval_map[rcid]['target_island']!r}"
            )
        hyp_id = _strict_str(rec.get("hypothesis_id"), f"recommendations[{idx}].hypothesis_id")
        env_map = _strict_env_map(rec.get("env_vars"), f"recommendations[{idx}].env_vars")
        exp_override, exp_target = _expected_override_and_target(hyp_id, env_map)
        if rec.get("opt_in_override_env") != exp_override:
            raise ValueError(
                f"Recommendation {rcid!r} opt_in_override_env mismatch: {rec.get('opt_in_override_env')!r} != {exp_override!r}"
            )
        if rec.get("target_file") != exp_target:
            raise ValueError(
                f"Recommendation {rcid!r} target_file mismatch: {rec.get('target_file')!r} != {exp_target!r}"
            )

    if sealed_profile is not None:
        s_gpu, s_cpu, _, _ = verify_sealed_profile(sealed_profile)
        if sealed_profile["profile_sha256"] != prof_sha:
            raise ValueError("sealed_profile profile_sha256 mismatch with receipt")
        exp_gpu_isl = None if s_gpu.is_cpu else s_gpu.name
        if gpu_island != exp_gpu_isl or cpu_island != s_cpu.name:
            raise ValueError("receipt islands mismatch verified sealed_profile")

    if evolution_db is not None:
        if not isinstance(evolution_db, BootstrapIslandEvolutionDB):
            raise ValueError("evolution_db must be BootstrapIslandEvolutionDB")
        db_dict = evolution_db.to_dict()
        BootstrapIslandEvolutionDB.from_dict(db_dict)
        if evolution_db.sealed_profile_sha256 != prof_sha:
            raise ValueError("evolution_db.sealed_profile_sha256 mismatch with receipt")
        actual_db_sha = _canonical_sha256(db_dict)
        if actual_db_sha != db_sha:
            raise ValueError(
                f"evolution_db_sha256 mismatch: receipt {db_sha}, actual {actual_db_sha}"
            )
        retained_ids = {c.candidate_id for c in evolution_db.retained_candidates()}
        if not adm_set.issubset(retained_ids):
            raise ValueError("Not all admitted_candidate_ids appear in evolution_db")
        if rej_set & retained_ids:
            raise ValueError("Rejected candidate found inside evolution_db")

    return dict(obj)


def save_autotune_receipt(path: Union[str, Path], receipt: Mapping[str, Any]) -> Path:
    """Verify then atomically persist a sealed sandrunes.autotune_receipt.v1 file."""
    verify_autotune_receipt(receipt)
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    text = canonical_json_dumps(dict(receipt), indent=2) + "\n"
    try:
        tmp_p.write_text(text, encoding="utf-8")
        os.replace(tmp_p, out_p)
    except OSError:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise
    return out_p


def load_autotune_receipt(
    path: Union[str, Path],
    *,
    sealed_profile: Optional[Mapping[str, Any]] = None,
    evolution_db: Optional[BootstrapIslandEvolutionDB] = None,
) -> Dict[str, Any]:
    """Load and fail-closed verify a sandrunes.autotune_receipt.v1 JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    obj = json.loads(raw, parse_constant=_reject_json_constant)
    return verify_autotune_receipt(
        obj, sealed_profile=sealed_profile, evolution_db=evolution_db
    )


def _build_reference_matmul_spv_bytes(tag: int = 1) -> bytes:
    """Build a minimal valid SPIR-V 1.3 compute matmul module for offline replay sweeps."""
    def _insn(opcode: int, *operands: int) -> List[int]:
        return [((1 + len(operands)) << 16) | (opcode & 0xFFFF), *operands]

    def _str_words(text: str) -> List[int]:
        raw = text.encode("utf-8") + b"\x00"
        while (len(raw) % 4) != 0:
            raw += b"\x00"
        return list(struct.unpack(f"<{len(raw) // 4}I", raw))

    words: List[int] = []
    words += _insn(17, 1)  # OpCapability Shader
    words += _insn(11, 1, *_str_words("GLSL.std.450"))  # OpExtInstImport
    words += _insn(14, 0, 1)  # OpMemoryModel Logical GLSL450
    words += _insn(15, 5, 2, *_str_words("main"), 7)  # OpEntryPoint GLCompute
    words += _insn(16, 2, 17, 1, 1, 1)  # OpExecutionMode LocalSize 1 1 1
    words += _insn(71, 7, 11, 28)  # BuiltIn GlobalInvocationId
    words += _insn(71, 20, 2)  # Block
    words += _insn(71, 23, 34, 0)  # DescriptorSet 0
    words += _insn(71, 23, 33, 0)  # Binding 0
    words += _insn(71, 24, 34, 0)
    words += _insn(71, 24, 33, 1)  # Binding 1
    words += _insn(71, 25, 34, 0)
    words += _insn(71, 25, 33, 2)  # Binding 2
    words += _insn(19, 3)  # OpTypeVoid
    words += _insn(33, 4, 3)  # OpTypeFunction
    words += _insn(21, 5, 32, 0)  # OpTypeInt 32 0
    words += _insn(23, 6, 5, 3)  # OpTypeVector uint 3
    words += _insn(32, 8, 1, 6)  # OpTypePointer Input uvec3
    words += _insn(22, 19, 32)  # OpTypeFloat 32
    words += _insn(30, 20, 19)  # OpTypeStruct float
    words += _insn(32, 21, 12, 20)  # OpTypePointer StorageBuffer struct
    words += _insn(32, 22, 12, 19)  # OpTypePointer StorageBuffer float
    words += _insn(43, 5, 9, 0)  # OpConstant uint 0
    words += _insn(43, 5, 10, int(tag) & 0xFFFFFFFF)
    words += _insn(59, 8, 7, 1)  # Input var
    words += _insn(59, 21, 23, 12)  # SSBO 0
    words += _insn(59, 21, 24, 12)  # SSBO 1
    words += _insn(59, 21, 25, 12)  # SSBO 2
    words += _insn(54, 3, 2, 0, 4)  # OpFunction
    words += _insn(248, 11)  # OpLabel
    words += _insn(198, 5, 12, 9, 10)  # OpBitwiseXor
    words += _insn(65, 22, 26, 23, 9)  # OpAccessChain A
    words += _insn(61, 19, 27, 26)  # OpLoad A
    words += _insn(65, 22, 28, 24, 9)  # OpAccessChain B
    words += _insn(61, 19, 29, 28)  # OpLoad B
    words += _insn(133, 19, 30, 27, 29)  # OpFMul A * B
    words += _insn(129, 19, 31, 30, 27)  # OpFAdd
    words += _insn(65, 22, 32, 25, 9)  # OpAccessChain D
    words += _insn(62, 32, 31)  # OpStore D
    words += _insn(253)  # OpReturn
    words += _insn(56)  # OpFunctionEnd
    header = [0x07230203, 0x00010300, 0x000D0000, 33, 0]
    return struct.pack(f"<{len(header) + len(words)}I", *(header + words))


def build_steamdeck_rdna2_replay() -> Tuple[Dict[str, Any], Tuple[ProfRecord, ...], Tuple[ABBACandidateSweep, ...]]:
    """
    Construct the Steam Deck RDNA2 (RADV VANGOGH) Run 3/4 q4_0 replay bundle
    with exact measured ABBA timings, VGPR/wave counters, plus regressive and
    correctness-failing negative controls.
    """
    probe = RawProbeData(
        device_name="AMD Radeon Graphics (RADV VANGOGH)",
        vulkan_vendor_id=0x1002,
        device_type="integrated_gpu",
        driver_name="radv",
        api_version="1.4.295",
        max_workgroup_size=1024,
        min_subgroup_size=32,
        max_subgroup_size=64,
        warp_size=32,
        max_shmem_bytes=65536,
        shmem_banks=32,
        shmem_bank_width_bytes=4,
        broadcast_tg_sram=False,
        regs_per_sm=65536,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        reg_alloc_granularity=256,
        warp_alloc_granularity=1,
        max_regs_per_thread=256,
        sm_count=8,
        coopmat_support=False,
        coopmat_m=0,
        coopmat_n=0,
        coopmat_k=0,
        coopmat_int_support=False,
        int_dot_product=True,
        fp16_dot2=True,
        fp16_support=True,
        peak_bw_gbs=88.0,
        peak_fp16_tflops=1.6,
        cache_line_bytes=64,
        vram_guard_mib=0.0,
        uma=True,
        cpu_arch="x86_64",
        cpu_isa="avx2",
        cpu_cores=8,
        cpu_peak_bw_gbs=38.0,
        cpu_peak_fp16_tflops=0.45,
        cpu_l1d_bytes=32768,
        notes="Steam Deck RDNA2 (RADV VANGOGH) Run 3/4 replay fixture.",
    )
    sealed = seal_runtime_profile(probe, cpu_arch="avx2")

    prof_records = (
        ProfRecord(
            pipeline="mul_mat_vec_q4_0_sb8",
            vgprs=56,
            sgprs=48,
            spills_s=0,
            spills_v=0,
            lds_bytes=4096,
            waves_per_simd=18.0,
            us_per_run=817.62,
            bytes_moved=33_103_872.0,
            flops=117_440_512.0,
            regime="decode_n1",
            quant="q4_0",
            op="MUL_MAT",
            n_cols=1,
            max_waves_per_simd=32.0,
        ),
        ProfRecord(
            pipeline="mul_mat_vec_q4_0_sb8_c4",
            vgprs=56,
            sgprs=48,
            spills_s=0,
            spills_v=0,
            lds_bytes=4096,
            waves_per_simd=18.0,
            us_per_run=1388.81,
            bytes_moved=33_243_136.0,
            flops=469_762_048.0,
            regime="decode_n4",
            quant="q4_0",
            op="MUL_MAT",
            n_cols=4,
            max_waves_per_simd=32.0,
        ),
        ProfRecord(
            pipeline="mul_mat_vec_q4_0_sb8_c8",
            vgprs=56,
            sgprs=48,
            spills_s=0,
            spills_v=0,
            lds_bytes=4096,
            waves_per_simd=18.0,
            us_per_run=2456.68,
            bytes_moved=33_423_360.0,
            flops=939_524_096.0,
            regime="decode_n8",
            quant="q4_0",
            op="MUL_MAT",
            n_cols=8,
            max_waves_per_simd=32.0,
        ),
        ProfRecord(
            pipeline="mul_mm_q4_0_sb8",
            vgprs=64,
            sgprs=56,
            spills_s=0,
            spills_v=0,
            lds_bytes=16384,
            waves_per_simd=16.0,
            us_per_run=46482.85,
            bytes_moved=70_778_880.0,
            flops=60_129_542_144.0,
            regime="prefill_n512",
            quant="q4_0",
            op="MUL_MAT",
            n_cols=512,
            max_waves_per_simd=32.0,
        ),
    )

    winning_sweep = ABBACandidateSweep(
        candidate_id="radv_vangogh_disable_q4_0_sb8",
        hypothesis_id="GGML_VK_DISABLE_Q4_0_SB8=1",
        env_vars={"GGML_VK_DISABLE_Q4_0_SB8": "1"},
        quant="q4_0",
        correctness_passed=88,
        correctness_total=88,
        max_allowed_spills=0,
        compiler_ok=True,
        candidate_spv_bytes=_build_reference_matmul_spv_bytes(tag=1),
        samples=(
            ABBARegimeSample(
                regime="decode_n1",
                op="MUL_MAT",
                n_cols=1,
                quant="q4_0",
                a1_us=(816.80, 818.44),
                b1_us=(589.10, 590.44),
                b2_us=(590.20, 589.34),
                a2_us=(818.20, 817.04),
                bytes_moved=33_103_872.0,
                flops=117_440_512.0,
                weight=3.0,
                baseline_vgprs=56,
                candidate_vgprs=32,
                baseline_spills=0,
                candidate_spills=0,
                baseline_waves=18.0,
                candidate_waves=32.0,
            ),
            ABBARegimeSample(
                regime="decode_n4",
                op="MUL_MAT",
                n_cols=4,
                quant="q4_0",
                a1_us=(1388.10, 1389.52),
                b1_us=(1502.50, 1503.72),
                b2_us=(1503.60, 1502.62),
                a2_us=(1389.20, 1388.42),
                bytes_moved=33_243_136.0,
                flops=469_762_048.0,
                weight=1.0,
                baseline_vgprs=56,
                candidate_vgprs=32,
                baseline_spills=0,
                candidate_spills=0,
                baseline_waves=18.0,
                candidate_waves=32.0,
            ),
            ABBARegimeSample(
                regime="decode_n8",
                op="MUL_MAT",
                n_cols=8,
                quant="q4_0",
                a1_us=(2455.90, 2457.46),
                b1_us=(2658.70, 2660.12),
                b2_us=(2659.90, 2658.92),
                a2_us=(2457.10, 2456.26),
                bytes_moved=33_423_360.0,
                flops=939_524_096.0,
                weight=1.0,
                baseline_vgprs=56,
                candidate_vgprs=32,
                baseline_spills=0,
                candidate_spills=0,
                baseline_waves=18.0,
                candidate_waves=32.0,
            ),
            ABBARegimeSample(
                regime="prefill_n512",
                op="MUL_MAT",
                n_cols=512,
                quant="q4_0",
                a1_us=(46460.00, 46505.70),
                b1_us=(39750.00, 39782.70),
                b2_us=(39780.00, 39752.70),
                a2_us=(46495.00, 46470.70),
                bytes_moved=70_778_880.0,
                flops=60_129_542_144.0,
                weight=2.0,
                baseline_vgprs=64,
                candidate_vgprs=40,
                baseline_spills=0,
                candidate_spills=0,
                baseline_waves=16.0,
                candidate_waves=28.0,
            ),
        ),
    )

    regressive_sweep = ABBACandidateSweep(
        candidate_id="radv_vangogh_disable_mmvq_regressive",
        hypothesis_id="GGML_VK_DISABLE_MMVQ=1",
        env_vars={"GGML_VK_DISABLE_MMVQ": "1"},
        quant="q4_k",
        correctness_passed=88,
        correctness_total=88,
        max_allowed_spills=0,
        compiler_ok=True,
        samples=(
            ABBARegimeSample(
                regime="decode_n1",
                op="MUL_MAT",
                n_cols=1,
                quant="q4_k",
                a1_us=(720.0, 722.0),
                b1_us=(735.0, 738.0),
                b2_us=(737.0, 736.0),
                a2_us=(721.0, 721.0),
                bytes_moved=35_651_584.0,
                flops=117_440_512.0,
                weight=1.0,
                baseline_vgprs=40,
                candidate_vgprs=44,
                baseline_waves=28.0,
                candidate_waves=24.0,
            ),
            ABBARegimeSample(
                regime="decode_n4",
                op="MUL_MAT",
                n_cols=4,
                quant="q4_k",
                a1_us=(1120.0, 1122.0),
                b1_us=(1640.0, 1644.0),
                b2_us=(1642.0, 1642.0),
                a2_us=(1121.0, 1121.0),
                bytes_moved=35_790_848.0,
                flops=469_762_048.0,
                weight=1.0,
                baseline_vgprs=40,
                candidate_vgprs=48,
                baseline_waves=28.0,
                candidate_waves=20.0,
            ),
        ),
    )

    bad_correctness_sweep = ABBACandidateSweep(
        candidate_id="radv_vangogh_disable_f16_b_bad_correctness",
        hypothesis_id="GGML_VK_DISABLE_F16_B_MMV=1",
        env_vars={"GGML_VK_DISABLE_F16_B_MMV": "1"},
        quant="q4_0",
        correctness_passed=87,
        correctness_total=88,
        max_allowed_spills=0,
        compiler_ok=True,
        samples=(
            ABBARegimeSample(
                regime="decode_n1",
                op="MUL_MAT",
                n_cols=1,
                quant="q4_0",
                a1_us=(817.0, 818.0),
                b1_us=(550.0, 551.0),
                b2_us=(550.5, 550.5),
                a2_us=(817.5, 817.5),
                bytes_moved=33_103_872.0,
                flops=117_440_512.0,
                weight=1.0,
                baseline_vgprs=56,
                candidate_vgprs=32,
                baseline_waves=18.0,
                candidate_waves=32.0,
            ),
        ),
    )

    return sealed, prof_records, (winning_sweep, regressive_sweep, bad_correctness_sweep)


def build_rabbit_r1_mobile_replay() -> Tuple[Dict[str, Any], Tuple[ProfRecord, ...], Tuple[ABBACandidateSweep, ...]]:
    """Construct weak edge GPU replay proving autonomous cpu_fallback routing."""
    probe = get_reference_probe("rabbit_r1_pvr")
    sealed = seal_runtime_profile(probe, cpu_arch="neon")
    prof_records = (
        ProfRecord(
            pipeline="mul_mat_vec_q1_0_pc",
            vgprs=48,
            sgprs=32,
            spills_s=0,
            spills_v=2,
            lds_bytes=8192,
            waves_per_simd=4.0,
            us_per_run=4250.0,
            bytes_moved=16_777_216.0,
            flops=134_217_728.0,
            regime="decode_n1",
            quant="q1_0",
            op="MUL_MAT",
            n_cols=1,
            max_waves_per_simd=8.0,
        ),
    )
    cpu_sweep = ABBACandidateSweep(
        candidate_id="rabbit_r1_cpu_neon_q1_0_skvp",
        hypothesis_id="cpu_fallback",
        env_vars={"SANDRUNE_BACKEND": "cpu_fallback"},
        quant="q1_0",
        correctness_passed=48,
        correctness_total=48,
        max_allowed_spills=0,
        compiler_ok=True,
        candidate_spv_bytes=_build_reference_matmul_spv_bytes(tag=2),
        samples=(
            ABBARegimeSample(
                regime="decode_n1",
                op="MUL_MAT",
                n_cols=1,
                quant="q1_0",
                a1_us=(4240.0, 4260.0),
                b1_us=(1960.0, 1970.0),
                b2_us=(1965.0, 1965.0),
                a2_us=(4255.0, 4245.0),
                bytes_moved=16_777_216.0,
                flops=134_217_728.0,
                weight=2.0,
                baseline_vgprs=48,
                candidate_vgprs=16,
                baseline_spills=2,
                candidate_spills=0,
                baseline_waves=4.0,
                candidate_waves=8.0,
            ),
        ),
    )
    gpu_spill_reject = ABBACandidateSweep(
        candidate_id="rabbit_r1_gpu_spill_reject",
        hypothesis_id="GGML_VK_DISABLE_F16_B_MMV=1",
        env_vars={"GGML_VK_DISABLE_F16_B_MMV": "1"},
        quant="q1_0",
        correctness_passed=48,
        correctness_total=48,
        max_allowed_spills=0,
        compiler_ok=True,
        samples=(
            ABBARegimeSample(
                regime="decode_n1",
                op="MUL_MAT",
                n_cols=1,
                quant="q1_0",
                a1_us=(4240.0, 4260.0),
                b1_us=(3600.0, 3610.0),
                b2_us=(3605.0, 3605.0),
                a2_us=(4250.0, 4250.0),
                bytes_moved=16_777_216.0,
                flops=134_217_728.0,
                weight=1.0,
                baseline_vgprs=48,
                candidate_vgprs=44,
                baseline_spills=2,
                candidate_spills=1,
                baseline_waves=4.0,
                candidate_waves=4.0,
            ),
        ),
    )
    return sealed, prof_records, (cpu_sweep, gpu_spill_reject)


def build_adreno830_mobile_replay() -> Tuple[Dict[str, Any], Tuple[ProfRecord, ...], Tuple[ABBACandidateSweep, ...]]:
    """Construct Turnip mobile GPU replay proving unseen GPU island admission."""
    probe = get_reference_probe("adreno830")
    sealed = seal_runtime_profile(probe, cpu_arch="neon")
    prof_records = (
        ProfRecord(
            pipeline="mul_mat_vecq_q4_k",
            vgprs=72,
            sgprs=48,
            spills_s=0,
            spills_v=1,
            lds_bytes=12288,
            waves_per_simd=12.0,
            us_per_run=920.0,
            bytes_moved=35_651_584.0,
            flops=117_440_512.0,
            regime="decode_n1",
            quant="q4_k",
            op="MUL_MAT",
            n_cols=1,
            max_waves_per_simd=32.0,
        ),
    )
    sweep_win = ABBACandidateSweep(
        candidate_id="adreno830_disable_mmvq_q4_k",
        hypothesis_id="GGML_VK_DISABLE_MMVQ=1",
        env_vars={"GGML_VK_DISABLE_MMVQ": "1"},
        quant="q4_k",
        correctness_passed=72,
        correctness_total=72,
        max_allowed_spills=0,
        compiler_ok=True,
        candidate_spv_bytes=_build_reference_matmul_spv_bytes(tag=3),
        samples=(
            ABBARegimeSample(
                regime="decode_n1",
                op="MUL_MAT",
                n_cols=1,
                quant="q4_k",
                a1_us=(918.0, 922.0),
                b1_us=(685.0, 687.0),
                b2_us=(686.5, 685.5),
                a2_us=(921.0, 919.0),
                bytes_moved=35_651_584.0,
                flops=117_440_512.0,
                weight=2.0,
                baseline_vgprs=72,
                candidate_vgprs=40,
                baseline_spills=1,
                candidate_spills=0,
                baseline_waves=12.0,
                candidate_waves=24.0,
            ),
            ABBARegimeSample(
                regime="prefill_n512",
                op="MUL_MAT",
                n_cols=512,
                quant="q4_k",
                a1_us=(18500.0, 18520.0),
                b1_us=(17900.0, 17910.0),
                b2_us=(17905.0, 17905.0),
                a2_us=(18510.0, 18510.0),
                bytes_moved=70_778_880.0,
                flops=60_129_542_144.0,
                weight=1.0,
                baseline_vgprs=64,
                candidate_vgprs=56,
                baseline_spills=0,
                candidate_spills=0,
                baseline_waves=16.0,
                candidate_waves=20.0,
            ),
        ),
    )
    return sealed, prof_records, (sweep_win,)


def run_self_test() -> Dict[str, Any]:
    """Run built-in closed-loop verification over Steam Deck RDNA2, Rabbit R1, and Adreno 830."""
    sd_prof, sd_recs, sd_sweeps = build_steamdeck_rdna2_replay()
    sd_receipt, sd_db = run_unseen_chip_autotune(sd_prof, sd_recs, sd_sweeps)
    if sd_receipt["admitted_candidate_ids"] != ["radv_vangogh_disable_q4_0_sb8"]:
        raise RuntimeError(
            f"unexpected Steam Deck admitted IDs: {sd_receipt['admitted_candidate_ids']}"
        )
    if len(sd_receipt["rejected_candidate_ids"]) != 2:
        raise RuntimeError("expected 2 rejected negative controls in Steam Deck replay")

    r1_prof, r1_recs, r1_sweeps = build_rabbit_r1_mobile_replay()
    r1_receipt, r1_db = run_unseen_chip_autotune(r1_prof, r1_recs, r1_sweeps)
    if r1_receipt["admitted_candidate_ids"] != ["rabbit_r1_cpu_neon_q1_0_skvp"]:
        raise RuntimeError(f"unexpected Rabbit R1 admitted IDs: {r1_receipt['admitted_candidate_ids']}")

    a_prof, a_recs, a_sweeps = build_adreno830_mobile_replay()
    a_receipt, a_db = run_unseen_chip_autotune(a_prof, a_recs, a_sweeps)
    if a_receipt["admitted_candidate_ids"] != ["adreno830_disable_mmvq_q4_k"]:
        raise RuntimeError(f"unexpected Adreno 830 admitted IDs: {a_receipt['admitted_candidate_ids']}")

    return {
        "self_test": "PASS",
        "steamdeck_admitted": sd_receipt["admitted_candidate_ids"],
        "steamdeck_rejected": len(sd_receipt["rejected_candidate_ids"]),
        "steamdeck_geomean_speedup": round(
            sd_receipt["recommendations"][0]["weighted_geomean_speedup"], 4
        ),
        "rabbit_r1_island": r1_receipt["recommendations"][0]["target_island"],
        "adreno830_island": a_receipt["recommendations"][0]["target_island"],
        "db_slices": len(sd_db.slice_winners) + len(r1_db.slice_winners) + len(a_db.slice_winners),
    }


def _print_receipt_summary(label: str, receipt: Mapping[str, Any]) -> None:
    print(f"=== {label}: {receipt['target_device_name']} ===")
    print(
        f"profile_sha256={receipt['profile_sha256'][:16]}... "
        f"gpu_island={receipt['gpu_island']} cpu_island={receipt['cpu_island']}"
    )
    print(
        f"admitted={receipt['admitted_candidate_ids']} "
        f"rejected={receipt['rejected_candidate_ids']}"
    )
    for rec in receipt["recommendations"]:
        print(
            f"  [GATE] quant={rec['quant']} island={rec['target_island']} "
            f"geomean={rec['weighted_geomean_speedup']:.4f}x "
            f"(+{((rec['weighted_geomean_speedup'] - 1.0) * 100.0):.2f}%) "
            f"sol={rec['baseline_sol_pct']:.1f}%->{rec['candidate_sol_pct']:.1f}% "
            f"vgpr_delta={rec['vgpr_delta']} wave_delta={rec['wave_delta']:+.1f} "
            f"override={rec['opt_in_override_env']} target={rec['target_file']}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Unseen-chip autonomous SANDRUNE_PROF diagnosis, ABBA evaluation, and gate receipt builder"
    )
    ap.add_argument("--replay-steamdeck", action="store_true", help="Replay Steam Deck RDNA2 q4_0 discovery")
    ap.add_argument("--replay-mobile", action="store_true", help="Replay Rabbit R1 + Adreno 830 mobile fixtures")
    ap.add_argument("--self-test", action="store_true", help="Run built-in closed-loop verification")
    ap.add_argument("--out-receipt", type=str, default=None, help="Optional output path to save sealed receipt JSON")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    run_sd = args.replay_steamdeck or (not args.replay_mobile and not args.self_test)
    payload: Dict[str, Any] = {}

    if args.self_test:
        st = run_self_test()
        payload["self_test"] = st
        if not args.json:
            print(f"[PASS] self-test: {st}")

    if run_sd:
        sd_prof, sd_recs, sd_sweeps = build_steamdeck_rdna2_replay()
        sd_receipt, _ = run_unseen_chip_autotune(sd_prof, sd_recs, sd_sweeps)
        payload["steamdeck_rdna2"] = sd_receipt
        if args.out_receipt:
            save_autotune_receipt(args.out_receipt, sd_receipt)
        if not args.json:
            _print_receipt_summary("Steam Deck RDNA2", sd_receipt)

    if args.replay_mobile:
        r1_prof, r1_recs, r1_sweeps = build_rabbit_r1_mobile_replay()
        r1_receipt, _ = run_unseen_chip_autotune(r1_prof, r1_recs, r1_sweeps)
        a_prof, a_recs, a_sweeps = build_adreno830_mobile_replay()
        a_receipt, _ = run_unseen_chip_autotune(a_prof, a_recs, a_sweeps)
        payload["rabbit_r1_pvr"] = r1_receipt
        payload["adreno830"] = a_receipt
        if not args.json:
            _print_receipt_summary("Rabbit R1 Edge", r1_receipt)
            _print_receipt_summary("Adreno 830 Mobile", a_receipt)

    if args.json:
        print(canonical_json_dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
