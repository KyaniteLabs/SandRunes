"""Autonomous zero-knowledge unseen-chip diagnosis, ABBA evaluation, and closed-loop admission."""

from __future__ import annotations

import argparse, json, math, shlex, struct, sys
from dataclasses import asdict, make_dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .. import sandrune_evolve
from .bootstrap import (
    RawProbeData, _assert_all_finite_json, _atomic_write_json, _canonical_sha256,
    _is_valid_sha256_hex, _reject_json_constant, _strict_bool, _strict_dict, _strict_str,
    get_reference_probe, seal_runtime_profile, verify_sealed_profile,
)
from .device_profiles import DeviceProfile
from .glsl_emitter import validate_matmul_spirv_semantics
from .unified_gate import (
    BootstrapIslandEvolutionDB, SOLScore, build_bootstrap_evolution_db, canonical_json_dumps, compute_sol_score,
)

AUTOTUNE_RECEIPT_VERSION = "sandrunes.autotune_receipt.v1"
ALLOWED_OPS = frozenset({"MUL_MAT", "MUL_MAT_ID"})

_CPP_VK = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
HYPOTHESIS_SPECS: Dict[str, Dict[str, Any]] = {
    hid: {"env_vars": {ek: ev}, "opt_in_override_env": ov, "target_file": tf, "backend": be, "description": desc}
    for hid, ek, ev, ov, tf, be, desc in (
        ("GGML_VK_DISABLE_Q4_0_SB8=1", "GGML_VK_DISABLE_Q4_0_SB8", "1", "GGML_VK_FORCE_Q4_0_SB8=1", _CPP_VK, "gpu",
         "Disable Q4_0_SB8 SoA repacking when high VGPR pressure caps wave occupancy."),
        ("GGML_VK_DISABLE_Q6_K_SB8=1", "GGML_VK_DISABLE_Q6_K_SB8", "1", "GGML_VK_FORCE_Q6_K_SB8=1", _CPP_VK, "gpu",
         "Disable Q6_K_SB8 repacking when L1/L2 locality or VGPR pressure degrades."),
        ("GGML_VK_DISABLE_F16_B_MMV=1", "GGML_VK_DISABLE_F16_B_MMV", "1", "GGML_VK_FORCE_F16_B_MMV=1", _CPP_VK, "gpu",
         "Disable FP16 B-vector staging in matvec when conversion stalls or spills occur."),
        ("GGML_VK_DISABLE_MMVQ=1", "GGML_VK_DISABLE_MMVQ", "1", "GGML_VK_FORCE_MMVQ=1", _CPP_VK, "gpu",
         "Bypass integer-dot MMVQ in favor of native FP16 / dot2 matvec."),
        ("GGML_VK_FORCE_MMVQ=1", "GGML_VK_FORCE_MMVQ", "1", "GGML_VK_DISABLE_MMVQ=1", _CPP_VK, "gpu",
         "Force DP4A integer-dot MMVQ when scalar FP16 matvec underperforms BW SOL."),
        ("GGML_VK_DISABLE_DOT2=1", "GGML_VK_DISABLE_DOT2", "1", "GGML_VK_FORCE_DOT2=1", _CPP_VK, "gpu",
         "Disable fp16_dot2 packed path when driver lowering increases register pressure."),
        ("cpu_fallback", "SANDRUNE_BACKEND", "cpu_fallback", "SANDRUNE_FORCE_GPU=1", "tools/sandrune/sandrune", "cpu",
         "Route regime to host CPU NEON/AVX2 SIMD island when GPU bus SOL loses to CPU."),
    )
}

def _strict_int(val: Any, name: str, *, min_value: Optional[int] = None, max_value: Optional[int] = None) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be a strict int, got {type(val).__name__}")
    if (min_value is not None and val < min_value) or (max_value is not None and val > max_value):
        raise ValueError(f"{name} out of bounds [{min_value}, {max_value}]: {val}")
    return val

def _strict_non_bool_float(
    val: Any, name: str, *, min_value: Optional[float] = None,
    max_value: Optional[float] = None, exclusive_min: Optional[float] = None,
) -> float:
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite int/float (non-bool), got {val!r}")
    fv = float(val)
    if (exclusive_min is not None and fv <= exclusive_min) or (min_value is not None and fv < min_value) or (max_value is not None and fv > max_value):
        raise ValueError(f"{name} out of range: {fv}")
    return fv

def _strict_float_only(val: Any, name: str) -> float:
    if type(val) is not float or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite strict float, got {val!r}")
    return val

def _strict_env_map(env_vars: Any, name: str) -> Dict[str, str]:
    if not isinstance(env_vars, Mapping) or not env_vars:
        raise ValueError(f"{name} must be a non-empty mapping")
    return {_strict_str(k, f"{name}.key"): _strict_str(v, f"{name}[{k!r}]") for k, v in env_vars.items()}

def _normalize_float_tuple(vals: Any, name: str, *, min_len: int = 1) -> Tuple[float, ...]:
    if isinstance(vals, (str, bytes, bytearray)) or not isinstance(vals, Sequence) or len(vals) < min_len:
        raise ValueError(f"{name} must be a sequence of length >= {min_len}")
    return tuple(_strict_non_bool_float(v, f"{name}[{i}]", exclusive_min=0.0) for i, v in enumerate(vals))

def _geomean(values: Sequence[float], weights: Sequence[float]) -> float:
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty and equal length")
    if any(not (math.isfinite(v) and v > 0.0 and math.isfinite(w) and w > 0.0) for v, w in zip(values, weights)):
        raise ValueError("geometric mean values and weights must be positive finite")
    return math.exp(sum(w * math.log(v) for v, w in zip(values, weights)) / sum(weights))

def _dc_to_dict(obj: Any, label: str, *, float_keys: Tuple[str, ...] = (), list_keys: Tuple[str, ...] = (), obj_keys: Tuple[str, ...] = (), obj_list_keys: Tuple[str, ...] = ()) -> Dict[str, Any]:
    out = {k: getattr(obj, k) for k in obj.__dataclass_fields__} if (obj_keys or obj_list_keys) else asdict(obj)
    for k in float_keys:
        if out.get(k) is not None:
            out[k] = float(out[k])
    for k in list_keys:
        out[k] = list(out[k])
    for k in obj_keys:
        out[k] = out[k].to_dict()
    for k in obj_list_keys:
        out[k] = [x.to_dict() for x in out[k]]
    for k in ("env_vars", "capability_predicate"):
        if k in out and isinstance(out[k], Mapping):
            out[k] = dict(out[k])
    _assert_all_finite_json(out, label)
    return out

class _ProfRecordMethods:
    def __post_init__(self) -> None:
        _strict_str(self.pipeline, "ProfRecord.pipeline")  # type: ignore[attr-defined]
        for k in ("vgprs", "sgprs", "spills_s", "spills_v", "lds_bytes"):
            _strict_int(getattr(self, k), f"ProfRecord.{k}", min_value=0)
        object.__setattr__(self, "waves_per_simd", _strict_non_bool_float(self.waves_per_simd, "ProfRecord.waves_per_simd", min_value=0.0))  # type: ignore[attr-defined]
        object.__setattr__(self, "us_per_run", _strict_non_bool_float(self.us_per_run, "ProfRecord.us_per_run", exclusive_min=0.0))  # type: ignore[attr-defined]
        bm = _strict_non_bool_float(self.bytes_moved, "ProfRecord.bytes_moved", min_value=0.0)  # type: ignore[attr-defined]
        fl = _strict_non_bool_float(self.flops, "ProfRecord.flops", min_value=0.0)  # type: ignore[attr-defined]
        if bm == 0.0 and fl == 0.0:
            raise ValueError("ProfRecord requires bytes_moved > 0 or flops > 0")
        object.__setattr__(self, "bytes_moved", bm)
        object.__setattr__(self, "flops", fl)
        _strict_str(self.regime, "ProfRecord.regime")  # type: ignore[attr-defined]
        object.__setattr__(self, "quant", _strict_str(self.quant, "ProfRecord.quant").strip().lower())  # type: ignore[attr-defined]
        if _strict_str(self.op, "ProfRecord.op") not in ALLOWED_OPS:  # type: ignore[attr-defined]
            raise ValueError(f"ProfRecord.op must be in {sorted(ALLOWED_OPS)}, got {self.op!r}")  # type: ignore[attr-defined]
        _strict_int(self.n_cols, "ProfRecord.n_cols", min_value=1)  # type: ignore[attr-defined]
        if self.max_waves_per_simd is not None:  # type: ignore[attr-defined]
            object.__setattr__(self, "max_waves_per_simd", _strict_non_bool_float(self.max_waves_per_simd, "ProfRecord.max_waves_per_simd", exclusive_min=0.0))  # type: ignore[attr-defined]
    def to_dict(self) -> Dict[str, Any]:
        return _dc_to_dict(self, "ProfRecord", float_keys=("waves_per_simd", "us_per_run", "bytes_moved", "flops", "max_waves_per_simd"))
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Any:
        obj = _strict_dict(dict(data), "ProfRecord")
        req = {"pipeline", "vgprs", "sgprs", "spills_s", "spills_v", "lds_bytes", "waves_per_simd", "us_per_run", "bytes_moved", "flops", "regime", "quant"}
        if missing := sorted(req - set(obj)):
            raise ValueError(f"ProfRecord missing fields: {missing}")
        if extra := sorted(set(obj) - (req | {"op", "n_cols", "max_waves_per_simd"})):
            raise ValueError(f"ProfRecord unexpected fields: {extra}")
        return cls(**{k: obj[k] for k in req}, op=obj.get("op", "MUL_MAT"), n_cols=obj.get("n_cols", 1), max_waves_per_simd=obj.get("max_waves_per_simd"))

ProfRecord = make_dataclass(
    "ProfRecord",
    [("pipeline", str), ("vgprs", int), ("sgprs", int), ("spills_s", int), ("spills_v", int), ("lds_bytes", int),
     ("waves_per_simd", float), ("us_per_run", float), ("bytes_moved", float), ("flops", float),
     ("regime", str), ("quant", str), ("op", str, "MUL_MAT"), ("n_cols", int, 1), ("max_waves_per_simd", Optional[float], None)],
    bases=(_ProfRecordMethods,), frozen=True,
)
KernelFinding = make_dataclass(
    "KernelFinding",
    [("pipeline", str), ("op", str), ("regime", str), ("quant", str), ("n_cols", int), ("vgprs", int), ("sgprs", int),
     ("spills_total", int), ("lds_bytes", int), ("waves_per_simd", float), ("ref_max_waves", float),
     ("wave_occupancy_ratio", float), ("us_per_run", float), ("achieved_bw_gbs", float), ("bw_util_ratio", float),
     ("bound_regime", str), ("sol_pct", float), ("headroom_pct", float), ("arbitration_winner", str),
     ("bottlenecks", Tuple[str, ...]), ("proposed_hypotheses", Tuple[str, ...])],
    namespace={"to_dict": lambda self: _dc_to_dict(self, "KernelFinding", float_keys=("waves_per_simd", "ref_max_waves", "wave_occupancy_ratio", "us_per_run", "achieved_bw_gbs", "bw_util_ratio", "sol_pct", "headroom_pct"), list_keys=("bottlenecks", "proposed_hypotheses"))},
    frozen=True,
)
TuningHypothesis = make_dataclass(
    "TuningHypothesis",
    [("hypothesis_id", str), ("env_vars", Dict[str, str]), ("opt_in_override_env", str), ("target_file", str),
     ("backend", str), ("priority_score", float), ("triggered_by_pipelines", Tuple[str, ...]),
     ("trigger_reasons", Tuple[str, ...]), ("rationale", str)],
    namespace={"to_dict": lambda self: _dc_to_dict(self, "TuningHypothesis", float_keys=("priority_score",), list_keys=("triggered_by_pipelines", "trigger_reasons"))},
    frozen=True,
)
ChipDiagnosis = make_dataclass(
    "ChipDiagnosis",
    [("profile_sha256", str), ("gpu_island", Optional[str]), ("cpu_island", str), ("device_name", str),
     ("overall_arbitration_winner", str), ("findings", Tuple[Any, ...]), ("hypotheses", Tuple[Any, ...])],
    namespace={"to_dict": lambda self: _dc_to_dict(self, "ChipDiagnosis", obj_list_keys=("findings", "hypotheses"))},
    frozen=True,
)

def _parse_prof_kv_line(line: str, line_no: int) -> Any:
    tokens = shlex.split(line)
    if not tokens:
        raise ValueError(f"Empty SANDRUNE_PROF line at line {line_no}")
    raw: Dict[str, Any] = {}
    int_f, flt_f = {"vgprs", "sgprs", "spills_s", "spills_v", "lds_bytes", "n_cols"}, {"waves_per_simd", "us_per_run", "bytes_moved", "flops", "max_waves_per_simd"}
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in int_f or k in flt_f:
            if v.lower() in ("true", "false"):
                raise ValueError(f"line {line_no}: bool literal invalid for {k}")
            try:
                p: Any = int(v) if k in int_f else float(v)
            except ValueError as exc:
                raise ValueError(f"line {line_no}: invalid number for {k}: {v!r}") from exc
            if k in flt_f and not math.isfinite(p):
                raise ValueError(f"line {line_no}: non-finite float for {k}: {v!r}")
            raw[k] = p
        elif k in {"pipeline", "regime", "quant", "op"}:
            raw[k] = v
    return ProfRecord.from_dict(raw)

def parse_prof_records(source: Union[str, Sequence[Union[Any, Mapping[str, Any]]]]) -> Tuple[Any, ...]:
    if isinstance(source, str):
        st = source.strip()
        if not st:
            raise ValueError("SANDRUNE_PROF input string is empty")
        if st.startswith("["):
            parsed = json.loads(st, parse_constant=_reject_json_constant)
            if type(parsed) is not list:
                raise ValueError("JSON root must be a list of ProfRecord objects")
            return parse_prof_records(parsed)
        out = [
            ProfRecord.from_dict(json.loads(ln, parse_constant=_reject_json_constant)) if ln.startswith("{") else _parse_prof_kv_line(ln, idx)
            for idx, rl in enumerate(source.splitlines(), start=1)
            for ln in (rl.strip(),) if ln and not ln.startswith("#")
        ]
        if not out:
            raise ValueError("No valid SANDRUNE_PROF records parsed from text")
        return tuple(out)
    if isinstance(source, (bytes, bytearray)) or not isinstance(source, Sequence) or not source:
        raise ValueError("prof_records must be a non-empty sequence or str")
    out_seq = []
    for idx, item in enumerate(source):
        if isinstance(item, ProfRecord):
            out_seq.append(item)
        elif isinstance(item, Mapping):
            out_seq.append(ProfRecord.from_dict(item))
        else:
            raise ValueError(f"prof_records[{idx}] must be ProfRecord or Mapping, got {type(item).__name__}")
    return tuple(out_seq)

def _arbitration_regime_for_record(rec: Any) -> str:
    if rec.quant in {"q1_0", "tq1_0", "tq2_0"} and rec.n_cols <= 8:
        return "decode_q1"
    return "prefill" if (rec.n_cols >= 64 or "prefill" in rec.regime.lower()) else "decode_kquant"

def diagnose_unseen_chip(
    sealed_profile: Mapping[str, Any], prof_records: Union[str, Sequence[Union[Any, Mapping[str, Any]]]],
    *, bw_sol_threshold: float = 0.65, compute_sol_threshold: float = 0.50, occupancy_cap_threshold: float = 0.65,
) -> Any:
    bw_t = _strict_non_bool_float(bw_sol_threshold, "bw_sol_threshold", exclusive_min=0.0, max_value=1.0)
    comp_t = _strict_non_bool_float(compute_sol_threshold, "compute_sol_threshold", exclusive_min=0.0, max_value=1.0)
    occ_t = _strict_non_bool_float(occupancy_cap_threshold, "occupancy_cap_threshold", exclusive_min=0.0, max_value=1.0)
    gpu_prof, cpu_prof, probe, arb = verify_sealed_profile(sealed_profile)
    records = parse_prof_records(prof_records)
    profile_sha = _strict_str(sealed_profile["profile_sha256"], "profile_sha256")
    ep = cpu_prof if gpu_prof.is_cpu else gpu_prof
    vgpr_t, lds_t = max(32, int(0.40 * float(ep.max_regs_per_thread))), int(0.50 * float(ep.max_shmem_bytes))
    findings, votes = [], {}

    for rec in records:
        sol = compute_sol_score(rec.us_per_run, rec.bytes_moved, rec.flops, ep)
        ach_bw = rec.bytes_moved / (rec.us_per_run * 1e3)
        bw_u = ach_bw / ep.peak_bw_gbs
        ref_w = rec.max_waves_per_simd if rec.max_waves_per_simd is not None else float(ep.max_warps_per_sm)
        w_occ = min(1.0, rec.waves_per_simd / ref_w) if ref_w > 0.0 else 0.0
        spills = rec.spills_s + rec.spills_v
        ar = _arbitration_regime_for_record(rec)
        aw = arb["regimes"][ar]["winner"]
        bns = [nm for c, nm in (
            (spills > 0, "spill_bound"),
            ((rec.waves_per_simd > 0.0 and w_occ < occ_t) or (rec.vgprs >= vgpr_t and w_occ < 0.75), "occupancy_capped"),
            (rec.lds_bytes > lds_t, "lds_limited"),
            (sol.bound_regime == "memory_bound" and bw_u < bw_t, "bw_underperforming"),
            (sol.bound_regime == "compute_bound" and sol.sol_ratio < comp_t, "compute_underperforming"),
            (aw == cpu_prof.name or arb["overall_winner"] == cpu_prof.name, "cpu_fallback_preferred"),
        ) if c]
        gpu_iss = any(b != "cpu_fallback_preferred" for b in bns)
        dec_iss = gpu_iss and rec.n_cols <= 8
        is_mmvq = ("mmvq" in rec.pipeline.lower()) or ("mul_mat_vecq" in rec.pipeline.lower())
        hr, bt = max(0.0, 100.0 - sol.sol_pct), "+".join(bns)
        proposed: List[str] = []
        for cond, hid, rsn, prio in (
            (rec.quant == "q4_0" and gpu_iss, "GGML_VK_DISABLE_Q4_0_SB8=1", f"q4_0_{bt}", 80.0 + hr + (25.0 if "occupancy_capped" in bns else 0.0)),
            (rec.quant == "q6_k" and gpu_iss, "GGML_VK_DISABLE_Q6_K_SB8=1", f"q6_k_{bt}", 78.0 + hr + (20.0 if "occupancy_capped" in bns else 0.0)),
            (dec_iss and ep.fp16_support, "GGML_VK_DISABLE_F16_B_MMV=1", f"decode_f16_b_staging_{bt}", 55.0 + hr + (15.0 if "spill_bound" in bns else 0.0)),
            (gpu_iss and (is_mmvq or (ep.int_dot_product and rec.n_cols <= 8)), "GGML_VK_DISABLE_MMVQ=1", f"mmvq_{bt}", 62.0 + hr + (15.0 if is_mmvq else 0.0)),
            (dec_iss and not is_mmvq and (ep.int_dot_product or ep.fp16_dot2), "GGML_VK_FORCE_MMVQ=1", f"scalar_decode_try_mmvq_{bt}", 50.0 + hr),
            (ep.fp16_dot2 and gpu_iss, "GGML_VK_DISABLE_DOT2=1", f"fp16_dot2_{bt}", 45.0 + hr),
            ("cpu_fallback_preferred" in bns, "cpu_fallback", f"arbitration_{ar}_prefers_{cpu_prof.name}", 120.0 + hr),
        ):
            if cond:
                if hid not in proposed:
                    proposed.append(hid)
                ent = votes.setdefault(hid, {"priority": prio, "pipelines": [], "reasons": []})
                ent["priority"] = max(ent["priority"], prio)
                if rec.pipeline not in ent["pipelines"]:
                    ent["pipelines"].append(rec.pipeline)
                if rsn not in ent["reasons"]:
                    ent["reasons"].append(rsn)
        findings.append(KernelFinding(
            rec.pipeline, rec.op, rec.regime, rec.quant, rec.n_cols, rec.vgprs, rec.sgprs, spills, rec.lds_bytes,
            rec.waves_per_simd, ref_w, w_occ, rec.us_per_run, ach_bw, bw_u, sol.bound_regime, sol.sol_pct,
            sol.headroom_pct, aw, tuple(bns), tuple(proposed),
        ))

    ranked = [
        TuningHypothesis(hid, dict(HYPOTHESIS_SPECS[hid]["env_vars"]), str(HYPOTHESIS_SPECS[hid]["opt_in_override_env"]),
                         str(HYPOTHESIS_SPECS[hid]["target_file"]), str(HYPOTHESIS_SPECS[hid]["backend"]),
                         round(float(inf["priority"]), 4), tuple(inf["pipelines"]), tuple(inf["reasons"]),
                         str(HYPOTHESIS_SPECS[hid]["description"]))
        for hid, inf in sorted(votes.items(), key=lambda kv: (-float(kv[1]["priority"]), kv[0]))
    ]
    return ChipDiagnosis(profile_sha, None if gpu_prof.is_cpu else gpu_prof.name, cpu_prof.name, probe.device_name, str(arb["overall_winner"]), tuple(findings), tuple(ranked))

class _ABBARegimeSampleMethods:
    def __post_init__(self) -> None:
        _strict_str(self.regime, "ABBARegimeSample.regime")  # type: ignore[attr-defined]
        if _strict_str(self.op, "ABBARegimeSample.op") not in ALLOWED_OPS:  # type: ignore[attr-defined]
            raise ValueError(f"ABBARegimeSample.op must be in {sorted(ALLOWED_OPS)}, got {self.op!r}")  # type: ignore[attr-defined]
        _strict_int(self.n_cols, "ABBARegimeSample.n_cols", min_value=1)  # type: ignore[attr-defined]
        object.__setattr__(self, "quant", _strict_str(self.quant, "ABBARegimeSample.quant").strip().lower())  # type: ignore[attr-defined]
        series = [_normalize_float_tuple(getattr(self, k), f"ABBARegimeSample.{k}") for k in ("a1_us", "b1_us", "b2_us", "a2_us")]
        if len({len(s) for s in series}) != 1:
            raise ValueError(f"ABBA series lengths must match for {self.regime}")  # type: ignore[attr-defined]
        for k, s in zip(("a1_us", "b1_us", "b2_us", "a2_us"), series):
            object.__setattr__(self, k, s)
        bm = _strict_non_bool_float(self.bytes_moved, "ABBARegimeSample.bytes_moved", min_value=0.0)  # type: ignore[attr-defined]
        fl = _strict_non_bool_float(self.flops, "ABBARegimeSample.flops", min_value=0.0)  # type: ignore[attr-defined]
        if bm == 0.0 and fl == 0.0:
            raise ValueError("ABBARegimeSample requires bytes_moved > 0 or flops > 0")
        object.__setattr__(self, "bytes_moved", bm)
        object.__setattr__(self, "flops", fl)
        object.__setattr__(self, "weight", _strict_non_bool_float(self.weight, "ABBARegimeSample.weight", exclusive_min=0.0))  # type: ignore[attr-defined]
        for k in ("baseline_vgprs", "candidate_vgprs", "baseline_spills", "candidate_spills"):
            _strict_int(getattr(self, k), f"ABBARegimeSample.{k}", min_value=0)
        for k in ("baseline_waves", "candidate_waves"):
            object.__setattr__(self, k, _strict_non_bool_float(getattr(self, k), f"ABBARegimeSample.{k}", min_value=0.0))

ABBARegimeSample = make_dataclass(
    "ABBARegimeSample",
    [("regime", str), ("op", str), ("n_cols", int), ("quant", str), ("a1_us", Tuple[float, ...]), ("b1_us", Tuple[float, ...]),
     ("b2_us", Tuple[float, ...]), ("a2_us", Tuple[float, ...]), ("bytes_moved", float), ("flops", float), ("weight", float, 1.0),
     ("baseline_vgprs", int, 0), ("candidate_vgprs", int, 0), ("baseline_spills", int, 0), ("candidate_spills", int, 0),
     ("baseline_waves", float, 0.0), ("candidate_waves", float, 0.0)],
    bases=(_ABBARegimeSampleMethods,), frozen=True,
)

class _ABBACandidateSweepMethods:
    def __post_init__(self) -> None:
        _strict_str(self.candidate_id, "ABBACandidateSweep.candidate_id")  # type: ignore[attr-defined]
        _strict_str(self.hypothesis_id, "ABBACandidateSweep.hypothesis_id")  # type: ignore[attr-defined]
        object.__setattr__(self, "env_vars", _strict_env_map(self.env_vars, "ABBACandidateSweep.env_vars"))  # type: ignore[attr-defined]
        object.__setattr__(self, "quant", _strict_str(self.quant, "ABBACandidateSweep.quant").strip().lower())  # type: ignore[attr-defined]
        if isinstance(self.samples, (str, bytes, bytearray)) or not isinstance(self.samples, Sequence) or not self.samples:  # type: ignore[attr-defined]
            raise ValueError("ABBACandidateSweep.samples must be a non-empty sequence")
        seen: set[Tuple[str, str, int, str]] = set()
        for smp in self.samples:  # type: ignore[attr-defined]
            if not isinstance(smp, ABBARegimeSample):
                raise ValueError("ABBACandidateSweep.samples must contain ABBARegimeSample items")
            key = (smp.regime, smp.op, smp.n_cols, smp.quant)
            if key in seen:
                raise ValueError(f"Duplicate ABBA regime key {key!r} in candidate {self.candidate_id!r}")  # type: ignore[attr-defined]
            seen.add(key)
        object.__setattr__(self, "samples", tuple(self.samples))  # type: ignore[attr-defined]
        for k in ("correctness_passed", "correctness_total", "max_allowed_spills"):
            _strict_int(getattr(self, k), f"ABBACandidateSweep.{k}", min_value=0)
        if self.target_island is not None:  # type: ignore[attr-defined]
            _strict_str(self.target_island, "ABBACandidateSweep.target_island")  # type: ignore[attr-defined]
        _strict_bool(self.compiler_ok, "ABBACandidateSweep.compiler_ok")  # type: ignore[attr-defined]

ABBACandidateSweep = make_dataclass(
    "ABBACandidateSweep",
    [("candidate_id", str), ("hypothesis_id", str), ("env_vars", Dict[str, str]), ("quant", str), ("samples", Tuple[Any, ...]),
     ("correctness_passed", int), ("correctness_total", int), ("target_island", Optional[str], None), ("max_allowed_spills", int, 0),
     ("compiler_ok", bool, True), ("cert_status", str, "proved"), ("event_status", str, "proved"),
     ("candidate_spv_bytes", Optional[bytes], None), ("kernel_op", Optional[str], None)],
    bases=(_ABBACandidateSweepMethods,), frozen=True,
)
ABBARegimeResult = make_dataclass(
    "ABBARegimeResult",
    [("regime", str), ("op", str), ("n_cols", int), ("quant", str), ("weight", float), ("pair_count", int),
     ("baseline_mean_us", float), ("candidate_mean_us", float), ("speedup_ratio", float), ("delta_pct", float),
     ("drift_ratio", float), ("baseline_sol", SOLScore), ("candidate_sol", SOLScore), ("baseline_vgprs", int),
     ("candidate_vgprs", int), ("baseline_spills", int), ("candidate_spills", int), ("baseline_waves", float),
     ("candidate_waves", float), ("passed_veto", bool), ("veto_reason", Optional[str])],
    namespace={"to_dict": lambda self: _dc_to_dict(self, "ABBARegimeResult", float_keys=("weight", "baseline_mean_us", "candidate_mean_us", "speedup_ratio", "delta_pct", "drift_ratio", "baseline_waves", "candidate_waves"), obj_keys=("baseline_sol", "candidate_sol"))},
    frozen=True,
)
ABBAEvaluationResult = make_dataclass(
    "ABBAEvaluationResult",
    [("candidate_id", str), ("hypothesis_id", str), ("quant", str), ("target_island", str), ("env_vars", Dict[str, str]),
     ("passed", bool), ("rejection_reasons", Tuple[str, ...]), ("correctness_passed", int), ("correctness_total", int),
     ("max_candidate_spills", int), ("max_allowed_spills", int), ("weighted_geomean_speedup", float),
     ("weighted_baseline_sol_pct", float), ("weighted_candidate_sol_pct", float), ("min_regime_speedup", float),
     ("max_drift_ratio", float), ("regime_results", Tuple[Any, ...])],
    namespace={"to_dict": lambda self: _dc_to_dict(self, "ABBAEvaluationResult", float_keys=("weighted_geomean_speedup", "weighted_baseline_sol_pct", "weighted_candidate_sol_pct", "min_regime_speedup", "max_drift_ratio"), list_keys=("rejection_reasons",), obj_list_keys=("regime_results",))},
    frozen=True,
)

def evaluate_abba_sweep(
    sweep: Any, profile: DeviceProfile, *,
    per_regime_veto_floor: float = 0.90, min_geomean_uplift: float = 1.02, max_drift_ratio: float = 0.25,
) -> Any:
    if not isinstance(sweep, ABBACandidateSweep) or not isinstance(profile, DeviceProfile):
        raise ValueError("evaluate_abba_sweep requires (ABBACandidateSweep, DeviceProfile)")
    vf = _strict_non_bool_float(per_regime_veto_floor, "per_regime_veto_floor", exclusive_min=0.0, max_value=1.0)
    uf = _strict_non_bool_float(min_geomean_uplift, "min_geomean_uplift", exclusive_min=0.0)
    dc = _strict_non_bool_float(max_drift_ratio, "max_drift_ratio", min_value=0.0)
    reasons = [m for c, m in (
        (sweep.compiler_ok is not True, "compiler_failed"),
        (sweep.correctness_total <= 0 or sweep.correctness_passed != sweep.correctness_total, f"correctness_failed:{sweep.correctness_passed}/{sweep.correctness_total}"),
    ) if c]
    regime_results, speedups, b_sols, c_sols, weights = [], [], [], [], []
    max_spills, max_drift, min_spd = 0, 0.0, None
    for smp in sweep.samples:
        np = len(smp.a1_us)
        bm = sum(0.5 * (smp.a1_us[i] + smp.a2_us[i]) for i in range(np)) / np
        cm = sum(0.5 * (smp.b1_us[i] + smp.b2_us[i]) for i in range(np)) / np
        spd, drift = bm / cm, abs((sum(smp.a2_us) - sum(smp.a1_us)) / np) / bm
        if not (math.isfinite(spd) and math.isfinite(drift)):
            raise ValueError(f"Non-finite ABBA statistic in regime {smp.regime!r}")
        bs, cs = compute_sol_score(bm, smp.bytes_moved, smp.flops, profile), compute_sol_score(cm, smp.bytes_moved, smp.flops, profile)
        vmsgs = [m for c, m in (
            (smp.candidate_spills > sweep.max_allowed_spills, f"spills_exceeded:{smp.regime}:{smp.candidate_spills}>{sweep.max_allowed_spills}"),
            (drift > dc, f"thermal_drift_exceeded:{smp.regime}:{drift:.4f}>{dc:.4f}"),
            (spd < vf, f"regime_veto_regression:{smp.regime}:{spd:.4f}<{vf:.4f}"),
        ) if c]
        reasons.extend(vmsgs)
        max_spills, max_drift, min_spd = max(max_spills, smp.candidate_spills), max(max_drift, drift), (spd if min_spd is None else min(min_spd, spd))
        speedups.append(spd)
        b_sols.append(bs.sol_pct)
        c_sols.append(cs.sol_pct)
        weights.append(smp.weight)
        regime_results.append(ABBARegimeResult(
            smp.regime, smp.op, smp.n_cols, smp.quant, smp.weight, np, bm, cm, spd, (spd - 1.0) * 100.0, drift,
            bs, cs, smp.baseline_vgprs, smp.candidate_vgprs, smp.baseline_spills, smp.candidate_spills,
            smp.baseline_waves, smp.candidate_waves, not vmsgs, ";".join(vmsgs) if vmsgs else None,
        ))
    gm = _geomean(speedups, weights)
    if gm < uf:
        reasons.append(f"insufficient_geomean_uplift:{gm:.4f}<{uf:.4f}")
    return ABBAEvaluationResult(
        sweep.candidate_id, sweep.hypothesis_id, sweep.quant, sweep.target_island or profile.name,
        dict(sweep.env_vars), not reasons, tuple(dict.fromkeys(reasons)), sweep.correctness_passed,
        sweep.correctness_total, max_spills, sweep.max_allowed_spills, gm, _geomean(b_sols, weights),
        _geomean(c_sols, weights), 0.0 if min_spd is None else min_spd, max_drift, tuple(regime_results),
    )

GateRecommendation = make_dataclass(
    "GateRecommendation",
    [("candidate_id", str), ("hypothesis_id", str), ("target_island", str), ("quant", str), ("target_file", str),
     ("env_vars", Dict[str, str]), ("opt_in_override_env", str), ("weighted_geomean_speedup", float),
     ("min_regime_speedup", float), ("baseline_sol_pct", float), ("candidate_sol_pct", float),
     ("vgpr_delta", int), ("wave_delta", float), ("capability_predicate", Dict[str, Any])],
    namespace={"to_dict": lambda self: _dc_to_dict(self, "GateRecommendation", float_keys=("weighted_geomean_speedup", "min_regime_speedup", "baseline_sol_pct", "candidate_sol_pct", "wave_delta"))},
    frozen=True,
)

def _expected_override_and_target(hypothesis_id: str, env_vars: Mapping[str, str]) -> Tuple[str, str]:
    if (spec := HYPOTHESIS_SPECS.get(hypothesis_id)) is not None:
        return str(spec["opt_in_override_env"]), str(spec["target_file"])
    if env_vars.get("SANDRUNE_BACKEND") == "cpu_fallback":
        return "SANDRUNE_FORCE_GPU=1", "tools/sandrune/sandrune"
    k0 = sorted(env_vars)[0]
    ov = k0.replace("_DISABLE_", "_FORCE_", 1) + "=1" if "_DISABLE_" in k0 else (k0.replace("_FORCE_", "_DISABLE_", 1) + "=1" if "_FORCE_" in k0 else f"SANDRUNE_OVERRIDE_{k0}=0")
    return ov, _CPP_VK

def _build_capability_predicate(gpu_prof: DeviceProfile, probe: Any, cpu_prof: DeviceProfile, target_island: str) -> Dict[str, Any]:
    if target_island == cpu_prof.name:
        return {
            "backend": "cpu", "cpu_isa": probe.cpu_isa, "cpu_cores": probe.cpu_cores,
            "cpu_peak_bw_gbs": float(probe.cpu_peak_bw_gbs), "gpu_vendor_id": f"0x{probe.vulkan_vendor_id:04x}",
            "gpu_peak_bw_gbs": float(probe.peak_bw_gbs),
            "cpp_guard_expr": f"backend == CPU && cpu_isa == {probe.cpu_isa} && gpu_peak_bw_gbs <= {probe.peak_bw_gbs:.2f}",
        }
    return {
        "backend": "vulkan", "vulkan_vendor_id": f"0x{gpu_prof.vulkan_vendor_id:04x}", "driver_name": probe.driver_name,
        "warp_size": gpu_prof.warp_size, "coopmat_support": gpu_prof.coopmat_support, "fp16_dot2": gpu_prof.fp16_dot2,
        "int_dot_product": gpu_prof.int_dot_product, "max_warps_per_sm": gpu_prof.max_warps_per_sm, "peak_bw_gbs": float(gpu_prof.peak_bw_gbs),
        "cpp_guard_expr": f"device->vendor_id == 0x{gpu_prof.vulkan_vendor_id:04x} && device->subgroup_size == {gpu_prof.warp_size} && device->fp16_dot2 == {str(gpu_prof.fp16_dot2).lower()} && device->coopmat == {str(gpu_prof.coopmat_support).lower()} && device->int_dot == {str(gpu_prof.int_dot_product).lower()}",
    }

def _resolve_sweep_island(sweep: Any, gpu_prof: DeviceProfile, cpu_prof: DeviceProfile) -> Tuple[str, DeviceProfile]:
    auth = {cpu_prof.name: cpu_prof, **({} if gpu_prof.is_cpu else {gpu_prof.name: gpu_prof})}
    if sweep.target_island is not None:
        if sweep.target_island not in auth:
            raise ValueError(f"Unauthorized target_island {sweep.target_island!r} for {sweep.candidate_id!r}; expected one of {sorted(auth)}")
        return sweep.target_island, auth[sweep.target_island]
    is_cpu = sweep.hypothesis_id == "cpu_fallback" or sweep.env_vars.get("SANDRUNE_BACKEND") == "cpu_fallback"
    return (cpu_prof.name, cpu_prof) if (is_cpu or gpu_prof.is_cpu) else (gpu_prof.name, gpu_prof)

def run_unseen_chip_autotune(
    sealed_profile: Mapping[str, Any], prof_records: Union[str, Sequence[Union[Any, Mapping[str, Any]]]],
    candidate_sweeps: Sequence[Any], *, per_regime_veto_floor: float = 0.90, min_geomean_uplift: float = 1.02,
    max_drift_ratio: float = 0.25, capacity_per_island: int = 5, seed: int = 20261214,
) -> Tuple[Dict[str, Any], BootstrapIslandEvolutionDB]:
    cap, seed_i = _strict_int(capacity_per_island, "capacity_per_island", min_value=1), _strict_int(seed, "seed")
    vf = _strict_non_bool_float(per_regime_veto_floor, "per_regime_veto_floor", exclusive_min=0.0, max_value=1.0)
    uf = _strict_non_bool_float(min_geomean_uplift, "min_geomean_uplift", exclusive_min=0.0)
    dc = _strict_non_bool_float(max_drift_ratio, "max_drift_ratio", min_value=0.0)
    if isinstance(candidate_sweeps, (str, bytes, bytearray)) or not isinstance(candidate_sweeps, Sequence) or not candidate_sweeps:
        raise ValueError("candidate_sweeps must be a non-empty sequence of ABBACandidateSweep")

    gpu_prof, cpu_prof, probe, _arb = verify_sealed_profile(sealed_profile)
    profile_sha = _strict_str(sealed_profile["profile_sha256"], "profile_sha256")
    diagnosis = diagnose_unseen_chip(sealed_profile, prof_records)
    db = build_bootstrap_evolution_db(sealed_profile, capacity_per_island=cap, seed=seed_i)
    seen_cids, evaluations, eval_by_cid, admitted_ids, rejected_ids = set(), [], {}, [], []

    for idx, raw in enumerate(candidate_sweeps):
        if not isinstance(raw, ABBACandidateSweep) or raw.candidate_id in seen_cids:
            raise ValueError(f"Invalid or duplicate candidate_sweeps[{idx}]")
        seen_cids.add(raw.candidate_id)
        t_isl, t_prof = _resolve_sweep_island(raw, gpu_prof, cpu_prof)
        bound = replace(raw, target_island=t_isl)
        ev = evaluate_abba_sweep(bound, t_prof, per_regime_veto_floor=vf, min_geomean_uplift=uf, max_drift_ratio=dc)

        spv_rej, eff_cert, eff_event = [], str(bound.cert_status), str(bound.event_status)
        eff_op = bound.kernel_op
        if eff_op is None and bound.samples and (so := str(bound.samples[0].op).strip().lower()) in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq", "mul_mat_vecq", "mul_mat_vec_fp"):
            eff_op = so
        if not bound.candidate_spv_bytes:
            eff_cert = eff_event = "unresolved"
            spv_rej.append("missing_candidate_spv_bytes")
        else:
            spv_ok, spv_rsns = validate_matmul_spirv_semantics(bound.candidate_spv_bytes, op=eff_op)
            if not spv_ok:
                eff_cert = eff_event = "unresolved"
                spv_rej.extend(f"spv_semantic_failed:{r}" for r in spv_rsns)
        if eff_cert != "proved":
            spv_rej.append(f"cert_status_not_proved:{eff_cert}")
        if eff_event != "proved":
            spv_rej.append(f"event_status_not_proved:{eff_event}")
        if spv_rej:
            ev = replace(ev, passed=False, rejection_reasons=tuple(dict.fromkeys([*ev.rejection_reasons, *spv_rej])))

        evaluations.append(ev)
        eval_by_cid[ev.candidate_id] = ev
        shape_regime = f"autotune_{ev.quant}"
        if ev.passed:
            cand = sandrune_evolve.Candidate(
                candidate_id=ev.candidate_id, island=t_isl, shape_regime=shape_regime, kernel_family=f"dispatch_toggle_{ev.hypothesis_id}",
                metrics={"island_score": float(ev.weighted_candidate_sol_pct), "aggregate_score": float(ev.weighted_candidate_sol_pct), "geomean_speedup": float(ev.weighted_geomean_speedup), "min_regime_speedup": float(ev.min_regime_speedup), "baseline_sol_pct": float(ev.weighted_baseline_sol_pct)},
                cert_status=eff_cert, event_status=eff_event, compiler_ok=bool(bound.compiler_ok),
                numerical_pass=bool(ev.correctness_total > 0 and ev.correctness_passed == ev.correctness_total),
                spills=int(ev.max_candidate_spills), max_allowed_spills=int(ev.max_allowed_spills),
                non_regression_pass=bool(ev.min_regime_speedup >= vf),
                lineage={"source": "auto_tune", "profile_sha256": profile_sha, "hypothesis_id": ev.hypothesis_id, "env_vars": dict(ev.env_vars)},
                diagnostics={"profile_name": t_prof.name, "correctness_passed": ev.correctness_passed, "correctness_total": ev.correctness_total, "max_drift_ratio": float(ev.max_drift_ratio)},
            )
            if not (dec := db.add(cand)).eligible:
                raise RuntimeError(f"internal gate mismatch admitting passed sweep {ev.candidate_id!r}: {dec.reasons}")
            admitted_ids.append(ev.candidate_id)
        else:
            db._step += 1
            db.rejected_log.append(sandrune_evolve.GateDecision(ev.candidate_id, t_isl, shape_regime, False, ev.rejection_reasons))
            rejected_ids.append(ev.candidate_id)

    recs = [
        GateRecommendation(
            ev.candidate_id, ev.hypothesis_id, w.island, ev.quant, t_file, dict(ev.env_vars), ov_env,
            ev.weighted_geomean_speedup, ev.min_regime_speedup, ev.weighted_baseline_sol_pct, ev.weighted_candidate_sol_pct,
            ev.regime_results[0].candidate_vgprs - ev.regime_results[0].baseline_vgprs,
            ev.regime_results[0].candidate_waves - ev.regime_results[0].baseline_waves,
            _build_capability_predicate(gpu_prof, probe, cpu_prof, w.island),
        )
        for (_, _), w in sorted(db.slice_winners.items())
        if (ev := eval_by_cid.get(w.candidate_id)) is not None
        for ov_env, t_file in (_expected_override_and_target(ev.hypothesis_id, ev.env_vars),)
    ]
    db_dict = db.to_dict()
    BootstrapIslandEvolutionDB.from_dict(db_dict)
    body = {
        "receipt_version": AUTOTUNE_RECEIPT_VERSION, "profile_sha256": profile_sha,
        "gpu_island": None if gpu_prof.is_cpu else gpu_prof.name, "cpu_island": cpu_prof.name, "target_device_name": probe.device_name,
        "policy": {"per_regime_veto_floor": float(vf), "min_geomean_uplift": float(uf), "max_drift_ratio": float(dc), "capacity_per_island": cap, "seed": seed_i},
        "diagnosis": diagnosis.to_dict(), "evaluations": [e.to_dict() for e in evaluations],
        "admitted_candidate_ids": admitted_ids, "rejected_candidate_ids": rejected_ids,
        "recommendations": [r.to_dict() for r in recs], "evolution_db_sha256": _canonical_sha256(db_dict),
    }
    _assert_all_finite_json(body, "autotune_receipt")
    receipt = {**body, "receipt_sha256": _canonical_sha256(body)}
    verify_autotune_receipt(receipt, sealed_profile=sealed_profile, evolution_db=db)
    return receipt, db

def verify_autotune_receipt(
    receipt: Any, *, sealed_profile: Optional[Mapping[str, Any]] = None, evolution_db: Optional[BootstrapIslandEvolutionDB] = None,
) -> Dict[str, Any]:
    obj = _strict_dict(receipt, "autotune_receipt")
    _assert_all_finite_json(obj, "autotune_receipt")
    req_keys = {"receipt_version", "profile_sha256", "gpu_island", "cpu_island", "target_device_name", "policy", "diagnosis", "evaluations", "admitted_candidate_ids", "rejected_candidate_ids", "recommendations", "evolution_db_sha256", "receipt_sha256"}
    if set(obj) != req_keys:
        raise ValueError(f"autotune_receipt keys mismatch: missing={sorted(req_keys - set(obj))}, extra={sorted(set(obj) - req_keys)}")
    if _strict_str(obj["receipt_version"], "receipt_version") != AUTOTUNE_RECEIPT_VERSION:
        raise ValueError(f"Unsupported receipt_version {obj['receipt_version']!r}")
    for sk in ("profile_sha256", "evolution_db_sha256", "receipt_sha256"):
        if not _is_valid_sha256_hex(_strict_str(obj[sk], sk)):
            raise ValueError(f"{sk} must be 64 lowercase hex characters")
    prof_sha, db_sha, rec_sha = obj["profile_sha256"], obj["evolution_db_sha256"], obj["receipt_sha256"]
    if rec_sha != _canonical_sha256({k: v for k, v in obj.items() if k != "receipt_sha256"}):
        raise ValueError("receipt_sha256 mismatch")

    gpu_isl = None if obj["gpu_island"] is None else _strict_str(obj["gpu_island"], "gpu_island")
    cpu_isl = _strict_str(obj["cpu_island"], "cpu_island")
    _strict_str(obj["target_device_name"], "target_device_name")
    auth_islands = {cpu_isl} | ({gpu_isl} if gpu_isl is not None else set())

    pol = _strict_dict(obj["policy"], "policy")
    if set(pol) != {"per_regime_veto_floor", "min_geomean_uplift", "max_drift_ratio", "capacity_per_island", "seed"}:
        raise ValueError(f"policy keys mismatch: {sorted(pol)}")
    vf, uf, dc = _strict_float_only(pol["per_regime_veto_floor"], "policy.per_regime_veto_floor"), _strict_float_only(pol["min_geomean_uplift"], "policy.min_geomean_uplift"), _strict_float_only(pol["max_drift_ratio"], "policy.max_drift_ratio")
    _strict_int(pol["capacity_per_island"], "policy.capacity_per_island", min_value=1)
    _strict_int(pol["seed"], "policy.seed")
    if _strict_dict(obj["diagnosis"], "diagnosis").get("profile_sha256") != prof_sha:
        raise ValueError("diagnosis.profile_sha256 mismatch")

    if type(obj["evaluations"]) is not list or not obj["evaluations"]:
        raise ValueError("evaluations must be a non-empty list")
    eval_map: Dict[str, Dict[str, Any]] = {}
    for idx, ev_raw in enumerate(obj["evaluations"]):
        ev = _strict_dict(ev_raw, f"evaluations[{idx}]")
        cid = _strict_str(ev.get("candidate_id"), f"evaluations[{idx}].candidate_id")
        if cid in eval_map or _strict_str(ev.get("target_island"), f"evaluations[{idx}].target_island") not in auth_islands:
            raise ValueError(f"Duplicate or unauthorized evaluation {cid!r}")
        passed = _strict_bool(ev.get("passed"), f"evaluations[{idx}].passed")
        rr = ev.get("rejection_reasons")
        if type(rr) is not list or (passed and rr) or (not passed and not rr):
            raise ValueError(f"Invalid rejection_reasons for evaluation {cid!r}")
        cp, ct = _strict_int(ev.get("correctness_passed"), "cp", min_value=0), _strict_int(ev.get("correctness_total"), "ct", min_value=0)
        sm, sa = _strict_int(ev.get("max_candidate_spills"), "sm", min_value=0), _strict_int(ev.get("max_allowed_spills"), "sa", min_value=0)
        gm, ms, dv = _strict_float_only(ev.get("weighted_geomean_speedup"), "gm"), _strict_float_only(ev.get("min_regime_speedup"), "ms"), _strict_float_only(ev.get("max_drift_ratio"), "dv")
        if passed and not (ct > 0 and cp == ct and sm <= sa and dv <= dc and ms >= vf and gm >= uf):
            raise ValueError(f"Inconsistent passed=True evaluation for failing candidate {cid!r}")
        eval_map[cid] = ev

    raw_adm, raw_rej = obj["admitted_candidate_ids"], obj["rejected_candidate_ids"]
    if type(raw_adm) is not list or type(raw_rej) is not list:
        raise ValueError("admitted_candidate_ids and rejected_candidate_ids must be lists")
    adm_set, rej_set = {_strict_str(x, "admitted[]") for x in raw_adm}, {_strict_str(x, "rejected[]") for x in raw_rej}
    if len(adm_set) != len(raw_adm) or len(rej_set) != len(raw_rej) or (adm_set & rej_set) or (adm_set | rej_set) != set(eval_map):
        raise ValueError("admitted/rejected lists invalid or inconsistent with evaluations")
    if any(eval_map[c]["passed"] is not True for c in adm_set) or any(eval_map[c]["passed"] is not False for c in rej_set):
        raise ValueError("admitted/rejected passed-status mismatch")

    if type(obj["recommendations"]) is not list:
        raise ValueError("recommendations must be a list")
    for idx, r_raw in enumerate(obj["recommendations"]):
        rec = _strict_dict(r_raw, f"recommendations[{idx}]")
        rcid = _strict_str(rec.get("candidate_id"), f"recommendations[{idx}].candidate_id")
        r_isl = _strict_str(rec.get("target_island"), f"recommendations[{idx}].target_island")
        if rcid not in adm_set or r_isl not in auth_islands or r_isl != eval_map[rcid]["target_island"]:
            raise ValueError(f"Invalid recommendation {rcid!r}")
        exp_ov, exp_tf = _expected_override_and_target(_strict_str(rec.get("hypothesis_id"), "hid"), _strict_env_map(rec.get("env_vars"), "env_vars"))
        if rec.get("opt_in_override_env") != exp_ov or rec.get("target_file") != exp_tf:
            raise ValueError(f"Recommendation {rcid!r} override/target_file mismatch")

    if sealed_profile is not None:
        s_gpu, s_cpu, _, _ = verify_sealed_profile(sealed_profile)
        if sealed_profile["profile_sha256"] != prof_sha or gpu_isl != (None if s_gpu.is_cpu else s_gpu.name) or cpu_isl != s_cpu.name:
            raise ValueError("receipt mismatches verified sealed_profile")
    if evolution_db is not None:
        if not isinstance(evolution_db, BootstrapIslandEvolutionDB):
            raise ValueError("evolution_db must be BootstrapIslandEvolutionDB")
        db_d = evolution_db.to_dict()
        BootstrapIslandEvolutionDB.from_dict(db_d)
        ret = {c.candidate_id for c in evolution_db.retained_candidates()}
        if evolution_db.sealed_profile_sha256 != prof_sha or _canonical_sha256(db_d) != db_sha or not adm_set.issubset(ret) or (rej_set & ret):
            raise ValueError("evolution_db inconsistent with receipt")
    return dict(obj)

def save_autotune_receipt(path: Union[str, Path], receipt: Mapping[str, Any]) -> Path:
    verify_autotune_receipt(receipt)
    return _atomic_write_json(path, receipt)

def load_autotune_receipt(path: Union[str, Path], *, sealed_profile: Optional[Mapping[str, Any]] = None, evolution_db: Optional[BootstrapIslandEvolutionDB] = None) -> Dict[str, Any]:
    return verify_autotune_receipt(json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_json_constant), sealed_profile=sealed_profile, evolution_db=evolution_db)

def _build_reference_matmul_spv_bytes(tag: int = 1) -> bytes:
    def _sw(t: str) -> Tuple[int, ...]:
        raw = t.encode("utf-8") + b"\x00"
        raw += b"\x00" * ((-len(raw)) % 4)
        return struct.unpack(f"<{len(raw) // 4}I", raw)
    insns = (
        (17, 1), (11, 1, *_sw("GLSL.std.450")), (14, 0, 1), (15, 5, 2, *_sw("main"), 7), (16, 2, 17, 1, 1, 1),
        (71, 7, 11, 28), (71, 20, 2), (71, 23, 34, 0), (71, 23, 33, 0), (71, 24, 34, 0), (71, 24, 33, 1), (71, 25, 34, 0), (71, 25, 33, 2),
        (19, 3), (33, 4, 3), (21, 5, 32, 0), (23, 6, 5, 3), (32, 8, 1, 6), (22, 19, 32), (30, 20, 19), (32, 21, 12, 20), (32, 22, 12, 19),
        (43, 5, 9, 0), (43, 5, 10, int(tag) & 0xFFFFFFFF), (59, 8, 7, 1), (59, 21, 23, 12), (59, 21, 24, 12), (59, 21, 25, 12),
        (54, 3, 2, 0, 4), (248, 11), (198, 5, 12, 9, 10), (65, 22, 26, 23, 9), (61, 19, 27, 26), (65, 22, 28, 24, 9),
        (61, 19, 29, 28), (133, 19, 30, 27, 29), (129, 19, 31, 30, 27), (65, 22, 32, 25, 9), (62, 32, 31), (253,), (56,),
    )
    words = [0x07230203, 0x00010300, 0x000D0000, 33, 0]
    for op, *ops in insns:
        words.extend([((1 + len(ops)) << 16) | (op & 0xFFFF), *ops])
    return struct.pack(f"<{len(words)}I", *words)

def _mk_replay(probe: Any, cpu_arch: str, prof_rows: Sequence[Tuple[Any, ...]], sweep_rows: Sequence[Tuple[Any, ...]]) -> Tuple[Dict[str, Any], Tuple[Any, ...], Tuple[Any, ...]]:
    return (
        seal_runtime_profile(probe, cpu_arch=cpu_arch),
        tuple(ProfRecord(p, vg, sg, ss, sv, lds, wps, us, bm, fl, reg, q, "MUL_MAT", nc, mw) for p, vg, sg, ss, sv, lds, wps, us, bm, fl, reg, q, nc, mw in prof_rows),
        tuple(
            ABBACandidateSweep(
                cid, hid, env, q,
                tuple(ABBARegimeSample(reg, "MUL_MAT", nc, sq, a1, b1, b2, a2, bm, fl, w, bv, cv, bs, cs, bw, cw) for reg, nc, sq, a1, b1, b2, a2, bm, fl, w, bv, cv, bs, cs, bw, cw in smps),
                cp, ct, max_allowed_spills=0, compiler_ok=True,
                candidate_spv_bytes=_build_reference_matmul_spv_bytes(tag=tag) if tag is not None else None,
            )
            for cid, hid, env, q, cp, ct, tag, smps in sweep_rows
        ),
    )

def build_steamdeck_rdna2_replay() -> Tuple[Dict[str, Any], Tuple[Any, ...], Tuple[Any, ...]]:
    probe = RawProbeData(
        device_name="AMD Radeon Graphics (RADV VANGOGH)", vulkan_vendor_id=0x1002, device_type="integrated_gpu",
        driver_name="radv", api_version="1.4.295", max_workgroup_size=1024, min_subgroup_size=32, max_subgroup_size=64,
        warp_size=32, max_shmem_bytes=65536, max_regs_per_thread=256, int_dot_product=True, fp16_dot2=True,
        peak_bw_gbs=88.0, peak_fp16_tflops=1.6, cpu_arch="x86_64", cpu_isa="avx2", cpu_cores=8,
        cpu_peak_bw_gbs=38.0, cpu_peak_fp16_tflops=0.45, notes="Steam Deck RDNA2 (RADV VANGOGH) Run 3/4 replay fixture.",
    )
    return _mk_replay(probe, "avx2", (
        ("mul_mat_vec_q4_0_sb8", 56, 48, 0, 0, 4096, 18.0, 817.62, 33_103_872.0, 117_440_512.0, "decode_n1", "q4_0", 1, 32.0),
        ("mul_mat_vec_q4_0_sb8_c4", 56, 48, 0, 0, 4096, 18.0, 1388.81, 33_243_136.0, 469_762_048.0, "decode_n4", "q4_0", 4, 32.0),
        ("mul_mat_vec_q4_0_sb8_c8", 56, 48, 0, 0, 4096, 18.0, 2456.68, 33_423_360.0, 939_524_096.0, "decode_n8", "q4_0", 8, 32.0),
        ("mul_mm_q4_0_sb8", 64, 56, 0, 0, 16384, 16.0, 46482.85, 70_778_880.0, 60_129_542_144.0, "prefill_n512", "q4_0", 512, 32.0),
    ), (
        ("radv_vangogh_disable_q4_0_sb8", "GGML_VK_DISABLE_Q4_0_SB8=1", {"GGML_VK_DISABLE_Q4_0_SB8": "1"}, "q4_0", 88, 88, 1, (
            ("decode_n1", 1, "q4_0", (816.80, 818.44), (589.10, 590.44), (590.20, 589.34), (818.20, 817.04), 33_103_872.0, 117_440_512.0, 3.0, 56, 32, 0, 0, 18.0, 32.0),
            ("decode_n4", 4, "q4_0", (1388.10, 1389.52), (1502.50, 1503.72), (1503.60, 1502.62), (1389.20, 1388.42), 33_243_136.0, 469_762_048.0, 1.0, 56, 32, 0, 0, 18.0, 32.0),
            ("decode_n8", 8, "q4_0", (2455.90, 2457.46), (2658.70, 2660.12), (2659.90, 2658.92), (2457.10, 2456.26), 33_423_360.0, 939_524_096.0, 1.0, 56, 32, 0, 0, 18.0, 32.0),
            ("prefill_n512", 512, "q4_0", (46460.00, 46505.70), (39750.00, 39782.70), (39780.00, 39752.70), (46495.00, 46470.70), 70_778_880.0, 60_129_542_144.0, 2.0, 64, 40, 0, 0, 16.0, 28.0),
        )),
        ("radv_vangogh_disable_mmvq_regressive", "GGML_VK_DISABLE_MMVQ=1", {"GGML_VK_DISABLE_MMVQ": "1"}, "q4_k", 88, 88, None, (
            ("decode_n1", 1, "q4_k", (720.0, 722.0), (735.0, 738.0), (737.0, 736.0), (721.0, 721.0), 35_651_584.0, 117_440_512.0, 1.0, 40, 44, 0, 0, 28.0, 24.0),
            ("decode_n4", 4, "q4_k", (1120.0, 1122.0), (1640.0, 1644.0), (1642.0, 1642.0), (1121.0, 1121.0), 35_790_848.0, 469_762_048.0, 1.0, 40, 48, 0, 0, 28.0, 20.0),
        )),
        ("radv_vangogh_disable_f16_b_bad_correctness", "GGML_VK_DISABLE_F16_B_MMV=1", {"GGML_VK_DISABLE_F16_B_MMV": "1"}, "q4_0", 87, 88, None, (
            ("decode_n1", 1, "q4_0", (817.0, 818.0), (550.0, 551.0), (550.5, 550.5), (817.5, 817.5), 33_103_872.0, 117_440_512.0, 1.0, 56, 32, 0, 0, 18.0, 32.0),
        )),
    ))

def build_rabbit_r1_mobile_replay() -> Tuple[Dict[str, Any], Tuple[Any, ...], Tuple[Any, ...]]:
    return _mk_replay(get_reference_probe("rabbit_r1_pvr"), "neon", (
        ("mul_mat_vec_q1_0_pc", 48, 32, 0, 2, 8192, 4.0, 4250.0, 16_777_216.0, 134_217_728.0, "decode_n1", "q1_0", 1, 8.0),
    ), (
        ("rabbit_r1_cpu_neon_q1_0_skvp", "cpu_fallback", {"SANDRUNE_BACKEND": "cpu_fallback"}, "q1_0", 48, 48, 2, (
            ("decode_n1", 1, "q1_0", (4240.0, 4260.0), (1960.0, 1970.0), (1965.0, 1965.0), (4255.0, 4245.0), 16_777_216.0, 134_217_728.0, 2.0, 48, 16, 2, 0, 4.0, 8.0),
        )),
        ("rabbit_r1_gpu_spill_reject", "GGML_VK_DISABLE_F16_B_MMV=1", {"GGML_VK_DISABLE_F16_B_MMV": "1"}, "q1_0", 48, 48, None, (
            ("decode_n1", 1, "q1_0", (4240.0, 4260.0), (3600.0, 3610.0), (3605.0, 3605.0), (4250.0, 4250.0), 16_777_216.0, 134_217_728.0, 1.0, 48, 44, 2, 1, 4.0, 4.0),
        )),
    ))

def build_adreno830_mobile_replay() -> Tuple[Dict[str, Any], Tuple[Any, ...], Tuple[Any, ...]]:
    return _mk_replay(get_reference_probe("adreno830"), "neon", (
        ("mul_mat_vecq_q4_k", 72, 48, 0, 1, 12288, 12.0, 920.0, 35_651_584.0, 117_440_512.0, "decode_n1", "q4_k", 1, 32.0),
    ), (
        ("adreno830_disable_mmvq_q4_k", "GGML_VK_DISABLE_MMVQ=1", {"GGML_VK_DISABLE_MMVQ": "1"}, "q4_k", 72, 72, 3, (
            ("decode_n1", 1, "q4_k", (918.0, 922.0), (685.0, 687.0), (686.5, 685.5), (921.0, 919.0), 35_651_584.0, 117_440_512.0, 2.0, 72, 40, 1, 0, 12.0, 24.0),
            ("prefill_n512", 512, "q4_k", (18500.0, 18520.0), (17900.0, 17910.0), (17905.0, 17905.0), (18510.0, 18510.0), 70_778_880.0, 60_129_542_144.0, 1.0, 64, 56, 0, 0, 16.0, 20.0),
        )),
    ))

def run_self_test() -> Dict[str, Any]:
    sd_r, sd_db = run_unseen_chip_autotune(*build_steamdeck_rdna2_replay())
    r1_r, r1_db = run_unseen_chip_autotune(*build_rabbit_r1_mobile_replay())
    a_r, a_db = run_unseen_chip_autotune(*build_adreno830_mobile_replay())
    if sd_r["admitted_candidate_ids"] != ["radv_vangogh_disable_q4_0_sb8"] or len(sd_r["rejected_candidate_ids"]) != 2:
        raise RuntimeError(f"unexpected Steam Deck outcome: {sd_r['admitted_candidate_ids']}")
    if r1_r["admitted_candidate_ids"] != ["rabbit_r1_cpu_neon_q1_0_skvp"] or a_r["admitted_candidate_ids"] != ["adreno830_disable_mmvq_q4_k"]:
        raise RuntimeError("unexpected mobile replay outcome")
    return {
        "self_test": "PASS", "steamdeck_admitted": sd_r["admitted_candidate_ids"],
        "steamdeck_rejected": len(sd_r["rejected_candidate_ids"]),
        "steamdeck_geomean_speedup": round(sd_r["recommendations"][0]["weighted_geomean_speedup"], 4),
        "rabbit_r1_island": r1_r["recommendations"][0]["target_island"],
        "adreno830_island": a_r["recommendations"][0]["target_island"],
        "db_slices": len(sd_db.slice_winners) + len(r1_db.slice_winners) + len(a_db.slice_winners),
    }

def _print_receipt_summary(label: str, receipt: Mapping[str, Any]) -> None:
    print(f"=== {label}: {receipt['target_device_name']} ===")
    print(f"profile_sha256={receipt['profile_sha256'][:16]}... gpu_island={receipt['gpu_island']} cpu_island={receipt['cpu_island']}")
    print(f"admitted={receipt['admitted_candidate_ids']} rejected={receipt['rejected_candidate_ids']}")
    for r in receipt["recommendations"]:
        print(f"  [GATE] quant={r['quant']} island={r['target_island']} geomean={r['weighted_geomean_speedup']:.4f}x (+{((r['weighted_geomean_speedup'] - 1.0) * 100.0):.2f}%) sol={r['baseline_sol_pct']:.1f}%->{r['candidate_sol_pct']:.1f}% vgpr_delta={r['vgpr_delta']} wave_delta={r['wave_delta']:+.1f} override={r['opt_in_override_env']} target={r['target_file']}")

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Unseen-chip autonomous SANDRUNE_PROF diagnosis, ABBA evaluation, and gate receipt builder")
    for flag, kw in (("--replay-steamdeck", {"action": "store_true"}), ("--replay-mobile", {"action": "store_true"}), ("--self-test", {"action": "store_true"}), ("--out-receipt", {"type": str, "default": None}), ("--json", {"action": "store_true"})):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    payload: Dict[str, Any] = {}
    if args.self_test:
        payload["self_test"] = run_self_test()
        if not args.json:
            print(f"[PASS] self-test: {payload['self_test']}")
    if args.replay_steamdeck or (not args.replay_mobile and not args.self_test):
        sd_r, _ = run_unseen_chip_autotune(*build_steamdeck_rdna2_replay())
        payload["steamdeck_rdna2"] = sd_r
        if args.out_receipt:
            save_autotune_receipt(args.out_receipt, sd_r)
        if not args.json:
            _print_receipt_summary("Steam Deck RDNA2", sd_r)
    if args.replay_mobile:
        for k, lbl, fn in (("rabbit_r1_pvr", "Rabbit R1 Edge", build_rabbit_r1_mobile_replay), ("adreno830", "Adreno 830 Mobile", build_adreno830_mobile_replay)):
            payload[k], _ = run_unseen_chip_autotune(*fn())
            if not args.json:
                _print_receipt_summary(lbl, payload[k])
    if args.json:
        print(canonical_json_dumps(payload, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
