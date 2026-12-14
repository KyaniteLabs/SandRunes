"""Sandrune-Evolve: GF(2) linear memory-layout & constrained MAP-Elites auto-kernel engine."""

import importlib

from .bootstrap import (
    PROBE_VERSION,
    PROFILE_VERSION,
    REFERENCE_PROBES,
    RawProbeData,
    arbitrate_cpu_fallback,
    get_reference_probe,
    load_probe_json,
    load_sealed_profile,
    probe_host_device,
    run_bootstrap,
    save_sealed_profile,
    seal_runtime_profile,
    synthesize_cpu_fallback_profile,
    synthesize_device_profile,
    verify_sealed_profile,
)
from .device_profiles import (
    DEVICE_PROFILES,
    DeviceProfile,
    OccupancyEstimate,
    compute_occupancy,
    get_device_profile,
)
from .gf2_layout import (
    CuTeSwizzle,
    GeneralShearGF2,
    GF2Matrix,
    TileFragSwizzleGF2,
    WarpLanePermGF2,
    enumerate_gf2_candidates,
    simulate_coalesced_uvec4,
    simulate_shmem_bank_conflicts,
    verify_layout_bijection_and_bounds,
)
from .kernel_space import (
    KernelGenome,
    baseline_genome,
    crossover,
    is_falsified_on_device,
    mutate,
    sample_random_genome,
)
from .unified_gate import (
    AdmissionVerdict,
    BootstrapEligibilityGate,
    BootstrapIslandEvolutionDB,
    SOLScore,
    admit_evolved_candidate,
    build_bootstrap_evolution_db,
    compute_sol_score,
)

_AUTO_TUNE_EXPORTS = frozenset({
    "AUTOTUNE_RECEIPT_VERSION",
    "ABBACandidateSweep",
    "ABBAEvaluationResult",
    "ABBARegimeResult",
    "ABBARegimeSample",
    "ChipDiagnosis",
    "GateRecommendation",
    "KernelFinding",
    "ProfRecord",
    "TuningHypothesis",
    "build_adreno830_mobile_replay",
    "build_rabbit_r1_mobile_replay",
    "build_steamdeck_rdna2_replay",
    "diagnose_unseen_chip",
    "evaluate_abba_sweep",
    "load_autotune_receipt",
    "parse_prof_records",
    "run_unseen_chip_autotune",
    "save_autotune_receipt",
    "verify_autotune_receipt",
})


def __getattr__(name: str):
    if name in _AUTO_TUNE_EXPORTS:
        mod = importlib.import_module(".auto_tune", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PROBE_VERSION",
    "PROFILE_VERSION",
    "REFERENCE_PROBES",
    "RawProbeData",
    "arbitrate_cpu_fallback",
    "get_reference_probe",
    "load_probe_json",
    "load_sealed_profile",
    "probe_host_device",
    "run_bootstrap",
    "save_sealed_profile",
    "seal_runtime_profile",
    "synthesize_cpu_fallback_profile",
    "synthesize_device_profile",
    "verify_sealed_profile",
    "AdmissionVerdict",
    "BootstrapEligibilityGate",
    "BootstrapIslandEvolutionDB",
    "SOLScore",
    "admit_evolved_candidate",
    "build_bootstrap_evolution_db",
    "compute_sol_score",
    "DEVICE_PROFILES",
    "DeviceProfile",
    "OccupancyEstimate",
    "compute_occupancy",
    "get_device_profile",
    "CuTeSwizzle",
    "GeneralShearGF2",
    "GF2Matrix",
    "TileFragSwizzleGF2",
    "WarpLanePermGF2",
    "enumerate_gf2_candidates",
    "simulate_coalesced_uvec4",
    "simulate_shmem_bank_conflicts",
    "verify_layout_bijection_and_bounds",
    "KernelGenome",
    "baseline_genome",
    "crossover",
    "is_falsified_on_device",
    "mutate",
    "sample_random_genome",
    "AUTOTUNE_RECEIPT_VERSION",
    "ABBACandidateSweep",
    "ABBAEvaluationResult",
    "ABBARegimeResult",
    "ABBARegimeSample",
    "ChipDiagnosis",
    "GateRecommendation",
    "KernelFinding",
    "ProfRecord",
    "TuningHypothesis",
    "build_adreno830_mobile_replay",
    "build_rabbit_r1_mobile_replay",
    "build_steamdeck_rdna2_replay",
    "diagnose_unseen_chip",
    "evaluate_abba_sweep",
    "load_autotune_receipt",
    "parse_prof_records",
    "run_unseen_chip_autotune",
    "save_autotune_receipt",
    "verify_autotune_receipt",
]
