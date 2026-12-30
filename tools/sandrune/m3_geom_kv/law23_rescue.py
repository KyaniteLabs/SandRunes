"""Law-23 Type II falsification rescue: selective D4-2b routing + 2-bit FWHT-antipodal residual proofs.

Two geometric KV lines were killed in M3 Phase 1/2 only as *uniform* global knobs or as a 1-bit unstructured QJL
residual (classic Type II defects, not Type I physics walls):

  1. `geom_equil_d4_2b` collapsed the legacy Qwen3-4B 8K NIAH (3/10, Track 2B) when forced onto *every* Key layer,
     although the 4D D4 lattice code has strictly lower S^127 distortion than iso-bpb scalar `SPH2_KV` (34 B / 2.125 bpb).
     `selective_sens_safe_iq4_d4_2b` keeps the measured safe=false components at Equil-IQ4_NL and routes only
     safe=true slices to D4-2b.
  2. `turbo_prod` (dense O(D^2) 1-bit Gaussian QJL residual) injected logit variance and 32,768 extra Pi@Q FMAs per
     head. `turbo_fwht_2b` replaces it with an independently seeded O(D log D) Rademacher-FWHT plus a calibrated
     2-bit antipodal (Beta(D) Lloyd-Max) residual at byte-identical budgets.

This module is deterministic (seeded CPU torch) and provides:
  * synthetic outlier-heavy KV tensors whose per-layer channel RMS max/min ratios and kurtosis match the measured
    legacy Qwen3-4B `wide_v1_qwen3` calibration summary, with reciprocal Q/K channel profiles and `CalibrationCollector`
    equilibration scales (`D_K = (E[K^2]/E[Q^2])^{1/4}`, GM-normalised, clamped to [0.1, 10]);
  * deterministic `<q, k_hat>` RMSE / cosine / softmax attention-KL metrics for codec comparisons;
  * a simulated multi-layer needle-in-a-haystack retrieval chain (36 layers, GQA heads, measured sensitivity map)
    with a fail-closed quality gate / early-abort gauge for the selective D4 rescue;
  * a CLI that writes the full quantitative tables as strict-ASCII JSON (`allow_nan=False`).

Next gate: the embedded Qwen3-4B profile is the retired 2025 fixture that keeps these proofs deterministic. The real
8K NIAH/MCQ task gate on the selective arm must be re-run on the current 2026 frontier dense/hybrid targets
(`eval_m3.MODEL_SPECS`: `dory2_4b` = Dory 2.0-4B swept over `num_loops=1..4`, `gemma4_e4b` = Gemma-4-E4B,
`selfforge_12b` = SelfForge-12B-Dense-Gen8.2, `lfm3` = LFM3-1.7B) before any D4 C++/GLSL work; the measured-profile
loaders below stay pinned to the legacy `wide_v1_qwen3` receipts until those runs land.

Run: `PYTHONPATH=tools/sandrune python3 -m m3_geom_kv.law23_rescue --out rescue_results.json`
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F

from . import HEAD_DIM
from .codecs import (
    SELECTIVE_D4_TIER_BYTES,
    BaseKVCodec,
    IdentityKVCodec,
    build_codec,
    d4_lattice_quant,
    plan_selective_d4_tiers,
    rht_forward,
    spherical_mse_quant,
    turbo_fwht_quant,
    turbo_prod_quant,
)

SELECTIVE_D4_BUDGET_BPB = 3.125  # uniform SPH3_KV tier: the selective plan never costs more than uniform sph3
TIER_CODEC_NAMES: dict[str, str] = {
    "iq4_nl": "equil_sandrune_rot_iq4_nl",
    "sph3": "geom_equil_rht_sph_3b",
    "sph2": "geom_equil_rht_sph_2b",
    "d4_2b": "geom_equil_d4_2b",
}
TIER_BYTES: dict[str, float] = {**{tier: bytes_kv[0] for tier, bytes_kv in SELECTIVE_D4_TIER_BYTES.items()}, "sph2": 34.0, "identity": 256.0}

# Legacy 2025 fixture: measured Qwen3-4B calibration (tools/sandrune/m3_geom_kv/results/wide_v1_qwen3/wide_results.json,
# models.qwen3.calibration_summary.layers): (layer_idx, k_channel_rms_ratio_max_min, k_kurtosis_mean,
# v_channel_rms_ratio_max_min, v_kurtosis_mean). Embedded so the proofs stay deterministic when results are absent.
QWEN3_CALIB_PROFILE: tuple[tuple[int, float, float, float, float], ...] = (
    (0, 345.56, 4.004, 5.53, 4.503), (1, 71.57, 2.828, 4.66, 4.261), (2, 21.07, 3.178, 2.92, 3.783),
    (3, 16.87, 2.758, 3.58, 3.487), (4, 52.69, 2.981, 2.36, 3.754), (5, 85.75, 2.864, 3.40, 3.647),
    (6, 42.56, 2.905, 2.42, 4.122), (7, 16.39, 2.783, 3.67, 3.425), (8, 70.92, 2.889, 2.58, 3.637),
    (9, 14.51, 2.880, 2.63, 3.443), (10, 49.00, 2.877, 2.84, 3.546), (11, 48.79, 2.817, 3.20, 3.500),
    (12, 51.14, 2.823, 3.18, 3.303), (13, 283.42, 2.878, 4.12, 3.856), (14, 55.23, 2.847, 3.53, 3.409),
    (15, 79.83, 2.826, 4.06, 4.547), (16, 164.59, 2.958, 2.93, 6.579), (17, 113.96, 3.063, 3.59, 3.391),
    (18, 75.19, 3.046, 3.20, 8.257), (19, 37.52, 2.944, 3.34, 3.251), (20, 114.28, 3.084, 3.28, 3.231),
    (21, 199.35, 3.024, 3.55, 3.207), (22, 276.15, 2.997, 2.80, 3.334), (23, 306.81, 3.106, 3.04, 3.469),
    (24, 240.73, 3.147, 2.91, 3.598), (25, 356.18, 3.016, 2.77, 3.547), (26, 255.33, 3.249, 2.42, 3.609),
    (27, 456.87, 3.151, 2.57, 3.568), (28, 15.73, 3.015, 2.59, 3.571), (29, 494.09, 3.200, 2.17, 4.218),
    (30, 20.83, 3.035, 3.32, 3.951), (31, 200.07, 3.178, 2.40, 4.247), (32, 20.16, 2.938, 2.34, 4.275),
    (33, 17.85, 3.333, 2.43, 4.721), (34, 19.03, 2.958, 3.75, 4.241), (35, 93.80, 2.894, 3.00, 4.473),
)
# Legacy 2025 fixture: measured Qwen3-4B sensitivity map (results/wide_v1/sensitivity_map_qwen3.json): (layer_idx, delta_kld_k, delta_kld_v).
# Threshold 0.012493 nats -> 18 unsafe Key components, 0 unsafe Value components.
QWEN3_DELTA_KLD: tuple[tuple[int, float, float], ...] = (
    (0, 1.113503, 0.006145), (1, 0.024724, 0.002244), (2, 0.006400, 0.002301), (3, 0.013444, 0.002011),
    (4, 0.013783, 0.002712), (5, 0.067569, 0.002210), (6, 0.016914, 0.003479), (7, 0.021307, 0.002685),
    (8, 0.026128, 0.002690), (9, 0.011389, 0.003259), (10, 0.024104, 0.003118), (11, 0.015933, 0.008275),
    (12, 0.021167, 0.003485), (13, 0.016295, 0.002632), (14, 0.016973, 0.003886), (15, 0.014154, 0.003771),
    (16, 0.011306, 0.002934), (17, 0.009934, 0.002747), (18, 0.012493, 0.002359), (19, 0.012478, 0.002519),
    (20, 0.008427, 0.002176), (21, 0.013021, 0.002274), (22, 0.014035, 0.002606), (23, 0.013017, 0.002582),
    (24, 0.011081, 0.002479), (25, 0.009424, 0.001508), (26, 0.003711, 0.001081), (27, 0.005374, 0.001188),
    (28, 0.007510, 0.001332), (29, 0.005263, 0.000880), (30, 0.009257, 0.001301), (31, 0.005180, 0.000991),
    (32, 0.007112, 0.001016), (33, 0.009009, 0.001182), (34, 0.007661, 0.001471), (35, 0.007322, 0.001553),
)
QWEN3_SAFETY_THRESHOLD = 0.012493


@dataclass(frozen=True)
class LayerProfile:
    layer_idx: int
    k_channel_rms_ratio: float
    k_kurtosis: float
    v_channel_rms_ratio: float
    v_kurtosis: float


@dataclass(frozen=True)
class MeasuredQwen3:
    profiles: tuple[LayerProfile, ...]
    delta_kld: dict[tuple[int, str], float]
    safety_threshold: float

    @property
    def safety(self) -> dict[tuple[int, str], bool]:
        return {k: v < self.safety_threshold for k, v in self.delta_kld.items()}


def load_measured_qwen3(results_dir: Path | None = None) -> MeasuredQwen3:
    """Measured legacy Qwen3-4B (2025 fixture) per-layer calibration, delta-KLD sensitivity and safe map (embedded fallback when results are absent)."""
    profile_rows: tuple[tuple[int, float, float, float, float], ...] = QWEN3_CALIB_PROFILE
    delta_rows: tuple[tuple[int, float, float], ...] = QWEN3_DELTA_KLD
    threshold = QWEN3_SAFETY_THRESHOLD
    if results_dir is not None:
        wide = results_dir / "wide_v1_qwen3" / "wide_results.json"
        smap_path = results_dir / "wide_v1" / "sensitivity_map_qwen3.json"
        if wide.is_file():
            layers = json.loads(wide.read_text(encoding="utf-8"))["models"]["qwen3"]["calibration_summary"]["layers"]
            profile_rows = tuple(
                (int(il), float(c["k_channel_rms_ratio_max_min"]), float(c["k_kurtosis_mean"]), float(c["v_channel_rms_ratio_max_min"]), float(c["v_kurtosis_mean"]))
                for il, c in sorted(layers.items(), key=lambda kv: int(kv[0]))
            )
        if smap_path.is_file():
            comps = json.loads(smap_path.read_text(encoding="utf-8"))
            threshold = float(comps["safety_threshold_delta_kld"])
            by_role = {(int(e["layer_idx"]), str(e["role"]).lower()): float(e["delta_metric"]) for e in comps["components"].values()}
            delta_rows = tuple((il, by_role[(il, "k")], by_role[(il, "v")]) for il in sorted({il for il, _ in by_role}))
    profiles = tuple(LayerProfile(*row) for row in profile_rows)
    delta = {(il, "k"): dk for il, dk, _ in delta_rows}
    delta.update({(il, "v"): dv for il, _, dv in delta_rows})
    return MeasuredQwen3(profiles, delta, threshold)


def channel_profile(n_heads: int, ratio: float, n_hot: int, gen: torch.Generator, head_dim: int = HEAD_DIM) -> torch.Tensor:
    """Per-(head, channel) RMS profile: log-uniform [1, 3] base with `n_hot` massive-activation channels reaching `ratio`."""
    base = torch.exp(torch.rand(n_heads, head_dim, generator=gen) * math.log(3.0))
    hot = torch.zeros(n_heads, head_dim)
    for h in range(n_heads):
        hot[h, torch.randperm(head_dim, generator=gen)[:n_hot]] = 1.0
    prof = base * (1.0 + (max(1.0, float(ratio)) - 1.0) * hot)
    return prof / prof.mean(dim=-1, keepdim=True)


def kurtosis_mixture(x: torch.Tensor, kurtosis: float, gen: torch.Generator, spike: float = 5.0) -> torch.Tensor:
    """Gaussian scale mixture matching a per-element kurtosis > 3 (rare `spike`-x activations); identity near 3."""
    target = max(0.0, float(kurtosis) - 3.0)
    if target <= 0.02:
        return x
    lo, hi = 0.0, 0.5
    for _ in range(60):
        p = 0.5 * (lo + hi)
        excess = 3.0 * ((1.0 - p + p * spike**4) / (1.0 - p + p * spike**2) ** 2 - 1.0)
        if excess < target:
            lo = p
        else:
            hi = p
    return x * torch.where(torch.rand(x.shape, generator=gen) < 0.5 * (lo + hi), spike, 1.0)


@dataclass(frozen=True)
class SyntheticLayer:
    layer_idx: int
    k_raw: torch.Tensor  # [H, T, D] raw post-RoPE keys
    s_k: torch.Tensor  # [H, D] K channel RMS profile
    s_q: torch.Tensor  # [H, D] reciprocal Q channel RMS profile
    d_k: torch.Tensor  # [1, H, 1, D] CalibrationCollector-style equilibration scales
    content: torch.Tensor  # [H, T, D] unit-variance content vectors


def equilibration_scales(k_raw: torch.Tensor, q_sample: torch.Tensor, clamp_min: float = 0.1, clamp_max: float = 10.0) -> torch.Tensor:
    """Exact CalibrationCollector.compute_equilibration_scales D_K on synthetic second moments -> [1, H, 1, D]."""
    rms_k = torch.sqrt((k_raw.float() ** 2).mean(dim=1, keepdim=True).clamp_min(1e-8))
    rms_q = torch.sqrt((q_sample.float() ** 2).mean(dim=1, keepdim=True).clamp_min(1e-8))
    dk = torch.sqrt(rms_k / rms_q)
    gm = torch.exp(torch.log(dk.clamp_min(1e-6)).mean(dim=-1, keepdim=True))
    return torch.clamp(dk / gm, clamp_min, clamp_max).unsqueeze(0).contiguous()


def synthesize_layer(profile: LayerProfile, seq_len: int, n_heads: int, gen: torch.Generator, *, n_hot: int = 3) -> SyntheticLayer:
    """Synthesize one layer's raw keys with the measured channel ratio / kurtosis and the reciprocal Q profile."""
    s_k = channel_profile(n_heads, profile.k_channel_rms_ratio, n_hot, gen)
    s_q = 1.0 / s_k
    s_q = s_q / s_q.mean(dim=-1, keepdim=True)
    content = kurtosis_mixture(torch.randn(n_heads, seq_len, HEAD_DIM, generator=gen), profile.k_kurtosis, gen)
    k_raw = s_k.unsqueeze(1) * content
    q_sample = s_q.unsqueeze(1) * torch.randn(n_heads, seq_len, HEAD_DIM, generator=gen)
    return SyntheticLayer(profile.layer_idx, k_raw, s_k, s_q, equilibration_scales(k_raw, q_sample), content)


def build_tier_codecs() -> dict[str, BaseKVCodec]:
    return {"identity": IdentityKVCodec(), **{tier: build_codec(cname) for tier, cname in TIER_CODEC_NAMES.items()}}


def quantized_keys(codecs: dict[str, BaseKVCodec], tiers: Iterable[str], layers: list[SyntheticLayer]) -> dict[tuple[str, int], torch.Tensor]:
    """Quantize every layer's haystack keys once per tier -> {(tier, layer_idx): k_eff [H, T, D]}."""
    out: dict[tuple[str, int], torch.Tensor] = {}
    for tier in sorted(set(tiers) - {"identity"}):
        codec = codecs[tier]
        for layer in layers:
            codec.calib_scales_k = {layer.layer_idx: layer.d_k}
            out[(tier, layer.layer_idx)] = codec.transform_k(layer.k_raw.unsqueeze(0), layer.layer_idx)[0]
    return out


@torch.no_grad()
def retrieval_queries(layer: SyntheticLayer, needle: int, n_queries: int, rho: float, tau: float, gen: torch.Generator) -> torch.Tensor:
    """Queries whose content is a noisy copy of the needle key (correlation rho), orthogonalised against the needle in the Q.K-weighted inner product and scaled so haystack logits have std tau -> [n_queries, H, D]."""
    w = (layer.s_q * layer.s_k).unsqueeze(0)
    zeta = layer.content[:, needle, :].unsqueeze(0)
    eps = torch.randn(n_queries, layer.s_k.shape[0], HEAD_DIM, generator=gen)
    proj = (w * eps * zeta).sum(dim=-1, keepdim=True) / (w * zeta * zeta).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    q = layer.s_q.unsqueeze(0) * (rho * zeta + math.sqrt(max(0.0, 1.0 - rho * rho)) * (eps - zeta * proj))
    logits = torch.einsum("nhd,htd->nht", q, layer.k_raw) / math.sqrt(float(HEAD_DIM))
    return q / logits.std(dim=-1, keepdim=True).clamp_min(1e-8) * tau


@torch.no_grad()
def scaled_logits(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Scaled attention logits for queries [n, H, D] against keys [H, T, D] -> [H, n, T]."""
    return torch.bmm(q.transpose(0, 1), k.transpose(1, 2)) / math.sqrt(float(HEAD_DIM))


@torch.no_grad()
def slice_metrics(k_raw: torch.Tensor, k_eff: torch.Tensor, q: torch.Tensor) -> dict[str, float]:
    """Scaled-logit RMSE, cosine, MSE and softmax attention KL(p_ref || p_hat) for one K slice on raw-space queries."""
    logits_ref = scaled_logits(q, k_raw)
    logits_hat = scaled_logits(q, k_eff)
    p_ref = torch.softmax(logits_ref, dim=-1)
    p_hat = torch.softmax(logits_hat, dim=-1)
    return {
        "logit_rmse": float(((logits_hat - logits_ref) ** 2).mean().sqrt().item()),
        "attn_kl": float((p_ref * (torch.log(p_ref.clamp_min(1e-30)) - torch.log(p_hat.clamp_min(1e-30)))).sum(dim=-1).mean().item()),
        "cosine": float(F.cosine_similarity(k_eff.float(), k_raw.float(), dim=-1).mean().item()),
        "mse": float(((k_eff.float() - k_raw.float()) ** 2).mean().item()),
    }


def uniform_slot_bpb(attn_layers: list[int]) -> Callable[[dict[int, tuple[str, str]]], float]:
    def _eff(tiers: dict[int, tuple[str, str]]) -> float:
        total = sum(TIER_BYTES[tiers[il][0]] + TIER_BYTES[tiers[il][1]] for il in attn_layers)
        return (total * 8.0) / (len(attn_layers) * 2.0 * HEAD_DIM)
    return _eff


def rescue_schedules(measured: MeasuredQwen3, *, budget_bpb: float = SELECTIVE_D4_BUDGET_BPB) -> dict[str, dict[int, tuple[str, str]]]:
    """Tier maps: identity, uniform Equil-IQ4_NL, uniform D4-2b, uniform SPH2 (iso-bpb), 2-tier and 3-tier selective D4."""
    attn_layers = [p.layer_idx for p in measured.profiles]
    safety, sens = measured.safety, measured.delta_kld
    uniform = lambda tier: {il: (tier, tier) for il in attn_layers}  # noqa: E731
    eff = uniform_slot_bpb(attn_layers)
    two_tier, _ = plan_selective_d4_tiers(safety, attn_layers, effective_bpb=eff, budget_bpb=budget_bpb)
    three_tier, _ = plan_selective_d4_tiers(safety, attn_layers, effective_bpb=eff, budget_bpb=budget_bpb, sensitivity=sens, three_tier=True)
    return {
        "identity": uniform("identity"),
        "equil_iq4_nl": uniform("iq4_nl"),
        "uniform_geom_equil_d4_2b": uniform("d4_2b"),
        "uniform_geom_equil_rht_sph_2b": uniform("sph2"),
        "selective_sens_safe_iq4_d4_2b": two_tier,
        "selective_sens_safe_iq4_sph3_d4_2b": three_tier,
    }


@dataclass(frozen=True)
class NiahConfig:
    seq_len: int = 2048
    n_heads: int = 2
    n_needles: int = 10
    n_queries: int = 4
    rho: float = 0.5
    tau: float = 2.5
    n_hot_channels: int = 3
    seed: int = 20261229
    layers: int = 36


@torch.no_grad()
def simulate_multilayer_niah(config: NiahConfig, measured: MeasuredQwen3, schedules: dict[str, dict[int, tuple[str, str]]]) -> dict[str, Any]:
    """Simulated multi-layer NIAH: the needle must be the head-mean attention argmax at every retrieval-critical layer.

    Retrieval-critical layers are the measured safe=false Key components (the map the selective schedule acts on;
    safe=true layers tolerate Key noise without breaking downstream retrieval, mirroring their sub-threshold
    delta-KLD). Retrieval is driven purely by Key fidelity: every schedule sees the same haystack and queries and
    only the quantised keys differ. Per schedule it reports needle top-1 over critical layers (and over all layers),
    needle score (mean needle attention mass on critical layers), multi-layer attention KL, logit RMSE, cosine and MSE.
    """
    attn_layers = [p.layer_idx for p in measured.profiles][: config.layers]
    critical = [il for il in attn_layers if not measured.safety[(il, "k")]]
    safe_k = [il for il in attn_layers if measured.safety[(il, "k")]]
    gen = torch.Generator().manual_seed(int(config.seed))
    layers = [synthesize_layer(p, config.seq_len, config.n_heads, gen, n_hot=config.n_hot_channels) for p in measured.profiles[: config.layers]]
    k_eff = quantized_keys(build_tier_codecs(), [t for sched in schedules.values() for il in attn_layers for t in sched[il]], layers)
    eff_bpb = uniform_slot_bpb(attn_layers)
    recs = {name: {"needle_ok_critical": [True] * config.n_needles, "needle_ok_all": [True] * config.n_needles, "layer_fail": {il: 0 for il in attn_layers}, "layer_metrics": {il: [] for il in attn_layers}} for name in schedules}
    for needle_idx in range(config.n_needles):
        pos = int(torch.randint(0, config.seq_len, (1,), generator=gen).item())
        for layer in layers:
            il = layer.layer_idx
            q = retrieval_queries(layer, pos, n_queries=config.n_queries, rho=config.rho, tau=config.tau, gen=torch.Generator().manual_seed(config.seed * 1000 + needle_idx * 100 + il))
            logits_ref = scaled_logits(q, layer.k_raw)
            p_ref = torch.softmax(logits_ref, dim=-1)
            log_p_ref = torch.log(p_ref.clamp_min(1e-30))
            ref_mass = float(p_ref.mean(dim=(0, 1))[pos].item())
            for name, sched in schedules.items():
                tier = sched[il][0]
                eff = layer.k_raw if tier == "identity" else k_eff[(tier, il)]
                logits_hat = logits_ref if tier == "identity" else scaled_logits(q, eff)
                p_hat = p_ref if tier == "identity" else torch.softmax(logits_hat, dim=-1)
                p_mean = p_hat.mean(dim=(0, 1))
                hit = int(p_mean.argmax().item() == pos)
                rec = recs[name]
                rec["needle_ok_critical"][needle_idx] &= hit or (il not in critical)
                rec["needle_ok_all"][needle_idx] &= bool(hit)
                rec["layer_fail"][il] += 1 - hit
                m: dict[str, float] = {
                    "logit_rmse": float(((logits_hat - logits_ref) ** 2).mean().sqrt().item()),
                    "attn_kl": float((p_ref * (log_p_ref - torch.log(p_hat.clamp_min(1e-30)))).sum(dim=-1).mean().item()),
                    "cosine": 1.0 if tier == "identity" else float(F.cosine_similarity(eff.float(), layer.k_raw.float(), dim=-1).mean().item()),
                    "mse": 0.0 if tier == "identity" else float(((eff.float() - layer.k_raw.float()) ** 2).mean().item()),
                    "needle_mass": float(p_mean[pos].item()),
                    "ref_needle_mass": ref_mass,
                }
                rec["layer_metrics"][il].append(m)
    results: dict[str, Any] = {
        "config": asdict(config), "n_layers": len(attn_layers), "critical_layers": critical,
        "critical_k_channel_rms_ratios": [next(p.k_channel_rms_ratio for p in measured.profiles if p.layer_idx == il) for il in critical],
        "safety_threshold_delta_kld": measured.safety_threshold, "effective_bpb": {}, "schedules": {},
    }
    mean = lambda vals: sum(vals) / max(1, len(vals))  # noqa: E731
    for name, rec in recs.items():
        crit_m = [m for il in critical for m in rec["layer_metrics"][il]]
        all_m = [m for il in attn_layers for m in rec["layer_metrics"][il]]
        safe_m = [m for il in safe_k for m in rec["layer_metrics"][il]]
        results["effective_bpb"][name] = round(eff_bpb(schedules[name]), 6)
        results["schedules"][name] = {
            "needle_top1_critical": sum(rec["needle_ok_critical"]), "needle_top1_all_layers": sum(rec["needle_ok_all"]),
            "needle_score_critical_mean": mean([m["needle_mass"] for m in crit_m]), "reference_needle_score": mean([m["ref_needle_mass"] for m in crit_m]),
            "critical_layer_misses": sum(rec["layer_fail"][il] for il in critical), "all_layer_misses": sum(rec["layer_fail"].values()),
            "attn_kl_mean": mean([m["attn_kl"] for m in all_m]), "attn_kl_critical_mean": mean([m["attn_kl"] for m in crit_m]),
            "logit_rmse_mean": mean([m["logit_rmse"] for m in all_m]), "logit_rmse_critical_mean": mean([m["logit_rmse"] for m in crit_m]),
            "cosine_mean": mean([m["cosine"] for m in all_m]), "cosine_safe_k_mean": mean([m["cosine"] for m in safe_m]), "mse_safe_k_mean": mean([m["mse"] for m in safe_m]),
            "layer_fail": {str(il): rec["layer_fail"][il] for il in attn_layers},
            "layer_logit_rmse": {str(il): mean([m["logit_rmse"] for m in rec["layer_metrics"][il]]) for il in attn_layers},
            "layer_attn_kl": {str(il): mean([m["attn_kl"] for m in rec["layer_metrics"][il]]) for il in attn_layers},
            "layer_k_tiers": {str(il): schedules[name][il][0] for il in attn_layers},
        }
    return results


def selective_d4_quality_gate(
    niah: dict[str, Any], *, min_retrieval: float = 0.8, max_kl_ratio: float = 0.5, selective: str = "selective_sens_safe_iq4_d4_2b",
    uniform: str = "uniform_geom_equil_d4_2b", iso_bpb: str = "uniform_geom_equil_rht_sph_2b", reference: str = "equil_iq4_nl",
) -> dict[str, Any]:
    """Fail-closed early-abort gauge for the selective D4 rescue on simulated multi-layer NIAH results."""
    sched = niah["schedules"]
    n_needles = int(niah["config"]["n_needles"])
    sel, uni, iso, ref, ident = sched[selective], sched[uniform], sched[iso_bpb], sched[reference], sched["identity"]
    critical = [str(il) for il in niah["critical_layers"]]
    checks = {
        "identity_reference_perfect": ident["needle_top1_critical"] == n_needles and ident["critical_layer_misses"] == 0,
        "uniform_d4_2b_collapsed": uni["needle_top1_critical"] < min_retrieval * n_needles,
        "uniform_iso_bpb_sph2_not_better_than_d4": iso["needle_top1_critical"] <= uni["needle_top1_critical"],
        "selective_retrieval_ge_min": sel["needle_top1_critical"] >= min_retrieval * n_needles,
        "selective_critical_attn_kl_le_ratio_of_uniform": sel["attn_kl_critical_mean"] <= max_kl_ratio * uni["attn_kl_critical_mean"],
        "selective_multilayer_attn_kl_lower_than_uniform": sel["attn_kl_mean"] < uni["attn_kl_mean"],
        "selective_needle_score_higher_than_uniform": sel["needle_score_critical_mean"] > uni["needle_score_critical_mean"] + 0.2,
        "selective_matches_iq4_reference_on_critical_slices": sel["logit_rmse_critical_mean"] <= ref["logit_rmse_critical_mean"] * 1.05,
        "protected_critical_slices_never_worse_than_uniform": all(sel["layer_logit_rmse"][il] <= uni["layer_logit_rmse"][il] + 1e-9 for il in critical),
        "safe_slices_d4_beats_iso_bpb_sph2_cosine": sel["cosine_safe_k_mean"] > iso["cosine_safe_k_mean"],
        "safe_slices_d4_beats_iso_bpb_sph2_mse": sel["mse_safe_k_mean"] < iso["mse_safe_k_mean"],
        "selective_within_budget_bpb": niah["effective_bpb"][selective] <= SELECTIVE_D4_BUDGET_BPB + 1e-6,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return {"passed": not failed, "checks": checks, "abort_reason": None if not failed else "early-abort: " + ", ".join(failed), "uniform_d4_2b_abort": checks["uniform_d4_2b_collapsed"]}


def _kurtosis(t: torch.Tensor) -> float:
    t = t.float()
    return float((t**4).mean() / ((t**2).mean() ** 2))


@torch.no_grad()
def turbo_fwht_dominance(
    measured: MeasuredQwen3, *, layer_indices: Iterable[int] = (0, 5, 2, 30), seq_len: int = 1024, n_heads: int = 2, n_queries: int = 16, seed: int = 20261229,
) -> dict[str, Any]:
    """Iso-bpb `<q, k_hat>` RMSE / cosine / attention-KL table: turbo_fwht_2b vs 1-bit QJL turbo_prod on measured-profile keys."""
    gen = torch.Generator().manual_seed(int(seed))
    codec_names = (
        "geom_rht_turbo_prod_3b", "geom_rht_turbo_fwht_2b", "geom_rht_turbo_prod_4b", "geom_rht_turbo_fwht_3b",
        "geom_equil_turbo_prod_3b", "geom_equil_turbo_fwht_2b", "geom_rht_spherical_3b", "geom_rht_spherical_2b",
    )
    codecs = {n: build_codec(n) for n in codec_names}
    acc: dict[str, list[dict[str, float]]] = {n: [] for n in codec_names}
    rot_stats: list[dict[str, float]] = []
    for il in layer_indices:
        prof = next(p for p in measured.profiles if p.layer_idx == il)
        layer = synthesize_layer(prof, seq_len, n_heads, gen)
        k4 = layer.k_raw.unsqueeze(0)
        needle = int(torch.randint(0, seq_len, (1,), generator=gen))
        q = torch.cat([
            retrieval_queries(layer, needle=needle, n_queries=n_queries // 2, rho=0.0, tau=2.5, gen=gen),
            retrieval_queries(layer, needle=needle, n_queries=n_queries // 2, rho=0.6, tau=2.5, gen=gen),
        ], dim=0)
        for name, codec in codecs.items():
            if name.startswith("geom_equil_"):
                codec.calib_scales_k = {il: layer.d_k}
            acc[name].append(slice_metrics(layer.k_raw, codec.transform_k(k4, il)[0], q))
        res = k4 - spherical_mse_quant(k4, bits=1)
        r_rot, _ = rht_forward(res, layer_idx=il, tag="residual_gauss_probe", block_size=HEAD_DIM)
        rot_stats.append({"layer_idx": il, "k_channel_rms_ratio": prof.k_channel_rms_ratio, "residual_kurtosis_raw": _kurtosis(res), "residual_kurtosis_after_residual_rht": _kurtosis(r_rot)})
    mean = lambda vals: sum(vals) / max(1, len(vals))  # noqa: E731
    table = {name: {**{k: mean([m[k] for m in rows]) for k in rows[0]}, "bytes_k": codecs[name].spec.bytes_k_per_vec, "bytes_v": codecs[name].spec.bytes_v_per_vec, "bpb_avg": codecs[name].spec.bpb_avg} for name, rows in acc.items()}
    prod, fwht = table["geom_rht_turbo_prod_3b"], table["geom_rht_turbo_fwht_2b"]
    prod4, fwht3 = table["geom_rht_turbo_prod_4b"], table["geom_rht_turbo_fwht_3b"]
    eq_prod, eq_fwht = table["geom_equil_turbo_prod_3b"], table["geom_equil_turbo_fwht_2b"]
    checks = {
        "iso_bpb_bytes_match": (fwht["bytes_k"], fwht["bytes_v"]) == (prod["bytes_k"], prod["bytes_v"]) and (fwht3["bytes_k"], fwht3["bytes_v"]) == (prod4["bytes_k"], prod4["bytes_v"]) and (eq_fwht["bytes_k"], eq_fwht["bytes_v"]) == (eq_prod["bytes_k"], eq_prod["bytes_v"]),
        "rht_ip_rmse_lower": fwht["logit_rmse"] < prod["logit_rmse"],
        "rht_cosine_higher": fwht["cosine"] > prod["cosine"],
        "rht_attn_kl_lower": fwht["attn_kl"] < prod["attn_kl"],
        "rht_3b_ip_rmse_lower": fwht3["logit_rmse"] < prod4["logit_rmse"],
        "equil_ip_rmse_lower": eq_fwht["logit_rmse"] < eq_prod["logit_rmse"],
        "equil_cosine_higher": eq_fwht["cosine"] > eq_prod["cosine"],
        "equil_attn_kl_lower": eq_fwht["attn_kl"] < eq_prod["attn_kl"],
        "residual_rht_gaussianises": all(s["residual_kurtosis_after_residual_rht"] < s["residual_kurtosis_raw"] for s in rot_stats),
    }
    return {"layer_indices": list(layer_indices), "seq_len": seq_len, "n_heads": n_heads, "n_queries": n_queries, "table": table, "rotation_stats": rot_stats, "checks": checks, "passed": all(checks.values())}


@torch.no_grad()
def spherical_iso_bpb_distortion(n_samples: int = 8192, seed: int = 20261229) -> dict[str, Any]:
    """Strict S^127 distortion dominance of D4-2b over scalar 2-bit Beta(128) Lloyd-Max at byte-identical 34 B."""
    g = torch.randn(n_samples, HEAD_DIM, generator=torch.Generator().manual_seed(seed))
    u = g / torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    d4_hat = d4_lattice_quant(u, bits=2)
    sph_hat = spherical_mse_quant(u, bits=2)
    res: dict[str, Any] = {
        "n_samples": n_samples, "bytes_per_vec": 34.0, "bpb": 2.125,
        "d4_2b_mse": float(((u - d4_hat) ** 2).mean().item()), "sph2_mse": float(((u - sph_hat) ** 2).mean().item()),
        "d4_2b_cosine": float(F.cosine_similarity(d4_hat, u, dim=-1).mean().item()), "sph2_cosine": float(F.cosine_similarity(sph_hat, u, dim=-1).mean().item()),
        "d4_2b_inner_product_retention": float((u * d4_hat).sum(-1).mean().item()), "sph2_inner_product_retention": float((u * sph_hat).sum(-1).mean().item()),
    }
    res["checks"] = {
        "d4_mse_strictly_lower": res["d4_2b_mse"] < res["sph2_mse"],
        "d4_cosine_strictly_higher": res["d4_2b_cosine"] > res["sph2_cosine"],
        "d4_inner_product_retention_higher": res["d4_2b_inner_product_retention"] > res["sph2_inner_product_retention"],
    }
    res["passed"] = all(res["checks"].values())
    return res


@torch.no_grad()
def turbo_fwht_unbiasedness(n_vectors: int = 2048, seed: int = 20261229) -> dict[str, Any]:
    """Aligned-query inner-product shrinkage: 1-bit base vs turbo_prod (QJL) vs turbo_fwht_2b on unit-norm rotated keys."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(1, 1, n_vectors, HEAD_DIM, generator=g)
    y = y / torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    base = spherical_mse_quant(y, bits=1)
    variants = {"sph1_base_only": base, "turbo_prod_2b_qjl": turbo_prod_quant(y, bits=2, layer_idx=0, tag="unb"), "turbo_fwht_2b": turbo_fwht_quant(y, bits=2, layer_idx=0, tag="unb")}
    q_rand = torch.randn(1, 1, n_vectors, HEAD_DIM, generator=g)
    table: dict[str, dict[str, float]] = {}
    for name, rec in variants.items():
        ip_true, ip_hat = (y * y).sum(-1), (rec * y).sum(-1)
        ip_true_r, ip_hat_r = (q_rand * y).sum(-1), (q_rand * rec).sum(-1)
        table[name] = {
            "aligned_bias": float((ip_hat - ip_true).mean().item()), "aligned_rmse": float(((ip_hat - ip_true) ** 2).mean().sqrt().item()),
            "random_q_bias": float((ip_hat_r - ip_true_r).mean().item()), "random_q_rmse": float(((ip_hat_r - ip_true_r) ** 2).mean().sqrt().item()),
            "mse": float(((rec - y) ** 2).mean().item()), "cosine": float(F.cosine_similarity(rec, y, dim=-1).mean().item()),
        }
    base_shrink = abs(table["sph1_base_only"]["aligned_bias"])
    checks = {
        "fwht_aligned_shrinkage_under_5pct_of_base": abs(table["turbo_fwht_2b"]["aligned_bias"]) < 0.05 * base_shrink,
        "fwht_random_q_rmse_under_half_of_base": table["turbo_fwht_2b"]["random_q_rmse"] < 0.5 * table["sph1_base_only"]["random_q_rmse"],
        "fwht_random_q_rmse_lower_than_qjl": table["turbo_fwht_2b"]["random_q_rmse"] < table["turbo_prod_2b_qjl"]["random_q_rmse"],
        "fwht_mse_lower_than_qjl_at_iso_bpb": table["turbo_fwht_2b"]["mse"] < table["turbo_prod_2b_qjl"]["mse"],
    }
    return {"table": table, "checks": checks, "passed": all(checks.values())}


def run_all(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(int(args.seed))
    measured = load_measured_qwen3(Path(args.results_dir) if args.results_dir else None)
    schedules = rescue_schedules(measured)
    niah = simulate_multilayer_niah(NiahConfig(seq_len=args.seq_len, n_needles=args.needles, seed=args.seed), measured, schedules)
    niah["quality_gate"] = selective_d4_quality_gate(niah)
    return {
        "law23_typeII_rescue": {
            "model_profile": f"Qwen/Qwen3-4B wide_v1_qwen3 calibration ({len(measured.profiles)} layers, {len(niah['critical_layers'])} unsafe Key components, {sum(1 for (il, r), s in measured.safety.items() if r == 'v' and not s)} unsafe Value components)",
            "niah": niah,
            "spherical_iso_bpb": spherical_iso_bpb_distortion(),
            "turbo_fwht_unbiasedness": turbo_fwht_unbiasedness(),
            "turbo_fwht_dominance": turbo_fwht_dominance(measured, seq_len=min(args.seq_len, 1024), seed=args.seed),
        }
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Law-23 Type II rescue proofs: selective D4-2b routing and 2-bit FWHT-antipodal residual KV.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--needles", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--results-dir", type=Path, default=None, help="m3_geom_kv/results directory (defaults to the embedded measured profile)")
    args = ap.parse_args(argv)
    report = run_all(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    gate = report["law23_typeII_rescue"]["niah"]["quality_gate"]
    print(f"[law23] niah quality_gate passed={gate['passed']} uniform_d4_abort={gate['uniform_d4_2b_abort']} -> {args.out}")
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
