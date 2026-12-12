"""Attention hook, calibration collector, per-head residual probe, and quantized DynamicCache."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.nn as nn

from .codecs import BaseKVCodec, IdentityKVCodec, fwht, rht_forward, rope_nope_indices

try:
    from transformers.cache_utils import DynamicCache
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
except ImportError:  # pragma: no cover - lightweight fallback when running codec-only unit tests
    DynamicCache = object  # type: ignore[assignment,misc]
    ALL_ATTENTION_FUNCTIONS = None  # type: ignore[assignment]


@dataclass
class LayerCalibAccum:
    n_tokens: int = 0
    q2_sum: torch.Tensor | None = None  # [H_kv, D]
    k2_sum: torch.Tensor | None = None  # [H_kv, D]
    v2_sum: torch.Tensor | None = None  # [H_kv, D]
    k4_sum: torch.Tensor | None = None  # [H_kv, D]
    v4_sum: torch.Tensor | None = None  # [H_kv, D]
    k_norm2_sum: torch.Tensor | None = None  # [H_kv]
    v_norm2_sum: torch.Tensor | None = None  # [H_kv]
    wh_dc_energy_k: torch.Tensor | None = None  # [H_kv]
    rht_dc_energy_k: torch.Tensor | None = None  # [H_kv]
    wh_peak_ratio_k: float = 0.0
    rht_peak_ratio_k: float = 0.0
    rope_energy_k: float = 0.0
    nope_energy_k: float = 0.0
    n_batches: int = 0


class CalibrationCollector:
    """Collects per-(layer, kv_head) second/fourth moments, DC-spike, and RoPE/NoPE stats."""

    def __init__(self, partial_rope_layers: set[int] | None = None) -> None:
        self.partial_rope_layers = partial_rope_layers or set()
        self.layers: dict[int, LayerCalibAccum] = {}

    @torch.no_grad()
    def observe(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        # q: [B, H_q, T, D], k/v: [B, H_kv, T, D]
        b, h_kv, t, d = k.shape
        h_q = q.shape[1]
        groups = max(1, h_q // h_kv)
        qf = q.float().reshape(b, h_kv, groups, t, d)
        kf = k.float()
        vf = v.float()

        q2 = (qf * qf).mean(dim=2).sum(dim=(0, 2)).cpu()  # [H_kv, D]
        k2 = (kf * kf).sum(dim=(0, 2)).cpu()
        v2 = (vf * vf).sum(dim=(0, 2)).cpu()
        k4 = (kf.pow(4)).sum(dim=(0, 2)).cpu()
        v4 = (vf.pow(4)).sum(dim=(0, 2)).cpu()

        k_norm2 = (kf * kf).sum(dim=-1).clamp_min(1e-12)  # [B, H_kv, T]
        v_norm2 = (vf * vf).sum(dim=-1).clamp_min(1e-12)

        k_wh = fwht(kf, block_size=d)
        k_rht, _ = rht_forward(kf, layer_idx=layer_idx, tag="calib_probe", block_size=d)

        wh_dc = ((k_wh[..., 0] ** 2) / k_norm2).sum(dim=(0, 2)).cpu()
        rht_dc = ((k_rht[..., 0] ** 2) / k_norm2).sum(dim=(0, 2)).cpu()

        wh_peak = float(((k_wh ** 2).amax(dim=-1) / k_norm2).mean().item())
        rht_peak = float(((k_rht ** 2).amax(dim=-1) / k_norm2).mean().item())

        rope_idx, nope_idx = rope_nope_indices(d, 0.5)
        r_e = float((kf[..., rope_idx] ** 2).sum().item())
        n_e = float((kf[..., nope_idx] ** 2).sum().item())

        acc = self.layers.setdefault(layer_idx, LayerCalibAccum())
        n_tok = b * t
        acc.n_tokens += n_tok
        acc.n_batches += 1
        acc.wh_peak_ratio_k += wh_peak
        acc.rht_peak_ratio_k += rht_peak
        acc.rope_energy_k += r_e
        acc.nope_energy_k += n_e

        if acc.q2_sum is None:
            acc.q2_sum = q2
            acc.k2_sum = k2
            acc.v2_sum = v2
            acc.k4_sum = k4
            acc.v4_sum = v4
            acc.k_norm2_sum = k_norm2.sum(dim=(0, 2)).cpu()
            acc.v_norm2_sum = v_norm2.sum(dim=(0, 2)).cpu()
            acc.wh_dc_energy_k = wh_dc
            acc.rht_dc_energy_k = rht_dc
        else:
            acc.q2_sum += q2
            acc.k2_sum += k2
            acc.v2_sum += v2
            acc.k4_sum += k4
            acc.v4_sum += v4
            acc.k_norm2_sum += k_norm2.sum(dim=(0, 2)).cpu()
            acc.v_norm2_sum += v_norm2.sum(dim=(0, 2)).cpu()
            acc.wh_dc_energy_k += wh_dc
            acc.rht_dc_energy_k += rht_dc

    def compute_equilibration_scales(
        self,
        *,
        clamp_min: float = 0.1,
        clamp_max: float = 10.0,
        rope_commute_k: bool = False,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[str, Any]]:
        """Compute Cauchy-Schwarz optimal per-(layer, kv_head, D) equilibration scales.

        For K inner product <q, k>: D_K = sqrt(RMS(K) / RMS(Q)) (exact (E[K^2]/E[Q^2])^{1/4}).
        Note (qwen3.cpp:102, lfm3.cpp:111): both models apply input-dependent Q/K RMSNorm
        between projection and RoPE, so nonuniform diagonal D_K does NOT commute with RMSNorm
        and cannot fold zero-cost into q_proj/k_proj. Here rope_commute_k=True strictly tests
        paired [j, j+D/2] scales vs unrestricted [D] scales at runtime (unless weights are
        head-shared and folded into q_norm/k_norm). For V MSE: D_V = sqrt(RMS(V)), unit GM.
        """
        scales_k: dict[int, torch.Tensor] = {}
        scales_v: dict[int, torch.Tensor] = {}
        summary: dict[str, Any] = {"layers": {}}

        for il, acc in sorted(self.layers.items()):
            assert acc.q2_sum is not None and acc.k2_sum is not None and acc.v2_sum is not None
            n = float(max(1, acc.n_tokens))
            rms_q = torch.sqrt((acc.q2_sum / n).clamp_min(1e-8))
            rms_k = torch.sqrt((acc.k2_sum / n).clamp_min(1e-8))
            rms_v = torch.sqrt((acc.v2_sum / n).clamp_min(1e-8))

            if rope_commute_k:
                half = rms_k.shape[-1] // 2
                rms_k_pair = torch.sqrt(0.5 * ((acc.k2_sum[..., :half] + acc.k2_sum[..., half:]) / n).clamp_min(1e-8))
                rms_q_pair = torch.sqrt(0.5 * ((acc.q2_sum[..., :half] + acc.q2_sum[..., half:]) / n).clamp_min(1e-8))
                dk_half = torch.sqrt(rms_k_pair / rms_q_pair)
                dk = torch.cat([dk_half, dk_half], dim=-1)
            else:
                dk = torch.sqrt(rms_k / rms_q)

            # Normalize geometric mean per head to keep norm centered near 1.0, then clamp.
            gm_k = torch.exp(torch.log(dk.clamp_min(1e-6)).mean(dim=-1, keepdim=True))
            dk = torch.clamp(dk / gm_k, clamp_min, clamp_max)

            dv = torch.sqrt(rms_v)
            gm_v = torch.exp(torch.log(dv.clamp_min(1e-6)).mean(dim=-1, keepdim=True))
            dv = torch.clamp(dv / gm_v, clamp_min, clamp_max)

            # Shape [1, H_kv, 1, D] for broadcasting against [B, H_kv, T, D]
            scales_k[il] = dk.unsqueeze(0).unsqueeze(2).contiguous()
            scales_v[il] = dv.unsqueeze(0).unsqueeze(2).contiguous()

            kurt_k = float((((acc.k4_sum / n) / ((acc.k2_sum / n).clamp_min(1e-12) ** 2))).mean().item())
            kurt_v = float((((acc.v4_sum / n) / ((acc.v2_sum / n).clamp_min(1e-12) ** 2))).mean().item())
            wh_dc_mean = float((acc.wh_dc_energy_k / n).mean().item())
            rht_dc_mean = float((acc.rht_dc_energy_k / n).mean().item())
            tot_e = max(1e-12, acc.rope_energy_k + acc.nope_energy_k)
            summary["layers"][str(il)] = {
                "n_tokens": acc.n_tokens,
                "k_channel_rms_ratio_max_min": float((rms_k.max(dim=-1).values / rms_k.min(dim=-1).values.clamp_min(1e-8)).mean().item()),
                "v_channel_rms_ratio_max_min": float((rms_v.max(dim=-1).values / rms_v.min(dim=-1).values.clamp_min(1e-8)).mean().item()),
                "k_kurtosis_mean": kurt_k,
                "v_kurtosis_mean": kurt_v,
                "wh_dc_energy_frac": wh_dc_mean,
                "rht_dc_energy_frac": rht_dc_mean,
                "wh_peak_energy_frac": acc.wh_peak_ratio_k / max(1, acc.n_batches),
                "rht_peak_energy_frac": acc.rht_peak_ratio_k / max(1, acc.n_batches),
                "rope_energy_frac": acc.rope_energy_k / tot_e,
                "nope_energy_frac": acc.nope_energy_k / tot_e,
                "is_partial_rope_layer": il in self.partial_rope_layers,
            }

        return scales_k, scales_v, summary


@dataclass
class HeadProbeResult:
    # per layer_idx -> per kv_head stats
    layer_head_k_logit_rmse: dict[int, list[float]] = field(default_factory=dict)
    layer_head_v_rmse: dict[int, list[float]] = field(default_factory=dict)


@dataclass
class HookRuntimeState:
    enabled: bool = False
    codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]] = field(default_factory=dict)
    default_codecs: tuple[BaseKVCodec, BaseKVCodec] = field(default_factory=lambda: (IdentityKVCodec(), IdentityKVCodec()))
    calib_collector: CalibrationCollector | None = None
    probe_result: HeadProbeResult | None = None
    probe_query_slice: int = 64


_ACTIVE_STATE = HookRuntimeState()
_ORIG_SDPA_FN: Any = None


def _ensure_orig_sdpa() -> Any:
    global _ORIG_SDPA_FN
    if ALL_ATTENTION_FUNCTIONS is None:  # pragma: no cover
        raise RuntimeError("transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS unavailable")
    if _ORIG_SDPA_FN is None:
        fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
        if fn is m3_geom_kv_attention_forward:
            raise RuntimeError("Cannot capture wrapped m3_geom_kv as original sdpa")
        _ORIG_SDPA_FN = fn
    return _ORIG_SDPA_FN


def _get_layer_codecs(layer_idx: int) -> tuple[BaseKVCodec, BaseKVCodec]:
    return _ACTIVE_STATE.codec_map.get(layer_idx, _ACTIVE_STATE.default_codecs)


@torch.no_grad()
def _observe_head_probe(
    layer_idx: int,
    q: torch.Tensor,
    k_ref: torch.Tensor,
    k_eff: torch.Tensor,
    v_ref: torch.Tensor,
    v_eff: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
) -> None:
    if _ACTIVE_STATE.probe_result is None:
        return
    b, h_kv, t, d = k_ref.shape
    h_q = q.shape[1]
    groups = max(1, h_q // h_kv)
    q_tail = min(t, _ACTIVE_STATE.probe_query_slice)

    # Measure scaled attention-logit RMSE on last q_tail tokens over actual visible prefix.
    qs = q[:, :, -q_tail:, :].float().reshape(b, h_kv, groups, q_tail, d)
    k_diff = (k_eff - k_ref).float()  # [B, H_kv, T, D]
    # [B, H_kv, groups, q_tail, T]
    logit_err = torch.einsum("bhgqd,bhkd->bhgqk", qs, k_diff) * float(scaling)
    # Apply causal mask (and sliding window if present) on the tail slice against [0..T)
    q_pos = torch.arange(t - q_tail, t, device=q.device).unsqueeze(1)
    k_pos = torch.arange(t, device=q.device).unsqueeze(0)
    visible = k_pos <= q_pos
    if sliding_window is not None and int(sliding_window) > 0:
        visible = visible & (k_pos > (q_pos - int(sliding_window)))
    valid = visible.to(logit_err.dtype)
    n_valid = valid.sum().clamp_min(1.0) * float(b * groups)
    mse_logit = ((logit_err ** 2) * valid).sum(dim=(0, 2, 3, 4)) / n_valid
    rmse_logit = torch.sqrt(mse_logit).tolist()

    v_err = (v_eff - v_ref).float()
    rmse_v = torch.sqrt((v_err ** 2).mean(dim=(0, 2, 3))).tolist()

    pr = _ACTIVE_STATE.probe_result
    if layer_idx not in pr.layer_head_k_logit_rmse:
        pr.layer_head_k_logit_rmse[layer_idx] = [float(x) for x in rmse_logit]
        pr.layer_head_v_rmse[layer_idx] = [float(x) for x in rmse_v]
    else:
        prev_k = pr.layer_head_k_logit_rmse[layer_idx]
        prev_v = pr.layer_head_v_rmse[layer_idx]
        pr.layer_head_k_logit_rmse[layer_idx] = [0.5 * (a + float(b_)) for a, b_ in zip(prev_k, rmse_logit)]
        pr.layer_head_v_rmse[layer_idx] = [0.5 * (a + float(b_)) for a, b_ in zip(prev_v, rmse_v)]


def m3_geom_kv_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    sdpa_fn = _ensure_orig_sdpa()

    if not _ACTIVE_STATE.enabled:
        return sdpa_fn(module, query, key, value, attention_mask, **kwargs)

    layer_idx = int(getattr(module, "layer_idx", 0))
    if _ACTIVE_STATE.calib_collector is not None:
        _ACTIVE_STATE.calib_collector.observe(layer_idx, query, key, value)

    codec_k, codec_v = _get_layer_codecs(layer_idx)
    key_eff = codec_k(key, layer_idx=layer_idx, kind="k")
    value_eff = codec_v(value, layer_idx=layer_idx, kind="v")

    if _ACTIVE_STATE.probe_result is not None:
        scaling = float(kwargs.get("scaling") or (1.0 / math.sqrt(float(query.shape[-1]))))
        sw = kwargs.get("sliding_window")
        if sw is None:
            sw = getattr(module, "sliding_window", None)
        _observe_head_probe(layer_idx, query, key, key_eff, value, value_eff, scaling, sliding_window=sw)

    return sdpa_fn(module, query, key_eff, value_eff, attention_mask, **kwargs)


def register_m3_attention() -> None:
    if ALL_ATTENTION_FUNCTIONS is not None:
        _ensure_orig_sdpa()
        ALL_ATTENTION_FUNCTIONS["m3_geom_kv"] = m3_geom_kv_attention_forward


@contextlib.contextmanager
def use_m3_kv_codecs(
    model: Any | None,
    codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]] | None = None,
    *,
    default_codecs: tuple[BaseKVCodec, BaseKVCodec] | None = None,
    calib_collector: CalibrationCollector | None = None,
    probe_result: HeadProbeResult | None = None,
    probe_query_slice: int = 64,
) -> Iterator[HookRuntimeState]:
    """Context manager wrapping ALL_ATTENTION_FUNCTIONS['sdpa'] so masking_utils stays 100% native."""
    orig_sdpa = _ensure_orig_sdpa()
    prev_state = HookRuntimeState(
        enabled=_ACTIVE_STATE.enabled,
        codec_map=_ACTIVE_STATE.codec_map,
        default_codecs=_ACTIVE_STATE.default_codecs,
        calib_collector=_ACTIVE_STATE.calib_collector,
        probe_result=_ACTIVE_STATE.probe_result,
        probe_query_slice=_ACTIVE_STATE.probe_query_slice,
    )
    prev_attn_impl = None
    if model is not None and hasattr(model, "config"):
        prev_attn_impl = getattr(model.config, "_attn_implementation", None)
        model.config._attn_implementation = "sdpa"

    prev_registered_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = m3_geom_kv_attention_forward
    _ACTIVE_STATE.enabled = True
    _ACTIVE_STATE.codec_map = dict(codec_map or {})
    _ACTIVE_STATE.default_codecs = default_codecs or (IdentityKVCodec(), IdentityKVCodec())
    _ACTIVE_STATE.calib_collector = calib_collector
    _ACTIVE_STATE.probe_result = probe_result
    _ACTIVE_STATE.probe_query_slice = probe_query_slice
    try:
        yield _ACTIVE_STATE
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = prev_registered_sdpa if prev_registered_sdpa is not m3_geom_kv_attention_forward else orig_sdpa
        _ACTIVE_STATE.enabled = prev_state.enabled
        _ACTIVE_STATE.codec_map = prev_state.codec_map
        _ACTIVE_STATE.default_codecs = prev_state.default_codecs
        _ACTIVE_STATE.calib_collector = prev_state.calib_collector
        _ACTIVE_STATE.probe_result = prev_state.probe_result
        _ACTIVE_STATE.probe_query_slice = prev_state.probe_query_slice
        if model is not None and hasattr(model, "config") and prev_attn_impl is not None:
            model.config._attn_implementation = prev_attn_impl


class M3QuantizedDynamicCache(DynamicCache):
    """DynamicCache subclass quantizing newly written KV tokens ONCE on update().

    Inherits conv-state and sliding-window layer handling directly from transformers v5
    DynamicCache(config=config). Use with attn_implementation='sdpa' to avoid double quantization.
    """

    def __init__(
        self,
        codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]],
        *,
        default_codecs: tuple[BaseKVCodec, BaseKVCodec] | None = None,
        config: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config, **kwargs)
        self._m3_codec_map = dict(codec_map)
        self._m3_default_codecs = default_codecs or (IdentityKVCodec(), IdentityKVCodec())

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        codec_k, codec_v = self._m3_codec_map.get(layer_idx, self._m3_default_codecs)
        k_q = codec_k(key_states, layer_idx=layer_idx, kind="k")
        v_q = codec_v(value_states, layer_idx=layer_idx, kind="v")
        return super().update(k_q, v_q, layer_idx, *args, **kwargs)
