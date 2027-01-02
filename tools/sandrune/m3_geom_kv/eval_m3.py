"""Colab GPU Phase 1 evaluation runner for Sandrune Moonshot M3.

Evaluates geometric KV codecs head-to-head against Sandrune's rotated KV baselines
(`src/llama-kv-cache.cpp` H128/H64 + Q4_0 / IQ4_NL and matched-bpb QK=32 quantizers)
on real weights of the current 2026 frontier dense/hybrid targets and real held-out
corpora: the looped hybrid decoder `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (swept
over every `num_loops` 1..4, i.e. 14 + 24*L + 14 = 52/76/100/124 effective layers), the
non-looping dense `google/gemma-4-e4b-it`, `google/gemma-4-12B-it` /
`joshuaswarren/SelfForge-12B-Dense` (Gemma-4-12B lineage), `Qwen/Qwen3.8-27B`,
`google/gemma-4-31B-it` and `joshuaswarren/SelfForge-30B-Dense` (MuseGlimmer 30B lineage),
the hybrid `LiquidAI/LFM3-1.7B`, and the sparse-MoE/omni `Qwen/Qwen4-35B-A3B` /
`openbmb/MiniCPM-o-5_5`. The retired 2025 `Qwen/Qwen3-4B` weights stay registered only
as the legacy `qwen3` fixture behind the offline `sensitivity_map_qwen3.json` tests;
new gates anchor on the 2026 keys instead.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python eval_m3.py` inside Colab `/content/bundle/` OR inside `m3_geom_kv/`.
if __package__ in (None, ""):
    _SELF_DIR = Path(__file__).resolve().parent
    _PKG_PARENT = str(_SELF_DIR.parent)
    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)
    if _SELF_DIR.name != "m3_geom_kv":
        import importlib.util

        _spec = importlib.util.spec_from_file_location("m3_geom_kv", _SELF_DIR / "__init__.py", submodule_search_locations=[str(_SELF_DIR)])
        assert _spec and _spec.loader
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules["m3_geom_kv"] = _pkg
        _spec.loader.exec_module(_pkg)
    __package__ = "m3_geom_kv"

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from . import EVAL_STRATA
from .artifact_framing import emit_json_artifact
from .attention_hook import CalibrationCollector, HeadProbeResult, M3QuantizedDynamicCache, use_m3_kv_codecs
from .codecs import BaseKVCodec, IdentityKVCodec, build_codec, plan_selective_d4_tiers
from .corpora import CorpusBundle, LongBenchMCQSample, NIAHSample, TokenWindowSample, load_corpus_bundle


MODEL_SPECS: dict[str, dict[str, Any]] = {
    # Pin self-contained remote-code revision before HF HEAD 7cc1515f stripped auto_map.
    "lfm3": {"hf_id": "LiquidAI/LFM3-1.7B", "revision": "f382538cba9c99c6706a608e91c567c7b530b751", "trust_remote_code": True, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192, 16384)},
    # Dory 2.0-4B looped hybrid decoder: 14 input + 24 recurrent x L + 14 output = 52/76/100/124 effective layers for L = 1..4.
    # `num_loops` makes the runner sweep every loop count (one report / sensitivity map per `dory2_4b_loops<L>` run key).
    "dory2_4b": {"hf_id": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "trust_remote_code": True, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192), "num_loops": (1, 2, 3, 4), "n_input_layers": 14, "n_recurrent_layers": 24, "n_output_layers": 14},
    "gemma4_e4b": {"hf_id": "google/gemma-4-e4b-it", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "gemma4_12b": {"hf_id": "google/gemma-4-12B-it", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "selfforge_12b": {"hf_id": "joshuaswarren/SelfForge-12B-Dense", "trust_remote_code": True, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "qwen38_27b": {"hf_id": "Qwen/Qwen3.8-27B", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "gemma4_31b": {"hf_id": "google/gemma-4-31B-it", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "selfforge_30b": {"hf_id": "joshuaswarren/SelfForge-30B-Dense", "trust_remote_code": True, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "qwen35_4b": {"hf_id": "Qwen/Qwen3.5-4B", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "qwen4_35b_a3b": {"hf_id": "Qwen/Qwen4-35B-A3B", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    "minicpm_o_5_5": {"hf_id": "openbmb/MiniCPM-o-5_5", "trust_remote_code": True, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
    # Legacy 2025 fixture (deprecated; use dory2_4b / gemma4_e4b / selfforge_12b for new gates)
    "qwen3": {"hf_id": "Qwen/Qwen3-4B", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)},
}


def effective_layer_count(spec: dict[str, Any], num_loops: int) -> int:
    """Effective (virtual) layer count of a looped decoder: n_input + n_recurrent * L + n_output."""
    return int(spec["n_input_layers"]) + int(spec["n_recurrent_layers"]) * int(num_loops) + int(spec["n_output_layers"])


def loop_run_key(model_key: str, num_loops: int) -> str:
    return f"{model_key}_loops{int(num_loops)}"


def expand_model_runs(model_keys: list[str]) -> list[tuple[str, str, int | None]]:
    """Expand model keys into (run_key, model_key, num_loops): looped specs sweep every `num_loops`, others run once with None."""
    runs: list[tuple[str, str, int | None]] = []
    for mk in model_keys:
        for loop in MODEL_SPECS[mk].get("num_loops") or (None,):
            runs.append((mk if loop is None else loop_run_key(mk, loop), mk, loop))
    return runs


def loop_overridden_config(hf_id: str, *, trust_remote_code: bool, num_loops: int, revision: str | None = None) -> Any:
    """HF config with `n_recurrent_loops=num_loops` (Dory 2.0 loop depth); fails closed above the trained loop-conditioning maximum."""
    extra = {"revision": revision} if revision else {}
    cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust_remote_code, n_recurrent_loops=int(num_loops), **extra)
    max_loops = int(getattr(cfg, "loop_conditioning_max_loops", 0) or 0)
    if max_loops and int(num_loops) > max_loops:
        raise ValueError(f"{hf_id}: num_loops={int(num_loops)} exceeds loop_conditioning_max_loops={max_loops}")
    return cfg


@dataclass
class WallBrake:
    start_monotonic: float
    max_wall_s: float

    def remaining_s(self) -> float:
        return self.max_wall_s - (time.monotonic() - self.start_monotonic)

    def check_or_stop(self, reserve_s: float = 45.0) -> bool:
        return self.remaining_s() <= reserve_s


class StratifiedArmMonitor:
    """Stratified early-abort guard across >= 2 strata (never aborts on 1 stratum prefix)."""

    def __init__(self, max_kld_nats: float = 2.0, min_strata: int = 2) -> None:
        self.max_kld_nats = max_kld_nats
        self.min_strata = min_strata
        self.stratum_klds: dict[str, list[float]] = {}
        self.aborted = False
        self.abort_reason: str | None = None

    def record(self, stratum: str, kld_mean: float) -> bool:
        if not math.isfinite(kld_mean):
            self.aborted, self.abort_reason = True, f"non-finite KLD ({kld_mean}) in stratum {stratum}"
            return True
        self.stratum_klds.setdefault(stratum, []).append(kld_mean)
        if len(self.stratum_klds) >= self.min_strata:
            bad = [s for s, vals in self.stratum_klds.items() if (sum(vals) / len(vals)) > self.max_kld_nats]
            if len(bad) >= self.min_strata:
                self.aborted, self.abort_reason = True, f"KLD > {self.max_kld_nats} nats across {len(bad)} strata ({bad})"
                return True
        return False


def _get_attention_layers(model: Any) -> tuple[list[int], set[int], set[int]]:
    cfg = model.config
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is None:
        return list(range(int(cfg.num_hidden_layers))), set(), set()
    rope_params = getattr(cfg, "rope_parameters", {}) or {}
    attn_layers: list[int] = []
    partial_rope: set[int] = set()
    sliding: set[int] = set()
    for il, ltype in enumerate(layer_types):
        if ltype in ("full_attention", "sliding_attention"):
            attn_layers.append(il)
            if ltype == "sliding_attention":
                sliding.add(il)
            rp = rope_params.get(ltype, {})
            if isinstance(rp, dict) and float(rp.get("partial_rotary_factor", 1.0)) < 1.0:
                partial_rope.add(il)
    return attn_layers, partial_rope, sliding


@torch.inference_mode()
def chunked_kld_and_nll(
    ref_logits: torch.Tensor, cand_logits: torch.Tensor, target_ids: torch.Tensor, chunk_tokens: int = 512,
) -> dict[str, Any]:
    """Compute exact full-vocab FP32 KL(p_ref || p_cand), NLL_ref, NLL_cand, top1 agreement."""
    n_tok = ref_logits.shape[0]
    kld_vals: list[torch.Tensor] = []
    nll_ref_sum = nll_cand_sum = 0.0
    top1_hits = 0
    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        rl, cl, tgt = ref_logits[start:end].float(), cand_logits[start:end].float(), target_ids[start:end]
        log_p = F.log_softmax(rl, dim=-1)
        log_q = F.log_softmax(cl, dim=-1)
        kld_vals.append((torch.exp(log_p) * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).cpu())
        nll_ref_sum += float(-log_p.gather(-1, tgt.unsqueeze(-1)).sum().item())
        nll_cand_sum += float(-log_q.gather(-1, tgt.unsqueeze(-1)).sum().item())
        top1_hits += int((rl.argmax(dim=-1) == cl.argmax(dim=-1)).sum().item())
    all_kld = torch.cat(kld_vals, dim=0)
    ppl_ref = math.exp(min(20.0, nll_ref_sum / max(1, n_tok)))
    ppl_quant = math.exp(min(20.0, nll_cand_sum / max(1, n_tok)))
    return {
        "n_tokens": int(n_tok),
        "kld_mean": float(all_kld.mean().item()),
        "kld_p95": float(torch.quantile(all_kld, 0.95).item()),
        "kld_max": float(all_kld.max().item()),
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_quant,
        "delta_ppl": ppl_quant - ppl_ref,
        "top1_agree": float(top1_hits) / float(max(1, n_tok)),
        "_raw_kld": all_kld,
    }


@torch.inference_mode()
def verify_identity_parity(model: Any, tokenizer: Any, device: torch.device) -> float:
    """Verify M3 attention hook with IdentityKVCodec matches native SDPA (< 1e-3)."""
    ids = tokenizer.encode("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n", return_tensors="pt").to(device)
    prev = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "sdpa"
    out_native = model(input_ids=ids, use_cache=False).logits.float()
    if prev is not None:
        model.config._attn_implementation = prev
    with use_m3_kv_codecs(model, default_codecs=(IdentityKVCodec(), IdentityKVCodec())):
        out_hook = model(input_ids=ids, use_cache=False).logits.float()
    max_diff = float((out_native - out_hook).abs().max().item())
    if not math.isfinite(max_diff) or max_diff >= 1e-3:
        raise RuntimeError(f"Identity parity check FAILED: max_diff={max_diff} (threshold 1e-3)")
    return max_diff


@torch.inference_mode()
def run_calibration(
    model: Any, calib_windows: list[TokenWindowSample], partial_rope_layers: set[int], device: torch.device,
    *, brake: WallBrake | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[str, Any], bool]:
    collector = CalibrationCollector(partial_rope_layers=partial_rope_layers)
    stopped = False
    with use_m3_kv_codecs(model, default_codecs=(IdentityKVCodec(), IdentityKVCodec()), calib_collector=collector):
        for w in calib_windows:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            _ = model(input_ids=torch.tensor([w.input_ids], dtype=torch.long, device=device), use_cache=False)
    scales_k, scales_v, summary = collector.compute_equilibration_scales(rope_commute_k=False)
    scales_k_rope, _, _ = collector.compute_equilibration_scales(rope_commute_k=True)
    return scales_k, scales_v, scales_k_rope, summary, stopped


def _select_stratified_sensitivity_windows(calib_windows: list[TokenWindowSample]) -> list[TokenWindowSample]:
    selected: list[TokenWindowSample] = []
    seen_ids: set[str] = set()
    for target in ("calib_prose", "calib_code"):
        match = next((w for w in calib_windows if w.stratum == target), None)
        if match is not None and match.sample_id not in seen_ids:
            selected.append(match)
            seen_ids.add(match.sample_id)
    for w in calib_windows:
        if len(selected) >= 2:
            break
        if w.sample_id not in seen_ids:
            selected.append(w)
            seen_ids.add(w.sample_id)
    return selected


@torch.inference_mode()
def run_sensitivity_sweep(
    model: Any, calib_windows: list[TokenWindowSample], attn_layers: list[int], probe_codec_name: str, device: torch.device,
    *, calib_scales_k: dict[int, torch.Tensor], calib_scales_v: dict[int, torch.Tensor],
    partial_rope_layers: set[int], sliding_layers: set[int], brake: WallBrake | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Measure causal leave-one-layer-in sensitivity (K-only and V-only) + per-head probe."""
    probe_windows = _select_stratified_sensitivity_windows(calib_windows)
    probe_codec = build_codec(probe_codec_name, calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, partial_rope_layers=partial_rope_layers)
    identity = IdentityKVCodec()
    stopped = False
    ref_slices: list[tuple[torch.Tensor, torch.Tensor]] = []
    head_probe = HeadProbeResult()

    with use_m3_kv_codecs(model, default_codecs=(identity, identity)):
        for w in probe_windows:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            inp = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            es = min(128, inp.shape[1] // 4)
            ref_slices.append((model(input_ids=inp, use_cache=False).logits[0, es - 1 : -1].cpu(), inp[0, es:].cpu()))

    if not stopped:
        full_map = {il: (probe_codec, probe_codec) for il in attn_layers}
        with use_m3_kv_codecs(model, codec_map=full_map, probe_result=head_probe, probe_query_slice=64):
            for w in probe_windows:
                if brake is not None and brake.check_or_stop():
                    stopped = True
                    break
                _ = model(input_ids=torch.tensor([w.input_ids], dtype=torch.long, device=device), use_cache=False)

    components: dict[str, Any] = {}
    for il in attn_layers:
        if stopped:
            break
        layer_kind = "sliding" if il in sliding_layers else ("partial_rope_full" if il in partial_rope_layers else "full")
        for kv_role in ("k", "v"):
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            cmap = {il: (probe_codec, identity) if kv_role == "k" else (identity, probe_codec)}
            klds: list[float] = []
            with use_m3_kv_codecs(model, codec_map=cmap, default_codecs=(identity, identity)):
                for idx, w in enumerate(probe_windows):
                    inp = torch.tensor([w.input_ids], dtype=torch.long, device=device)
                    es = min(128, inp.shape[1] // 4)
                    cand_slice = model(input_ids=inp, use_cache=False).logits[0, es - 1 : -1]
                    ref_slice, tgt = ref_slices[idx]
                    klds.append(float(chunked_kld_and_nll(ref_slice.to(device), cand_slice, tgt.to(device))["kld_mean"]))
            h_map = head_probe.layer_head_k_logit_rmse if kv_role == "k" else head_probe.layer_head_v_rmse
            components[f"layer_{il:02d}_{kv_role}"] = {
                "layer_idx": il, "role": kv_role, "layer_type": layer_kind,
                "delta_metric": round(float(sum(klds) / max(1, len(klds))), 6),
                "head_rmse": h_map.get(il, []),
            }

    vals = sorted(c["delta_metric"] for c in components.values())
    median_val = vals[len(vals) // 2] if vals else 0.0
    q75_val = vals[min(len(vals) - 1, int(0.75 * len(vals)))] if vals else 0.0
    thresh = max(q75_val, 1.5 * median_val, 1e-5)
    for c in components.values():
        c["safe"] = bool(c["delta_metric"] < thresh)

    smap = {
        "probe_codec": probe_codec_name, "probe_strata": [w.stratum for w in probe_windows],
        "metric_name": "delta_kld_nats", "median_delta_kld": round(median_val, 6),
        "safety_threshold_delta_kld": round(thresh, 6), "stopped_early_wall_brake": stopped,
        "components": components,
    }
    probe_summary = {
        "probe_codec": probe_codec_name, "probe_strata": [w.stratum for w in probe_windows],
        "layer_head_k_logit_rmse": {str(k): v for k, v in sorted(head_probe.layer_head_k_logit_rmse.items())},
        "layer_head_v_rmse": {str(k): v for k, v in sorted(head_probe.layer_head_v_rmse.items())},
    }
    return smap, probe_summary, stopped


@torch.inference_mode()
def evaluate_longbench_mcqs(
    model: Any, mcqs: list[LongBenchMCQSample], codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]], device: torch.device,
    *, brake: WallBrake | None = None,
) -> tuple[dict[str, Any], bool]:
    if not mcqs:
        return {"n": 0, "hits": 0, "accuracy": None}, False
    hits = done = 0
    stopped = False
    with use_m3_kv_codecs(model, codec_map=codec_map):
        for s in mcqs:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            inp = torch.tensor([s.prompt_ids], dtype=torch.long, device=device)
            log_probs = F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, -1].float(), dim=-1)
            scores = {opt: float(log_probs[toks[0]].item()) for opt, toks in s.choice_ids.items()}
            hits += int(max(scores, key=lambda k: scores[k]) == s.gold_letter)
            done += 1
    return {"n": done, "expected_n": len(mcqs), "hits": hits, "accuracy": (float(hits) / float(done)) if done else None}, stopped


@torch.inference_mode()
def evaluate_niah_samples(
    model: Any, tokenizer: Any, samples: list[NIAHSample], codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]], device: torch.device,
    *, brake: WallBrake | None = None,
) -> tuple[dict[str, Any], bool]:
    """Evaluate exact string match using M3QuantizedDynamicCache (quantize once on write)."""
    if not samples:
        return {"n": 0, "hits": 0, "accuracy": None, "by_depth": {}}, False
    prev_impl = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "sdpa"
    hits = done = 0
    stopped = False
    by_depth: dict[str, dict[str, int]] = {}
    try:
        for s in samples:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            cache = M3QuantizedDynamicCache(codec_map, config=model.config)
            out = model(input_ids=torch.tensor([s.prompt_ids], dtype=torch.long, device=device), past_key_values=cache, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            gen_ids = [next_tok]
            for _ in range(14):
                out = model(input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device), past_key_values=cache, use_cache=True)
                next_tok = int(out.logits[0, -1].argmax().item())
                gen_ids.append(next_tok)
                so_far = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if s.needle_value in so_far or '"' in so_far:
                    break
            ok = s.needle_value in tokenizer.decode(gen_ids, skip_special_tokens=True)
            hits += int(ok)
            done += 1
            drec = by_depth.setdefault(f"{int(round(s.depth * 100))}pct", {"n": 0, "hits": 0})
            drec["n"] += 1
            drec["hits"] += int(ok)
    finally:
        if prev_impl is not None:
            model.config._attn_implementation = prev_impl
    return {"n": done, "expected_n": len(samples), "hits": hits, "accuracy": (float(hits) / float(done)) if done else None, "by_depth": by_depth}, stopped


def compute_effective_model_bpb(
    codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]], attn_layers: list[int], sliding_layers: set[int], seq_len: int,
    *, sliding_window: int | None = 256, ubatch_pad: int = 512, head_dim: int = 128,
) -> dict[str, float]:
    """Compute exact slot-weighted effective KV bpb at seq_len (and Sandrune padded SWA ring bpb)."""
    tot_be = tot_se = tot_bp = tot_sp = 0.0
    for il in attn_layers:
        ck, cv = codec_map[il]
        bps = ck.spec.bytes_k_per_vec + cv.spec.bytes_v_per_vec
        if il in sliding_layers and sliding_window is not None and sliding_window > 0:
            se, sp = float(min(seq_len, int(sliding_window))), float(min(seq_len, int(sliding_window) + int(ubatch_pad)))
        else:
            se = sp = float(seq_len)
        tot_be += bps * se
        tot_se += se
        tot_bp += bps * sp
        tot_sp += sp
    denom = 2.0 * float(head_dim)
    return {
        "effective_bpb": round((tot_be * 8.0) / max(1.0, tot_se * denom), 4),
        "sandrune_padded_bpb": round((tot_bp * 8.0) / max(1.0, tot_sp * denom), 4),
    }


def _build_selective_schedules(
    model_key: str, attn_layers: list[int], sliding_layers: set[int], smap: dict[str, Any],
    *, seq_lens: tuple[int, ...], sliding_window: int | None,
    calib_scales_k: dict[int, torch.Tensor], calib_scales_v: dict[int, torch.Tensor],
    partial_rope_layers: set[int],
) -> dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]]:
    """Construct Axis 2 component-granular selective schedules under strict exact + padded bpb caps."""
    comps = smap["components"]
    kw = dict(calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, partial_rope_layers=partial_rope_layers)
    eq_iq4 = build_codec("equil_sandrune_rot_iq4_nl", **kw)
    eq_q8 = build_codec("equil_sandrune_rot_q8_0", **kw)
    eq3 = build_codec("geom_equil_rht_sph_3b", **kw)
    eq2 = build_codec("geom_equil_rht_sph_2b", **kw)
    d4_tier_codecs = {"iq4_nl": eq_iq4, "sph3": eq3, "d4_2b": build_codec("geom_equil_d4_2b", **kw)}
    schedules: dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]] = {}

    def _by_seq(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]]) -> dict[str, dict[str, float]]:
        return {str(sl): compute_effective_model_bpb(cmap, attn_layers, sliding_layers, sl, sliding_window=sliding_window) for sl in seq_lens}

    def _fits(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], cap: float) -> bool:
        return all(st["effective_bpb"] <= cap + 1e-6 and st["sandrune_padded_bpb"] <= cap + 1e-6 for st in _by_seq(cmap).values())

    def _get_c(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], il: int, role: str) -> BaseKVCodec:
        return cmap[il][0] if role == "k" else cmap[il][1]

    def _set_c(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], il: int, role: str, codec: BaseKVCodec) -> None:
        ck, cv = cmap[il]
        cmap[il] = (codec, cv) if role == "k" else (ck, codec)

    def _try_upgrade(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], order: list[tuple[int, str]], codec: BaseKVCodec, cap: float, want_safe: bool | None) -> list[str]:
        upgraded: list[str] = []
        for il, role in order:
            if want_safe is not None and bool(comps[f"layer_{il:02d}_{role}"].get("safe", False)) != want_safe:
                continue
            prev = _get_c(cmap, il, role)
            _set_c(cmap, il, role, codec)
            if _fits(cmap, cap):
                upgraded.append(f"L{il:02d}_{role}")
            else:
                _set_c(cmap, il, role, prev)
        return upgraded

    def _register(sname: str, sdesc: str, cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], cap: float | None = None) -> None:
        by_seq = _by_seq(cmap)
        if cap is not None:
            for skey, st in by_seq.items():
                assert st["effective_bpb"] <= cap + 1e-6, f"{sname}@{skey}: effective_bpb={st['effective_bpb']} > {cap}"
                assert st["sandrune_padded_bpb"] <= cap + 1e-6, f"{sname}@{skey}: sandrune_padded_bpb={st['sandrune_padded_bpb']} > {cap}"
        bpb_first = by_seq[str(seq_lens[0])]["effective_bpb"]
        comp_safe = [f"layer_{il:02d}_{r}" for il in attn_layers for r in ("k", "v") if _get_c(cmap, il, r).spec.bpb_avg < 4.5 - 1e-6]
        prot = [f"layer_{il:02d}_{r}" for il in attn_layers for r in ("k", "v") if _get_c(cmap, il, r).spec.bpb_avg >= 4.5 - 1e-6]
        schedules[sname] = (sdesc, cmap, {"tier_bpb": bpb_first, "bpb_avg": bpb_first, "effective_bpb_by_seq_len": by_seq, "compressed_components": comp_safe, "protected_components": prot})

    def _base_safe_map(safe_codec: BaseKVCodec) -> dict[int, tuple[BaseKVCodec, BaseKVCodec]]:
        return {il: (eq_iq4 if not comps[f"layer_{il:02d}_k"].get("safe", False) else safe_codec, eq_iq4 if not comps[f"layer_{il:02d}_v"].get("safe", False) else safe_codec) for il in attn_layers}

    _register("asym_k_eq_iq4_v_eq_sph3", "Asymmetric K=Equil-Rot-IQ4_NL (72B) + V=Equil-Sph-3b (50B) -> 61B/slot (3.8125 bpb)", {il: (eq_iq4, eq3) for il in attn_layers}, 3.8125)
    ranked = sorted([(il, r) for il in attn_layers for r in ("k", "v")], key=lambda ir: comps[f"layer_{ir[0]:02d}_{ir[1]}"]["delta_metric"], reverse=True)

    sel_45 = _base_safe_map(eq3)
    if not _fits(sel_45, 4.50):
        sel_45 = {il: (eq_iq4, eq_iq4) for il in attn_layers}
        for il, role in reversed(ranked):
            if comps[f"layer_{il:02d}_{role}"].get("safe", False):
                _set_c(sel_45, il, role, eq3)
                if _fits(sel_45, 4.50):
                    break
    _try_upgrade(sel_45, ranked, eq_q8, 4.50, want_safe=False)
    _register("selective_sens_safe_q8_eq3_le4.5b", "Component-selective (<=4.50 bpb exact & padded): safe=false protected at Equil-Q8_0/IQ4_NL, safe=true at Equil-Sph-3b", sel_45, 4.50)

    sel_35 = _base_safe_map(eq2)
    if not _fits(sel_35, 3.50):
        sel_35 = {il: (eq2, eq2) for il in attn_layers}
        _try_upgrade(sel_35, ranked, eq_iq4, 3.50, want_safe=False)
    _try_upgrade(sel_35, ranked, eq3, 3.50, want_safe=True)
    _register("selective_sens_safe_iq4_eq2_le3.5b", "Component-selective (<=3.50 bpb exact & padded): safe=false at Equil-IQ4_NL, safe=true filled greedily at Equil-Sph-3b/2b", sel_35, 3.50)

    surg_map = {il: (eq3, eq3) for il in attn_layers}
    prot_codec = eq_q8 if model_key == "qwen3" else eq_iq4
    upgraded = _try_upgrade(surg_map, ranked, prot_codec, 3.50, want_safe=None)
    _register("selective_surgical_top_le3.5b", f"Surgical selective (<=3.50 bpb exact & padded): {len(upgraded)} top components ({upgraded[:4]}) at {'Equil-Q8_0' if model_key == 'qwen3' else 'Equil-IQ4_NL'}, rest at Equil-Sph-3b", surg_map, 3.50)

    # Law-23 Type II rescue: uniform D4-2b collapsed Qwen3-4B 8K NIAH only when forced onto every Key layer, so
    # route safe=false components to Equil-IQ4_NL and only safe=true components to Equil-D4-2b (slot-weighted).
    safety = {(il, r): bool(comps[f"layer_{il:02d}_{r}"].get("safe", False)) for il in attn_layers for r in ("k", "v")}
    sens = {(il, r): float(comps[f"layer_{il:02d}_{r}"]["delta_metric"]) for il in attn_layers for r in ("k", "v")}

    def _tier_bpb(tiers: dict[int, tuple[str, str]]) -> float:
        cmap_t = {il: (d4_tier_codecs[tiers[il][0]], d4_tier_codecs[tiers[il][1]]) for il in attn_layers}
        return max(max(st.values()) for st in _by_seq(cmap_t).values())

    for sname, three_tier, sdesc in (
        ("selective_sens_safe_iq4_d4_2b", False, "Component-selective D4 rescue (<=3.125 bpb exact & padded): safe=false at Equil-IQ4_NL, safe=true at Equil-D4-2b (2.125 bpb)"),
        ("selective_sens_safe_iq4_sph3_d4_2b", True, "3-tier selective D4 rescue (<=3.125 bpb exact & padded): safe=false at Equil-IQ4_NL, top-sensitivity safe at Equil-Sph-3b, rest at Equil-D4-2b"),
    ):
        tiers, d4_upgraded = plan_selective_d4_tiers(safety, attn_layers, effective_bpb=_tier_bpb, budget_bpb=3.125, sensitivity=sens, three_tier=three_tier)
        _register(sname, f"{sdesc}; {len(d4_upgraded)} sph3 upgrades", {il: (d4_tier_codecs[tiers[il][0]], d4_tier_codecs[tiers[il][1]]) for il in attn_layers}, 3.125)

    if model_key == "lfm3" and sliding_layers:
        _register(
            "lfm3_sliding_lossless_full_eq3b",
            "LFM3 sliding=256 lossless + full_attention Equil-Sph-3b (exact & padded slot-weighted bpb reported per seq_len)",
            {il: ((IdentityKVCodec(), IdentityKVCodec()) if il in sliding_layers else (eq3, eq3)) for il in attn_layers},
        )
    return schedules


_LAW23_GATE_TASK_ARMS: tuple[str, ...] = (
    "identity",
    "equil_sandrune_rot_iq4_nl",
    "sandrune_rot_ll2_qk32",
    "equil_sandrune_rot_ll2_qk32",
    "geom_equil_rht_sph_2b",
    "geom_equil_d4_2b",
    "selective_sens_safe_iq4_d4_2b",
    "selective_sens_safe_iq4_sph3_d4_2b",
    "selective_surgical_top_le3.5b",
    "lfm3_sliding_lossless_full_eq3b",
)

_ARM_LISTS: dict[str, list[str]] = {
    "diagnostic": [
        "norot_q4_0", "norot_iq4_nl", "sandrune_rot_q4_0", "sandrune_rot_iq4_nl",
        "sandrune_rot_u3_qk32", "sandrune_rot_ll3_qk32", "sandrune_rot_u2_qk32", "sandrune_rot_ll2_qk32",
        "geom_rht_spherical_4b", "geom_rht_spherical_3b", "geom_rht_spherical_2b",
        "geom_rht_turbo_prod_4b", "geom_rht_turbo_prod_3b", "geom_rht_turbo_prod_2b",
        "geom_rht_turbo_fwht_2b", "geom_rht_turbo_fwht_3b",
        "geom_polar_recursive_4b", "geom_polar_recursive_3b", "geom_polar_recursive_2b",
        "geom_d4_lattice_4b", "geom_d4_lattice_3b", "geom_d4_lattice_2b",
        "geom_equil_rht_sph_4b", "geom_equil_rht_sph_3b", "geom_equil_rht_sph_2b",
        "geom_equil_turbo_prod_3b", "geom_equil_turbo_prod_2b", "geom_equil_turbo_fwht_2b", "geom_equil_turbo_fwht_3b",
    ],
    "law23_gate": [
        "equil_sandrune_rot_iq4_nl", "sandrune_rot_ll2_qk32", "equil_sandrune_rot_ll2_qk32",
        "geom_equil_rht_sph_2b", "geom_equil_d4_2b",
    ],
    "task_gate_2b": ["sandrune_rot_ll2_qk32", "equil_sandrune_rot_ll2_qk32", "geom_equil_rht_sph_2b", "geom_equil_d4_2b"],
    "wide": [
        "norot_q4_0", "sandrune_rot_q4_0", "sandrune_rot_iq4_nl", "sandrune_rot_u3_qk32",
        "sandrune_rot_ll3_qk32", "sandrune_rot_ll2_qk32", "equil_sandrune_rot_q8_0",
        "equil_sandrune_rot_q4_0", "equil_sandrune_rot_iq4_nl", "equil_sandrune_rot_ll3_qk32",
        "equil_sandrune_rot_ll2_qk32", "equil_rht_ll3_qk32", "geom_rht_spherical_3b",
        "geom_equil_rht_sph_4b", "geom_equil_rht_sph_3b", "geom_equil_rht_sph_2b", "geom_equil_d4_2b", "geom_equil_turbo_fwht_2b",
    ],
}


def get_arm_list(mode: str, model_key: str) -> list[str]:
    arms = list(_ARM_LISTS.get(mode, _ARM_LISTS["wide"]))
    if mode == "diagnostic" and model_key == "lfm3":
        arms.extend(["geom_split_rope_nope_4b", "geom_split_rope_nope_3b", "geom_split_rope_nope_2b"])
    return arms


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_tok = sum(int(r["n_tokens"]) for r in rows)
    if tot_tok == 0:
        return {}
    raw_tensors = [r["_raw_kld"] for r in rows if "_raw_kld" in r]
    kld_p95 = float(torch.quantile(torch.cat(raw_tensors, dim=0), 0.95).item()) if raw_tensors else max(float(r["kld_p95"]) for r in rows)
    ppl_ref = math.exp(min(20.0, sum(math.log(max(float(r["ppl_ref"]), 1e-8)) * int(r["n_tokens"]) for r in rows) / tot_tok))
    ppl_quant = math.exp(min(20.0, sum(math.log(max(float(r["ppl_quant"]), 1e-8)) * int(r["n_tokens"]) for r in rows) / tot_tok))
    return {
        "n_windows": len(rows), "n_tokens": tot_tok,
        "kld_mean": sum(float(r["kld_mean"]) * int(r["n_tokens"]) for r in rows) / tot_tok,
        "kld_p95": kld_p95, "kld_max": max(float(r["kld_max"]) for r in rows),
        "ppl_ref": ppl_ref, "ppl_quant": ppl_quant, "delta_ppl": ppl_quant - ppl_ref,
        "top1_agree": sum(float(r["top1_agree"]) * int(r["n_tokens"]) for r in rows) / tot_tok,
    }


def audit_run_completion(
    out_models: dict[str, Any], expected_model_keys: list[str],
    *, expected_windows_per_stratum: int, wall_brake_triggered_before_model: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed completion audit: refuses truncated, empty, or partial runs."""
    issues: list[str] = ["wall_brake_triggered_before_model"] if wall_brake_triggered_before_model else []
    missing_models = [mk for mk in expected_model_keys if mk not in out_models]
    if missing_models:
        issues.append(f"missing_models={missing_models}")
    for mk, rep in out_models.items():
        if rep.get("stopped_early_wall_brake"):
            issues.append(f"{mk}:stopped_early_wall_brake")
        seq_results = rep.get("seq_len_results") or {}
        expected_task_arms = set(rep.get("expected_task_arms") or [])
        expected_mcq, expected_niah = int(rep.get("expected_mcq_n", 0)), int(rep.get("expected_niah_n", 0))
        for slen in (rep.get("expected_seq_lens") or []):
            skey = str(slen)
            if skey not in seq_results:
                issues.append(f"{mk}:missing_seq_len_{skey}")
                continue
            arms = seq_results[skey]
            if int(slen) <= 8192:
                issues.extend(f"{mk}:{skey}:{t}:missing_task_arm" for t in expected_task_arms if t not in arms)
            for aname, arec in arms.items():
                if aname != "identity" and arec.get("aborted"):
                    if not arec.get("abort_reason"):
                        issues.append(f"{mk}:{skey}:{aname}:aborted_without_reason")
                    continue
                if expected_windows_per_stratum > 0 and aname != "identity":
                    per_st = arec.get("per_stratum") or {}
                    for st in EVAL_STRATA:
                        st_rec = per_st.get(st)
                        if not st_rec or int(st_rec.get("n_tokens", 0)) <= 0:
                            issues.append(f"{mk}:{skey}:{aname}:missing_stratum_{st}")
                        elif int(st_rec.get("n_windows", 0)) < expected_windows_per_stratum:
                            issues.append(f"{mk}:{skey}:{aname}:incomplete_{st}({st_rec.get('n_windows')}<{expected_windows_per_stratum})")
                if int(slen) <= 8192 and aname in expected_task_arms:
                    trec = arec.get("tasks") or {}
                    mcq_n, niah_n = int((trec.get("longbench_v2_mcq") or {}).get("n", 0)), int((trec.get("niah") or {}).get("n", 0))
                    if mcq_n < expected_mcq:
                        issues.append(f"{mk}:{skey}:{aname}:incomplete_mcq({mcq_n}<{expected_mcq})")
                    if niah_n < expected_niah:
                        issues.append(f"{mk}:{skey}:{aname}:incomplete_niah({niah_n}<{expected_niah})")
    return (len(issues) == 0), {"ok": len(issues) == 0, "issues": issues}


def _select_task_arms(mode: str, arm_maps: dict[str, Any]) -> list[str]:
    if mode == "task_gate_2b":
        return ["identity", "sandrune_rot_ll2_qk32", "equil_sandrune_rot_ll2_qk32", "geom_equil_rht_sph_2b", "geom_equil_d4_2b"]
    if mode == "law23_gate":
        return [c for c in _LAW23_GATE_TASK_ARMS if c == "identity" or c in arm_maps]
    base = ["identity", "sandrune_rot_q4_0", "sandrune_rot_iq4_nl", "sandrune_rot_ll3_qk32", "sandrune_rot_ll2_qk32"]
    cands = (
        ("geom_rht_spherical_4b", "geom_rht_spherical_3b", "geom_rht_turbo_prod_4b", "geom_rht_turbo_prod_3b", "geom_rht_turbo_fwht_2b", "geom_equil_rht_sph_3b", "geom_split_rope_nope_3b")
        if mode == "diagnostic"
        else ("sandrune_rot_u3_qk32", "equil_sandrune_rot_iq4_nl", "equil_rc_sandrune_rot_iq4_nl", "equil_sandrune_rot_ll3_qk32", "equil_rht_ll3_qk32", "geom_equil_rht_sph_4b", "geom_equil_rht_sph_3b", "asym_k_eq_iq4_v_eq_sph3", "selective_sens_safe_q8_eq3_le4.5b", "selective_sens_safe_iq4_eq2_le3.5b", "selective_surgical_top_le3.5b", "selective_sens_safe_iq4_d4_2b", "selective_sens_safe_iq4_sph3_d4_2b", "lfm3_sliding_lossless_full_eq3b")
    )
    return base + [c for c in cands if c in arm_maps]


def _build_arm_maps(
    model_key: str, mode: str, attn_layers: list[int], sliding_layers: set[int], smap: dict[str, Any],
    seq_lens: tuple[int, ...], sliding_window: int | None,
    scales_k: dict[int, torch.Tensor], scales_v: dict[int, torch.Tensor],
    scales_k_rope: dict[int, torch.Tensor], partial_rope_layers: set[int],
) -> dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]]:
    codec_kw = dict(calib_scales_k=scales_k, calib_scales_v=scales_v, partial_rope_layers=partial_rope_layers)
    arm_maps: dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]] = {}
    for aname in get_arm_list(mode, model_key):
        c = build_codec(aname, **codec_kw)
        arm_maps[aname] = (c.spec.description, {il: (c, c) for il in attn_layers}, {"family": c.spec.family, "tier_bpb": c.spec.tier_bpb, "bpb_k": c.spec.bpb_k, "bpb_v": c.spec.bpb_v, "bpb_avg": c.spec.bpb_avg, "bytes_k": c.spec.bytes_k_per_vec, "bytes_v": c.spec.bytes_v_per_vec})
    if mode not in ("task_gate_2b", "law23_gate"):
        rc_kw = dict(calib_scales_k=scales_k_rope, calib_scales_v=scales_v, partial_rope_layers=partial_rope_layers)
        for aname, cname, desc, fam, tier, bpb, bvec in (
            ("geom_equil_rc_sph_3b", "geom_equil_rht_sph_3b", "Paired RoPE-commuting runtime equilibrated RHT + 3b Spherical (runtime Q scale)", "G5a_equil_rope_commute", 3.5, 3.125, 50.0),
            ("equil_rc_sandrune_rot_iq4_nl", "equil_sandrune_rot_iq4_nl", "Paired RoPE-commuting runtime equilibrated Sandrune Rotated IQ4_NL (runtime Q scale)", "equil_baseline_rope_commute", 4.5, 4.5, 72.0),
        ):
            c = build_codec(cname, **rc_kw)
            arm_maps[aname] = (desc, {il: (c, c) for il in attn_layers}, {"family": fam, "tier_bpb": tier, "bpb_k": bpb, "bpb_v": bpb, "bpb_avg": bpb, "bytes_k": bvec, "bytes_v": bvec})
    if mode in ("wide", "law23_gate"):
        for sname, (sdesc, smap_layers, smeta) in _build_selective_schedules(model_key, attn_layers, sliding_layers, smap, seq_lens=seq_lens, sliding_window=sliding_window, **codec_kw).items():
            if mode == "law23_gate" and sname not in _LAW23_GATE_TASK_ARMS:
                continue
            arm_maps[sname] = (sdesc, smap_layers, {"family": "Axis2_selective", **smeta})
    return arm_maps


def _ensure_transformers_kernel_fallback_compat(ti_mod: Any = None) -> bool:
    """Install a compatibility shim when transformers lacks use_kernel_func_from_hub_with_fallback.

    Remote-code models such as LiquidAI/LFM3-1.7B import this decorator from
    transformers.integrations (introduced after transformers 5.14.0). On older
    5.x releases, delegate to use_kernel_forward_from_hub when present (else
    identity) so the model uses its reference PyTorch implementation.
    Returns True if the shim was installed, False if already present.
    """
    if ti_mod is None:
        import transformers.integrations as ti_mod

    if hasattr(ti_mod, "use_kernel_func_from_hub_with_fallback"):
        return False

    def _use_kernel_func_from_hub_with_fallback(
        func_name: str,
        package: str = "",
        internal_path: str | None = None,
    ):
        del package, internal_path
        wrap = getattr(ti_mod, "use_kernel_forward_from_hub", None)
        if wrap is None:
            return lambda fn: fn
        return lambda fn: wrap(func_name)(fn)

    ti_mod.use_kernel_func_from_hub_with_fallback = _use_kernel_func_from_hub_with_fallback
    return True


def _select_model_dtype(device: torch.device) -> torch.dtype:
    """Use float32 on CPU (avoids 8-11x pre-AVX512 BF16 software emulation) and bfloat16 on accelerators."""
    return torch.float32 if device.type == "cpu" else torch.bfloat16


def _select_default_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested (--device cuda) but torch.cuda.is_available() is False")
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ValueError("MPS device requested (--device mps) but torch.backends.mps.is_available() is False")
    return torch.device(requested)


def _empty_accelerator_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


@torch.inference_mode()
def evaluate_model(
    model_key: str,
    mode: str,
    brake: WallBrake,
    device: torch.device,
    *,
    num_loops: int | None = None,
    n_longbench: int | None = None,
    n_niah_repeats: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if n_longbench is not None and int(n_longbench) < 1:
        raise ValueError(f"n_longbench must be >= 1, got {n_longbench}")
    if n_niah_repeats is not None and int(n_niah_repeats) < 1:
        raise ValueError(f"n_niah_repeats must be >= 1, got {n_niah_repeats}")
    spec = MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    run_key = model_key if num_loops is None else loop_run_key(model_key, num_loops)
    loop_tag = "" if num_loops is None else f", num_loops={int(num_loops)} ({effective_layer_count(spec, num_loops)} effective layers)"
    print(f"[m3] Loading {hf_id} (mode={mode}{loop_tag})...", flush=True)
    t_load0 = time.monotonic()
    if _ensure_transformers_kernel_fallback_compat():
        print("[m3] Installed transformers.integrations kernel-fallback compatibility shim", flush=True)
    rev_kw: dict[str, Any] = {"revision": spec["revision"]} if spec.get("revision") else {}
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=spec["trust_remote_code"], **rev_kw)
    cfg_kw: dict[str, Any] = {}
    if num_loops is not None:
        cfg_kw["config"] = loop_overridden_config(hf_id, trust_remote_code=spec["trust_remote_code"], num_loops=num_loops, revision=spec.get("revision"))
    model_dtype = _select_model_dtype(device)
    dtype_name = str(model_dtype).replace("torch.", "")
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=model_dtype, attn_implementation="sdpa", trust_remote_code=spec["trust_remote_code"], **rev_kw, **cfg_kw).to(device)
    model.eval()
    load_s = time.monotonic() - t_load0
    print(f"[m3] Loaded {hf_id} in {load_s:.1f}s", flush=True)

    t_c0 = time.monotonic()
    parity_diff = verify_identity_parity(model, tok, device)
    print(f"[m3] Identity parity verified on {run_key}: max_diff={parity_diff:.3e}", flush=True)
    attn_layers, partial_rope_layers, sliding_layers = _get_attention_layers(model)

    if mode == "task_gate_2b":
        seq_lens, eval_w, calib_w, n_lb, n_niah_rep, split = (4096, 8192), 0, 6, 12, 2, "wide_confirm"
    elif mode == "law23_gate":
        seq_lens, eval_w, calib_w, n_lb, n_niah_rep, split = (4096, 8192), 0, 4, 12, 2, "wide_confirm"
    else:
        seq_lens = spec["seq_lens_diag"] if mode == "diagnostic" else spec["seq_lens_wide"]
        if mode == "wide" and model_key == "lfm3" and ((device.type != "cuda") or (torch.cuda.get_device_properties(0).total_memory / (1024**3)) < 20.0):
            seq_lens = (4096, 8192)
        eval_w, calib_w, n_lb, n_niah_rep, split = (2, 4, 6, 1, "diagnostic") if mode == "diagnostic" else (3, 6, 12, 2, "wide_confirm")

    if n_longbench is not None:
        n_lb = int(n_longbench)
    if n_niah_repeats is not None:
        n_niah_rep = int(n_niah_repeats)
    corpus: CorpusBundle = load_corpus_bundle(tok, seq_lens=seq_lens, calib_windows=calib_w, calib_seq_len=2048, eval_windows_per_stratum=eval_w, n_longbench=n_lb, n_niah_repeats=n_niah_rep, eval_split=split)
    scales_k, scales_v, scales_k_rope, calib_summary, stopped_early = run_calibration(model, corpus.calib_windows, partial_rope_layers, device, brake=brake)
    _empty_accelerator_cache(device)
    print(f"[m3] Calibrated {run_key}: {len(scales_k)} K / {len(scales_v)} V layers (stopped={stopped_early})", flush=True)

    if mode == "task_gate_2b":
        smap, head_probe = {"model": hf_id, "skipped": True, "reason": "task_gate_2b"}, {}
    else:
        smap, head_probe, sens_stopped = run_sensitivity_sweep(model, corpus.calib_windows, attn_layers, "geom_rht_spherical_2b", device, calib_scales_k=scales_k, calib_scales_v=scales_v, partial_rope_layers=partial_rope_layers, sliding_layers=sliding_layers, brake=brake)
        _empty_accelerator_cache(device)
        stopped_early = stopped_early or sens_stopped
        smap["model"] = hf_id
    smap["model_dtype"] = dtype_name
    smap["device"] = device.type
    if spec.get("revision"):
        smap["revision"] = spec["revision"]
    if num_loops is not None:
        smap["num_loops"] = int(num_loops)

    arm_maps = _build_arm_maps(model_key, mode, attn_layers, sliding_layers, smap, seq_lens, getattr(model.config, "sliding_window", 256), scales_k, scales_v, scales_k_rope, partial_rope_layers)
    arm_rows: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    monitors: dict[tuple[int, str], StratifiedArmMonitor] = {}

    if eval_w > 0:
        for slen in seq_lens:
            if stopped_early or brake.check_or_stop():
                stopped_early = True
                break
            w_by_st = corpus.eval_windows[slen]
            max_w = max((len(v) for v in w_by_st.values()), default=0)
            interleaved = [w_by_st[st][wi] for wi in range(max_w) for st in EVAL_STRATA if wi < len(w_by_st.get(st, []))]
            for win in interleaved:
                if brake.check_or_stop():
                    stopped_early = True
                    break
                inp = torch.tensor([win.input_ids], dtype=torch.long, device=device)
                es = win.eval_start_idx
                tgt = inp[0, es:]
                with use_m3_kv_codecs(model, default_codecs=(IdentityKVCodec(), IdentityKVCodec())):
                    ref_logits = model(input_ids=inp, use_cache=False).logits[0, es - 1 : -1].contiguous()
                for aname, (_desc, cmap, _meta) in arm_maps.items():
                    mon = monitors.setdefault((slen, aname), StratifiedArmMonitor())
                    if mon.aborted:
                        continue
                    if brake.check_or_stop():
                        stopped_early = True
                        break
                    with use_m3_kv_codecs(model, codec_map=cmap):
                        cand_logits = model(input_ids=inp, use_cache=False).logits[0, es - 1 : -1]
                    m = chunked_kld_and_nll(ref_logits, cand_logits, tgt)
                    arm_rows.setdefault((slen, aname, win.stratum), []).append(m)
                    mon.record(win.stratum, m["kld_mean"])
                    del cand_logits
                del ref_logits
                _empty_accelerator_cache(device)

    task_arms = _select_task_arms(mode, arm_maps)
    task_evals: dict[int, dict[str, Any]] = {}
    for slen in seq_lens:
        if stopped_early or brake.check_or_stop():
            stopped_early = True
            break
        if slen > 8192:
            continue
        task_evals[slen] = {}
        mcqs, niahs = corpus.longbench_mcqs.get(slen, []), corpus.niah_samples.get(slen, [])
        for aname in task_arms:
            mon = monitors.get((slen, aname))
            if aname != "identity" and mon is not None and mon.aborted:
                continue
            if brake.check_or_stop():
                stopped_early = True
                break
            cmap = {} if aname == "identity" else arm_maps[aname][1]
            t_arm0 = time.monotonic()
            mcq_res, mcq_s = evaluate_longbench_mcqs(model, mcqs, cmap, device, brake=brake)
            if mcq_s:
                stopped_early = True
                break
            niah_res, niah_s = evaluate_niah_samples(model, tok, niahs, cmap, device, brake=brake)
            _empty_accelerator_cache(device)
            if niah_s:
                stopped_early = True
                break
            task_evals[slen][aname] = {"longbench_v2_mcq": mcq_res, "niah": niah_res}
            print(f"[m3]   task_eval {run_key} slen={slen} arm={aname} mcq={mcq_res['hits']}/{mcq_res['n']} niah={niah_res['hits']}/{niah_res['n']} ({time.monotonic() - t_arm0:.1f}s)", flush=True)

    active_compute_s = time.monotonic() - t_c0
    results_summary: dict[str, Any] = {}
    for slen in seq_lens:
        skey = str(slen)
        results_summary[skey] = {}
        for aname, (desc, _cmap, meta) in arm_maps.items():
            mon = monitors.get((slen, aname))
            per_stratum = {st: _aggregate_metrics(arm_rows[(slen, aname, st)]) for st in EVAL_STRATA if arm_rows.get((slen, aname, st))}
            all_rows = [r for st in EVAL_STRATA for r in arm_rows.get((slen, aname, st), [])]
            entry: dict[str, Any] = {"description": desc, **meta, "aborted": bool(mon.aborted) if mon else False, "abort_reason": mon.abort_reason if mon else None, "overall": _aggregate_metrics(all_rows), "per_stratum": per_stratum, "tasks": task_evals.get(slen, {}).get(aname, {})}
            if skey in (meta.get("effective_bpb_by_seq_len") or {}):
                eb = meta["effective_bpb_by_seq_len"][skey]
                entry["tier_bpb"] = entry["bpb_avg"] = eb["effective_bpb"]
                entry["sandrune_padded_bpb"] = eb["sandrune_padded_bpb"]
            results_summary[skey][aname] = entry
        if "identity" in task_evals.get(slen, {}):
            results_summary[skey]["identity"] = {"family": "reference", "tier_bpb": 16.0, "bpb_avg": 16.0, "tasks": task_evals[slen]["identity"]}

    first_task_seq = next((s for s in seq_lens if s <= 8192), seq_lens[0])
    model_report = {
        "model_key": run_key, "hf_id": hf_id, "n_attn_layers": len(attn_layers),
        "partial_rope_layers": sorted(partial_rope_layers), "sliding_layers": sorted(sliding_layers),
        "expected_seq_lens": list(seq_lens), "expected_windows_per_stratum": eval_w,
        "expected_task_arms": list(task_arms), "expected_mcq_n": len(corpus.longbench_mcqs.get(first_task_seq, [])),
        "expected_niah_n": len(corpus.niah_samples.get(first_task_seq, [])),
        "identity_parity_max_diff": parity_diff, "model_dtype": dtype_name, "device": device.type, "revision": spec.get("revision"), "load_s": round(load_s, 2), "active_compute_s": round(active_compute_s, 2),
        "stopped_early_wall_brake": stopped_early, "calibration_summary": calib_summary,
        "head_probe_summary": head_probe, "corpus_fingerprints": corpus.fingerprints, "seq_len_results": results_summary,
    }
    if num_loops is not None:
        model_report["num_loops"] = int(num_loops)
        model_report["n_effective_layers"] = effective_layer_count(spec, num_loops)
    del model
    gc.collect()
    _empty_accelerator_cache(device)
    return model_report, smap


DEFAULT_MODELS = "dory2_4b,gemma4_e4b,selfforge_12b,lfm3"


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Moonshot M3 GPU/MPS/CPU evaluation runner.")
    ap.add_argument("--mode", choices=("diagnostic", "wide", "task_gate_2b", "law23_gate"), default="diagnostic")
    ap.add_argument("--models", type=str, default=DEFAULT_MODELS, help="Comma-separated MODEL_SPECS keys (2026 frontier default: Dory 2.0-4B num_loops=1..4, Gemma-4-E4B, SelfForge-12B-Dense, LFM3; looped specs sweep every num_loops; legacy fixture: qwen3)")
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="Execution device (default: auto -> cuda, else mps, else cpu)")
    ap.add_argument("--n-longbench", type=int, default=None, help="Override LongBench-v2 MCQ count per seq_len (>= 1)")
    ap.add_argument("--n-niah-repeats", type=int, default=None, help="Override NIAH repeats per depth (>= 1)")
    ap.add_argument("--max-wall-s", type=float, default=1400.0, help="Hard in-code wall-clock cap (seconds)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    t0 = time.monotonic()
    brake = WallBrake(start_monotonic=t0, max_wall_s=float(args.max_wall_s))
    device = _select_default_device(args.device)
    model_keys = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for mk in model_keys:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {mk!r}")
    model_runs = expand_model_runs(model_keys)
    run_keys = [rk for rk, _, _ in model_runs]

    out_models: dict[str, Any] = {}
    smaps: dict[str, dict[str, Any]] = {}
    total_active = 0.0
    wall_brake_triggered = False
    for run_key, mk, num_loops in model_runs:
        if brake.check_or_stop(reserve_s=60.0):
            wall_brake_triggered = True
            print(f"[m3] Wall-clock brake triggered before {run_key} ({brake.remaining_s():.1f}s remaining)", flush=True)
            break
        rep, smap = evaluate_model(
            mk,
            args.mode,
            brake,
            device,
            num_loops=num_loops,
            n_longbench=args.n_longbench,
            n_niah_repeats=args.n_niah_repeats,
        )
        out_models[run_key], smaps[run_key] = rep, smap
        total_active += float(rep["active_compute_s"])

    total_wall = time.monotonic() - t0
    if device.type == "cuda" and torch.cuda.is_available():
        peak_vram = float(torch.cuda.max_memory_allocated(0) / (1024**3))
        gpu_name = torch.cuda.get_device_name(0)
    elif device.type == "mps":
        drv_mem = getattr(getattr(torch, "mps", None), "driver_allocated_memory", None)
        peak_vram = float(drv_mem() / (1024**3)) if callable(drv_mem) else 0.0
        gpu_name = "apple_mps"
    else:
        peak_vram = 0.0
        gpu_name = "cpu"
    util_pct = min(100.0, max(0.0, 100.0 * total_active / max(1.0, total_wall)))
    expected_w = 0 if args.mode in ("task_gate_2b", "law23_gate") else (2 if args.mode == "diagnostic" else 3)
    passed, completion_audit = audit_run_completion(out_models, run_keys, expected_windows_per_stratum=expected_w, wall_brake_triggered_before_model=wall_brake_triggered)
    if args.mode != "task_gate_2b":
        for rk, smap in smaps.items():
            emit_json_artifact(f"sensitivity_map_{rk}.json", smap)
    results_name = (
        "law23_gate_results.json" if args.mode == "law23_gate"
        else ("task_gate_2b_results.json" if args.mode == "task_gate_2b"
              else ("pilot_results.json" if args.mode == "diagnostic" else "wide_results.json"))
    )
    emit_json_artifact(results_name, {
        "mode": args.mode, "passed": passed, "completion_audit": completion_audit,
        "gpu_name": gpu_name,
        "peak_vram_gib": round(peak_vram, 3), "total_wall_s": round(total_wall, 2),
        "active_compute_s": round(total_active, 2), "paid_resource_pct": round(util_pct, 2), "models": out_models,
    })
    print(f"[m3] Completed mode={args.mode} passed={passed} wall={total_wall:.1f}s active={total_active:.1f}s util={util_pct:.1f}% peak_vram={peak_vram:.2f}GiB", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
