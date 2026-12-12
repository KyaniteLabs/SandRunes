"""Colab GPU Phase 1 evaluation runner for Sandrune Moonshot M3.

Evaluates geometric KV codecs head-to-head against Sandrune's rotated KV baselines
(`src/llama-kv-cache.cpp` H128/H64 + Q4_0 / IQ4_NL and matched-bpb QK=32 quantizers)
on real weights (`LiquidAI/LFM3-1.7B` and `Qwen/Qwen3-4B`) and real held-out corpora.

Enforces:
  - Identity-hook parity check against native SDPA (< 1e-3 max logit diff)
  - Hard wall-clock brake (--max-wall-s) checked at every arm/window boundary
  - Stratified early-stop brake across >= 2 evaluation strata (prose_long, code_long, retrieval_long)
  - GPU utilization telemetry (active compute time / total runtime, peak VRAM)
  - Framed SHA-256-verified stdout artifact output for host-side verification before VM teardown
"""

from __future__ import annotations

import argparse
import gc
import math
import os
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

        _spec = importlib.util.spec_from_file_location(
            "m3_geom_kv",
            _SELF_DIR / "__init__.py",
            submodule_search_locations=[str(_SELF_DIR)],
        )
        assert _spec and _spec.loader
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules["m3_geom_kv"] = _pkg
        _spec.loader.exec_module(_pkg)
    __package__ = "m3_geom_kv"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import EVAL_STRATA
from .artifact_framing import emit_json_artifact
from .attention_hook import (
    CalibrationCollector,
    HeadProbeResult,
    M3QuantizedDynamicCache,
    use_m3_kv_codecs,
)
from .codecs import (
    AsymmetricKVCodec,
    BaseKVCodec,
    IdentityKVCodec,
    build_codec,
)
from .corpora import CorpusBundle, LongBenchMCQSample, NIAHSample, TokenWindowSample, load_corpus_bundle


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "lfm3": {
        "hf_id": "LiquidAI/LFM3-1.7B",
        "trust_remote_code": True,
        "seq_lens_diag": (4096,),
        "seq_lens_wide": (4096, 8192, 16384),
    },
    "qwen3": {
        "hf_id": "Qwen/Qwen3-4B",
        "trust_remote_code": False,
        "seq_lens_diag": (4096,),
        "seq_lens_wide": (4096, 8192),
    },
}


@dataclass
class WallBrake:
    start_monotonic: float
    max_wall_s: float

    def remaining_s(self) -> float:
        return self.max_wall_s - (time.monotonic() - self.start_monotonic)

    def check_or_stop(self, reserve_s: float = 45.0) -> bool:
        """Return True if wall-clock ceiling minus reserve has been reached."""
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
            self.aborted = True
            self.abort_reason = f"non-finite KLD ({kld_mean}) in stratum {stratum}"
            return True
        self.stratum_klds.setdefault(stratum, []).append(kld_mean)
        if len(self.stratum_klds) >= self.min_strata:
            bad_strata = [
                s for s, vals in self.stratum_klds.items() if (sum(vals) / len(vals)) > self.max_kld_nats
            ]
            if len(bad_strata) >= self.min_strata:
                self.aborted = True
                self.abort_reason = (
                    f"KLD > {self.max_kld_nats} nats across {len(bad_strata)} strata ({bad_strata})"
                )
                return True
        return False


def _get_attention_layers(model: Any) -> tuple[list[int], set[int], set[int]]:
    """Return (all_attn_layers, partial_rope_layers, sliding_layers)."""
    cfg = model.config
    layer_types = getattr(cfg, "layer_types", None)
    n_layers = int(cfg.num_hidden_layers)
    attn_layers: list[int] = []
    partial_rope: set[int] = set()
    sliding: set[int] = set()

    if layer_types is not None:
        rope_params = getattr(cfg, "rope_parameters", {}) or {}
        for il, ltype in enumerate(layer_types):
            if ltype in ("full_attention", "sliding_attention"):
                attn_layers.append(il)
                if ltype == "sliding_attention":
                    sliding.add(il)
                rp = rope_params.get(ltype, {})
                if isinstance(rp, dict) and float(rp.get("partial_rotary_factor", 1.0)) < 1.0:
                    partial_rope.add(il)
    else:
        attn_layers = list(range(n_layers))
    return attn_layers, partial_rope, sliding


@torch.inference_mode()
def chunked_kld_and_nll(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_tokens: int = 512,
) -> dict[str, Any]:
    """Compute exact full-vocab FP32 KL(p_ref || p_cand), NLL_ref, NLL_cand, top1 agreement.

    ref_logits, cand_logits: [T_eval, V]
    target_ids: [T_eval]
    """
    n_tok = ref_logits.shape[0]
    kld_vals: list[torch.Tensor] = []
    nll_ref_sum = 0.0
    nll_cand_sum = 0.0
    top1_hits = 0

    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        rl = ref_logits[start:end].float()
        cl = cand_logits[start:end].float()
        tgt = target_ids[start:end]

        log_p = F.log_softmax(rl, dim=-1)
        log_q = F.log_softmax(cl, dim=-1)
        p = torch.exp(log_p)
        # Exact KL(p || q) = sum p * (log p - log q)
        kld_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
        kld_vals.append(kld_tok.cpu())

        nll_ref_sum += float(-log_p.gather(-1, tgt.unsqueeze(-1)).sum().item())
        nll_cand_sum += float(-log_q.gather(-1, tgt.unsqueeze(-1)).sum().item())
        top1_hits += int((rl.argmax(dim=-1) == cl.argmax(dim=-1)).sum().item())

    all_kld = torch.cat(kld_vals, dim=0)
    kld_mean = float(all_kld.mean().item())
    kld_p95 = float(torch.quantile(all_kld, 0.95).item())
    kld_max = float(all_kld.max().item())
    ppl_ref = math.exp(min(20.0, nll_ref_sum / max(1, n_tok)))
    ppl_quant = math.exp(min(20.0, nll_cand_sum / max(1, n_tok)))
    return {
        "n_tokens": int(n_tok),
        "kld_mean": kld_mean,
        "kld_p95": kld_p95,
        "kld_max": kld_max,
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_quant,
        "delta_ppl": ppl_quant - ppl_ref,
        "top1_agree": float(top1_hits) / float(max(1, n_tok)),
        "_raw_kld": all_kld,
    }


@torch.inference_mode()
def verify_identity_parity(model: Any, tokenizer: Any, device: torch.device) -> float:
    """Verify M3 attention hook with IdentityKVCodec matches native SDPA (< 1e-3)."""
    ids = tokenizer.encode(
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
        return_tensors="pt",
    ).to(device)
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
    model: Any,
    calib_windows: list[TokenWindowSample],
    partial_rope_layers: set[int],
    device: torch.device,
    *,
    brake: WallBrake | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[str, Any], bool]:
    collector = CalibrationCollector(partial_rope_layers=partial_rope_layers)
    stopped = False
    with use_m3_kv_codecs(model, default_codecs=(IdentityKVCodec(), IdentityKVCodec()), calib_collector=collector):
        for w in calib_windows:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            inp = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            _ = model(input_ids=inp, use_cache=False)
    scales_k, scales_v, summary = collector.compute_equilibration_scales(rope_commute_k=False)
    scales_k_rope, _, _ = collector.compute_equilibration_scales(rope_commute_k=True)
    return scales_k, scales_v, scales_k_rope, summary, stopped


def _select_stratified_sensitivity_windows(calib_windows: list[TokenWindowSample]) -> list[TokenWindowSample]:
    """Select stratified calibration windows (1 prose + 1 code) rather than prefix-only."""
    selected: list[TokenWindowSample] = []
    seen_ids: set[str] = set()
    for target_stratum in ("calib_prose", "calib_code"):
        match = next((w for w in calib_windows if w.stratum == target_stratum), None)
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
    model: Any,
    calib_windows: list[TokenWindowSample],
    attn_layers: list[int],
    probe_codec_name: str,
    device: torch.device,
    *,
    calib_scales_k: dict[int, torch.Tensor],
    calib_scales_v: dict[int, torch.Tensor],
    partial_rope_layers: set[int],
    sliding_layers: set[int],
    brake: WallBrake | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Measure causal leave-one-layer-in sensitivity (K-only and V-only) + per-head probe."""
    probe_windows = _select_stratified_sensitivity_windows(calib_windows)
    probe_codec = build_codec(
        probe_codec_name,
        calib_scales_k=calib_scales_k,
        calib_scales_v=calib_scales_v,
        partial_rope_layers=partial_rope_layers,
    )
    identity = IdentityKVCodec()
    stopped = False

    # Compute reference logits and collect per-head logit/V RMSE probe under full probe_codec.
    ref_slices: list[tuple[torch.Tensor, torch.Tensor]] = []
    head_probe = HeadProbeResult()
    with use_m3_kv_codecs(model, default_codecs=(identity, identity)):
        for w in probe_windows:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            inp = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0]
            es = min(128, inp.shape[1] // 4)
            ref_slices.append((logits[es - 1 : -1].cpu(), inp[0, es:].cpu()))

    if not stopped:
        full_map = {il: (probe_codec, probe_codec) for il in attn_layers}
        with use_m3_kv_codecs(model, codec_map=full_map, probe_result=head_probe, probe_query_slice=64):
            for w in probe_windows:
                if brake is not None and brake.check_or_stop():
                    stopped = True
                    break
                inp = torch.tensor([w.input_ids], dtype=torch.long, device=device)
                _ = model(input_ids=inp, use_cache=False)

    # Leave-one-layer-in sweep: quantize ONLY layer `il` (K alone, then V alone).
    components: dict[str, Any] = {}
    for il in attn_layers:
        if stopped:
            break
        layer_kind = "sliding" if il in sliding_layers else ("partial_rope_full" if il in partial_rope_layers else "full")
        for kv_role in ("k", "v"):
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            cmap = {
                il: (probe_codec, identity) if kv_role == "k" else (identity, probe_codec)
            }
            klds: list[float] = []
            with use_m3_kv_codecs(model, codec_map=cmap, default_codecs=(identity, identity)):
                for idx, w in enumerate(probe_windows):
                    inp = torch.tensor([w.input_ids], dtype=torch.long, device=device)
                    es = min(128, inp.shape[1] // 4)
                    cand_slice = model(input_ids=inp, use_cache=False).logits[0, es - 1 : -1]
                    ref_slice, tgt = ref_slices[idx]
                    m = chunked_kld_and_nll(ref_slice.to(device), cand_slice, tgt.to(device))
                    klds.append(float(m["kld_mean"]))
            delta_kld = float(sum(klds) / max(1, len(klds)))
            cname = f"layer_{il:02d}_{kv_role}"
            components[cname] = {
                "layer_idx": il,
                "role": kv_role,
                "layer_type": layer_kind,
                "delta_metric": round(delta_kld, 6),
                "head_rmse": head_probe.layer_head_k_logit_rmse.get(il, []) if kv_role == "k" else head_probe.layer_head_v_rmse.get(il, []),
            }

    # Mark top-25% most sensitive components (and any layer > 1.5x median) as safe=False.
    vals = sorted(c["delta_metric"] for c in components.values())
    median_val = vals[len(vals) // 2] if vals else 0.0
    q75_val = vals[min(len(vals) - 1, int(0.75 * len(vals)))] if vals else 0.0
    thresh = max(q75_val, 1.5 * median_val, 1e-5)
    for c in components.values():
        c["safe"] = bool(c["delta_metric"] < thresh)

    smap = {
        "probe_codec": probe_codec_name,
        "probe_strata": [w.stratum for w in probe_windows],
        "metric_name": "delta_kld_nats",
        "median_delta_kld": round(median_val, 6),
        "safety_threshold_delta_kld": round(thresh, 6),
        "stopped_early_wall_brake": stopped,
        "components": components,
    }
    probe_summary = {
        "probe_codec": probe_codec_name,
        "probe_strata": [w.stratum for w in probe_windows],
        "layer_head_k_logit_rmse": {str(k): v for k, v in sorted(head_probe.layer_head_k_logit_rmse.items())},
        "layer_head_v_rmse": {str(k): v for k, v in sorted(head_probe.layer_head_v_rmse.items())},
    }
    return smap, probe_summary, stopped


@torch.inference_mode()
def evaluate_longbench_mcqs(
    model: Any,
    mcqs: list[LongBenchMCQSample],
    codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]],
    device: torch.device,
    *,
    brake: WallBrake | None = None,
) -> tuple[dict[str, Any], bool]:
    if not mcqs:
        return {"n": 0, "hits": 0, "accuracy": None}, False
    hits = 0
    done = 0
    stopped = False
    with use_m3_kv_codecs(model, codec_map=codec_map):
        for s in mcqs:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            inp = torch.tensor([s.prompt_ids], dtype=torch.long, device=device)
            last_logits = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            log_probs = F.log_softmax(last_logits, dim=-1)
            scores = {opt: float(log_probs[toks[0]].item()) for opt, toks in s.choice_ids.items()}
            pred = max(scores, key=lambda k: scores[k])
            if pred == s.gold_letter:
                hits += 1
            done += 1
    return {"n": done, "expected_n": len(mcqs), "hits": hits, "accuracy": (float(hits) / float(done)) if done else None}, stopped


@torch.inference_mode()
def evaluate_niah_samples(
    model: Any,
    tokenizer: Any,
    samples: list[NIAHSample],
    codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]],
    device: torch.device,
    *,
    brake: WallBrake | None = None,
) -> tuple[dict[str, Any], bool]:
    """Evaluate exact string match using M3QuantizedDynamicCache (quantize once on write)."""
    if not samples:
        return {"n": 0, "hits": 0, "accuracy": None, "by_depth": {}}, False
    prev_impl = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "sdpa"
    hits = 0
    done = 0
    stopped = False
    by_depth: dict[str, dict[str, int]] = {}
    try:
        for s in samples:
            if brake is not None and brake.check_or_stop():
                stopped = True
                break
            cache = M3QuantizedDynamicCache(codec_map, config=model.config)
            inp = torch.tensor([s.prompt_ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, past_key_values=cache, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            gen_ids = [next_tok]
            # Needles are ~12 chars (~5-8 tokens); 14 tokens gives clean margin.
            for _ in range(14):
                step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                out = model(input_ids=step_inp, past_key_values=cache, use_cache=True)
                next_tok = int(out.logits[0, -1].argmax().item())
                gen_ids.append(next_tok)
                decoded_so_far = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if s.needle_value in decoded_so_far or '"' in decoded_so_far:
                    break
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
            ok = s.needle_value in decoded
            if ok:
                hits += 1
            done += 1
            dk = f"{int(round(s.depth * 100))}pct"
            drec = by_depth.setdefault(dk, {"n": 0, "hits": 0})
            drec["n"] += 1
            drec["hits"] += int(ok)
    finally:
        if prev_impl is not None:
            model.config._attn_implementation = prev_impl
    return {
        "n": done,
        "expected_n": len(samples),
        "hits": hits,
        "accuracy": (float(hits) / float(done)) if done else None,
        "by_depth": by_depth,
    }, stopped


def compute_effective_model_bpb(
    codec_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]],
    attn_layers: list[int],
    sliding_layers: set[int],
    seq_len: int,
    *,
    sliding_window: int | None = 256,
    ubatch_pad: int = 512,
    head_dim: int = 128,
) -> dict[str, float]:
    """Compute exact slot-weighted effective KV bpb at seq_len (and Sandrune padded SWA ring bpb)."""
    tot_bytes_exact = 0.0
    tot_slots_exact = 0.0
    tot_bytes_padded = 0.0
    tot_slots_padded = 0.0

    for il in attn_layers:
        ck, cv = codec_map[il]
        bytes_per_slot = ck.spec.bytes_k_per_vec + cv.spec.bytes_v_per_vec
        if il in sliding_layers and sliding_window is not None and sliding_window > 0:
            slots_exact = float(min(seq_len, int(sliding_window)))
            slots_padded = float(min(seq_len, int(sliding_window) + int(ubatch_pad)))
        else:
            slots_exact = float(seq_len)
            slots_padded = float(seq_len)
        tot_bytes_exact += bytes_per_slot * slots_exact
        tot_slots_exact += slots_exact
        tot_bytes_padded += bytes_per_slot * slots_padded
        tot_slots_padded += slots_padded

    # Each slot holds 2 * head_dim elements (K + V).
    bpb_exact = (tot_bytes_exact * 8.0) / max(1.0, tot_slots_exact * 2.0 * float(head_dim))
    bpb_padded = (tot_bytes_padded * 8.0) / max(1.0, tot_slots_padded * 2.0 * float(head_dim))
    return {
        "effective_bpb": round(bpb_exact, 4),
        "sandrune_padded_bpb": round(bpb_padded, 4),
    }


def _build_selective_schedules(
    model_key: str,
    attn_layers: list[int],
    sliding_layers: set[int],
    smap: dict[str, Any],
    *,
    seq_lens: tuple[int, ...],
    sliding_window: int | None,
    calib_scales_k: dict[int, torch.Tensor],
    calib_scales_v: dict[int, torch.Tensor],
    partial_rope_layers: set[int],
) -> dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]]:
    """Construct Axis 2 component-granular selective schedules under strict exact + padded bpb caps."""
    comps = smap["components"]
    kw = dict(calib_scales_k=calib_scales_k, calib_scales_v=calib_scales_v, partial_rope_layers=partial_rope_layers)

    eq_iq4 = build_codec("equil_sandrune_rot_iq4_nl", **kw)
    eq_q8 = build_codec("equil_sandrune_rot_q8_0", **kw)
    eq3 = build_codec("geom_equil_rht_sph_3b", **kw)
    eq2 = build_codec("geom_equil_rht_sph_2b", **kw)

    schedules: dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]] = {}

    def _by_seq(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]]) -> dict[str, dict[str, float]]:
        return {
            str(sl): compute_effective_model_bpb(
                cmap, attn_layers, sliding_layers, sl, sliding_window=sliding_window
            )
            for sl in seq_lens
        }

    def _fits_budget(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], max_bpb: float) -> bool:
        for st in _by_seq(cmap).values():
            if st["effective_bpb"] > max_bpb + 1e-6 or st["sandrune_padded_bpb"] > max_bpb + 1e-6:
                return False
        return True

    def _set_comp(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], il: int, role: str, codec: BaseKVCodec) -> None:
        ck, cv = cmap[il]
        cmap[il] = (codec, cv) if role == "k" else (ck, codec)

    def _get_comp(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]], il: int, role: str) -> BaseKVCodec:
        return cmap[il][0] if role == "k" else cmap[il][1]

    def _comp_lists(cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]]) -> tuple[list[str], list[str]]:
        compressed_safe: list[str] = []
        protected: list[str] = []
        for il in attn_layers:
            for role in ("k", "v"):
                cname = f"layer_{il:02d}_{role}"
                b = _get_comp(cmap, il, role).spec.bpb_avg
                if b < 4.5 - 1e-6:
                    compressed_safe.append(cname)
                else:
                    protected.append(cname)
        return compressed_safe, protected

    def _register(
        sname: str,
        sdesc: str,
        cmap: dict[int, tuple[BaseKVCodec, BaseKVCodec]],
        *,
        budget_cap: float | None = None,
    ) -> None:
        by_seq = _by_seq(cmap)
        if budget_cap is not None:
            for skey, st in by_seq.items():
                assert st["effective_bpb"] <= budget_cap + 1e-6, (
                    f"{sname}@{skey}: effective_bpb={st['effective_bpb']} > {budget_cap}"
                )
                assert st["sandrune_padded_bpb"] <= budget_cap + 1e-6, (
                    f"{sname}@{skey}: sandrune_padded_bpb={st['sandrune_padded_bpb']} > {budget_cap}"
                )
        ref_sl = str(seq_lens[0])
        bpb_first = by_seq[ref_sl]["effective_bpb"]
        comp_list, prot_list = _comp_lists(cmap)
        schedules[sname] = (
            sdesc,
            cmap,
            {
                "tier_bpb": bpb_first,
                "bpb_avg": bpb_first,
                "effective_bpb_by_seq_len": by_seq,
                "compressed_components": comp_list,
                "protected_components": prot_list,
            },
        )

    _register(
        "asym_k_eq_iq4_v_eq_sph3",
        "Asymmetric K=Equil-Rot-IQ4_NL (72B) + V=Equil-Sph-3b (50B) -> 61B/slot (3.8125 bpb)",
        {il: (eq_iq4, eq3) for il in attn_layers},
        budget_cap=3.8125,
    )

    ranked_comps = sorted(
        [(il, role) for il in attn_layers for role in ("k", "v")],
        key=lambda ir: comps[f"layer_{ir[0]:02d}_{ir[1]}"]["delta_metric"],
        reverse=True,
    )

    # Schedule A (<= 4.50 bpb everywhere): ZERO safe=false components compressed (<4.50); upgrade unsafe to Q8 within budget.
    sel_45_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]] = {
        il: (
            eq_iq4 if not comps[f"layer_{il:02d}_k"].get("safe", False) else eq3,
            eq_iq4 if not comps[f"layer_{il:02d}_v"].get("safe", False) else eq3,
        )
        for il in attn_layers
    }
    if not _fits_budget(sel_45_map, 4.50):
        # Fallback if a map marks almost all components unsafe: fill descending safe components with eq3 until <=4.50.
        sel_45_map = {il: (eq_iq4, eq_iq4) for il in attn_layers}
        for il, role in reversed(ranked_comps):
            if comps[f"layer_{il:02d}_{role}"].get("safe", False):
                _set_comp(sel_45_map, il, role, eq3)
                if _fits_budget(sel_45_map, 4.50):
                    break
    for il, role in ranked_comps:
        if not comps[f"layer_{il:02d}_{role}"].get("safe", False):
            prev = _get_comp(sel_45_map, il, role)
            _set_comp(sel_45_map, il, role, eq_q8)
            if not _fits_budget(sel_45_map, 4.50):
                _set_comp(sel_45_map, il, role, prev)
    _register(
        "selective_sens_safe_q8_eq3_le4.5b",
        "Component-selective (<=4.50 bpb exact & padded): safe=false protected at Equil-Q8_0/IQ4_NL, safe=true at Equil-Sph-3b",
        sel_45_map,
        budget_cap=4.50,
    )

    # Schedule B (<= 3.50 bpb everywhere): ZERO safe=false components compressed below 4.50; safe=true at Sph-2b/3b.
    sel_35_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]] = {
        il: (
            eq_iq4 if not comps[f"layer_{il:02d}_k"].get("safe", False) else eq2,
            eq_iq4 if not comps[f"layer_{il:02d}_v"].get("safe", False) else eq2,
        )
        for il in attn_layers
    }
    if not _fits_budget(sel_35_map, 3.50):
        # Protect top unsafe components in budget descending if safe=false exceeds 3.50 at baseline.
        sel_35_map = {il: (eq2, eq2) for il in attn_layers}
        for il, role in ranked_comps:
            if not comps[f"layer_{il:02d}_{role}"].get("safe", False):
                prev = _get_comp(sel_35_map, il, role)
                _set_comp(sel_35_map, il, role, eq_iq4)
                if not _fits_budget(sel_35_map, 3.50):
                    _set_comp(sel_35_map, il, role, prev)
    for il, role in ranked_comps:
        if comps[f"layer_{il:02d}_{role}"].get("safe", False):
            prev = _get_comp(sel_35_map, il, role)
            _set_comp(sel_35_map, il, role, eq3)
            if not _fits_budget(sel_35_map, 3.50):
                _set_comp(sel_35_map, il, role, prev)
    _register(
        "selective_sens_safe_iq4_eq2_le3.5b",
        "Component-selective (<=3.50 bpb exact & padded): safe=false at Equil-IQ4_NL, safe=true filled greedily at Equil-Sph-3b/2b",
        sel_35_map,
        budget_cap=3.50,
    )

    # Schedule C (<= 3.50 bpb everywhere): Surgical top-outlier K/V protection over Equil-Sph-3b.
    surg_map: dict[int, tuple[BaseKVCodec, BaseKVCodec]] = {il: (eq3, eq3) for il in attn_layers}
    prot_codec = eq_q8 if model_key == "qwen3" else eq_iq4
    upgraded_names: list[str] = []
    for il, role in ranked_comps:
        prev = _get_comp(surg_map, il, role)
        _set_comp(surg_map, il, role, prot_codec)
        if _fits_budget(surg_map, 3.50):
            upgraded_names.append(f"L{il:02d}_{role}")
        else:
            _set_comp(surg_map, il, role, prev)
    _register(
        "selective_surgical_top_le3.5b",
        f"Surgical selective (<=3.50 bpb exact & padded): {len(upgraded_names)} top components ({upgraded_names[:4]}) at {'Equil-Q8_0' if model_key == 'qwen3' else 'Equil-IQ4_NL'}, rest at Equil-Sph-3b",
        surg_map,
        budget_cap=3.50,
    )

    if model_key == "lfm3" and sliding_layers:
        lfm_map = {
            il: ((IdentityKVCodec(), IdentityKVCodec()) if il in sliding_layers else (eq3, eq3))
            for il in attn_layers
        }
        _register(
            "lfm3_sliding_lossless_full_eq3b",
            "LFM3 sliding=256 lossless + full_attention Equil-Sph-3b (exact & padded slot-weighted bpb reported per seq_len)",
            lfm_map,
        )

    return schedules


def get_arm_list(mode: str, model_key: str) -> list[str]:
    if mode == "diagnostic":
        arms = [
            "norot_q4_0",
            "norot_iq4_nl",
            "sandrune_rot_q4_0",
            "sandrune_rot_iq4_nl",
            "sandrune_rot_u3_qk32",
            "sandrune_rot_ll3_qk32",
            "sandrune_rot_u2_qk32",
            "sandrune_rot_ll2_qk32",
            "geom_rht_spherical_4b",
            "geom_rht_spherical_3b",
            "geom_rht_spherical_2b",
            "geom_rht_turbo_prod_4b",
            "geom_rht_turbo_prod_3b",
            "geom_rht_turbo_prod_2b",
            "geom_polar_recursive_4b",
            "geom_polar_recursive_3b",
            "geom_polar_recursive_2b",
            "geom_d4_lattice_4b",
            "geom_d4_lattice_3b",
            "geom_d4_lattice_2b",
            "geom_equil_rht_sph_4b",
            "geom_equil_rht_sph_3b",
            "geom_equil_rht_sph_2b",
            "geom_equil_turbo_prod_3b",
            "geom_equil_turbo_prod_2b",
        ]
        if model_key == "lfm3":
            arms.extend([
                "geom_split_rope_nope_4b",
                "geom_split_rope_nope_3b",
                "geom_split_rope_nope_2b",
            ])
        return arms

    if mode == "task_gate_2b":
        return [
            "sandrune_rot_ll2_qk32",
            "equil_sandrune_rot_ll2_qk32",
            "geom_equil_rht_sph_2b",
            "geom_equil_d4_2b",
        ]

    # Wide sweep focuses on the de-confounded matched-bpb matrix after pruning pilot-falsified arms.
    return [
        "norot_q4_0",
        "sandrune_rot_q4_0",
        "sandrune_rot_iq4_nl",
        "sandrune_rot_u3_qk32",
        "sandrune_rot_ll3_qk32",
        "sandrune_rot_ll2_qk32",
        "equil_sandrune_rot_q8_0",
        "equil_sandrune_rot_q4_0",
        "equil_sandrune_rot_iq4_nl",
        "equil_sandrune_rot_ll3_qk32",
        "equil_sandrune_rot_ll2_qk32",
        "equil_rht_ll3_qk32",
        "geom_rht_spherical_3b",
        "geom_equil_rht_sph_4b",
        "geom_equil_rht_sph_3b",
        "geom_equil_rht_sph_2b",
        "geom_equil_d4_2b",
    ]


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_tok = sum(int(r["n_tokens"]) for r in rows)
    if tot_tok == 0:
        return {}
    raw_tensors = [r["_raw_kld"] for r in rows if "_raw_kld" in r]
    if raw_tensors:
        pooled = torch.cat(raw_tensors, dim=0)
        kld_p95 = float(torch.quantile(pooled, 0.95).item())
    else:
        kld_p95 = max(float(r["kld_p95"]) for r in rows)
    ppl_ref = math.exp(min(20.0, sum(math.log(max(float(r["ppl_ref"]), 1e-8)) * int(r["n_tokens"]) for r in rows) / tot_tok))
    ppl_quant = math.exp(min(20.0, sum(math.log(max(float(r["ppl_quant"]), 1e-8)) * int(r["n_tokens"]) for r in rows) / tot_tok))
    return {
        "n_windows": len(rows),
        "n_tokens": tot_tok,
        "kld_mean": sum(float(r["kld_mean"]) * int(r["n_tokens"]) for r in rows) / tot_tok,
        "kld_p95": kld_p95,
        "kld_max": max(float(r["kld_max"]) for r in rows),
        "ppl_ref": ppl_ref,
        "ppl_quant": ppl_quant,
        "delta_ppl": ppl_quant - ppl_ref,
        "top1_agree": sum(float(r["top1_agree"]) * int(r["n_tokens"]) for r in rows) / tot_tok,
    }


def audit_run_completion(
    out_models: dict[str, Any],
    expected_model_keys: list[str],
    *,
    expected_windows_per_stratum: int,
    wall_brake_triggered_before_model: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed completion audit: refuses truncated, empty, or partial runs."""
    issues: list[str] = []
    if wall_brake_triggered_before_model:
        issues.append("wall_brake_triggered_before_model")
    missing_models = [mk for mk in expected_model_keys if mk not in out_models]
    if missing_models:
        issues.append(f"missing_models={missing_models}")

    for mk, rep in out_models.items():
        if rep.get("stopped_early_wall_brake"):
            issues.append(f"{mk}:stopped_early_wall_brake")
        expected_seqs = rep.get("expected_seq_lens") or []
        seq_results = rep.get("seq_len_results") or {}
        expected_task_arms = set(rep.get("expected_task_arms") or [])
        expected_mcq = int(rep.get("expected_mcq_n", 0))
        expected_niah = int(rep.get("expected_niah_n", 0))

        for slen in expected_seqs:
            skey = str(slen)
            if skey not in seq_results:
                issues.append(f"{mk}:missing_seq_len_{skey}")
                continue
            arms = seq_results[skey]
            if int(slen) <= 8192:
                for taname in expected_task_arms:
                    if taname not in arms:
                        issues.append(f"{mk}:{skey}:{taname}:missing_task_arm")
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
                            issues.append(
                                f"{mk}:{skey}:{aname}:incomplete_{st}({st_rec.get('n_windows')}<{expected_windows_per_stratum})"
                            )
                if int(slen) <= 8192 and aname in expected_task_arms:
                    trec = arec.get("tasks") or {}
                    mcq_n = int((trec.get("longbench_v2_mcq") or {}).get("n", 0))
                    niah_n = int((trec.get("niah") or {}).get("n", 0))
                    if mcq_n < expected_mcq:
                        issues.append(f"{mk}:{skey}:{aname}:incomplete_mcq({mcq_n}<{expected_mcq})")
                    if niah_n < expected_niah:
                        issues.append(f"{mk}:{skey}:{aname}:incomplete_niah({niah_n}<{expected_niah})")

    return (len(issues) == 0), {"ok": len(issues) == 0, "issues": issues}


@torch.inference_mode()
def evaluate_model(
    model_key: str,
    mode: str,
    brake: WallBrake,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    print(f"[m3] Loading {hf_id} (mode={mode})...", flush=True)
    t_load0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=spec["trust_remote_code"])
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=spec["trust_remote_code"],
    ).to(device)
    model.eval()
    load_s = time.monotonic() - t_load0
    print(f"[m3] Loaded {hf_id} in {load_s:.1f}s", flush=True)

    active_compute_s = 0.0
    t_c0 = time.monotonic()
    parity_diff = verify_identity_parity(model, tok, device)
    print(f"[m3] Identity parity verified on {model_key}: max_diff={parity_diff:.3e}", flush=True)

    attn_layers, partial_rope_layers, sliding_layers = _get_attention_layers(model)
    if mode == "task_gate_2b":
        seq_lens = (4096, 8192)
        eval_w_per_stratum = 0
        calib_w = 6
        n_lb = 12
        n_niah_rep = 2
        corpus_split = "wide_confirm"
    else:
        seq_lens = spec["seq_lens_diag"] if mode == "diagnostic" else spec["seq_lens_wide"]
        if mode == "wide" and model_key == "lfm3":
            # Check GPU VRAM headroom for 16K on LFM3.
            if torch.cuda.is_available():
                vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if vram_gib < 20.0:
                    seq_lens = (4096, 8192)
        eval_w_per_stratum = 2 if mode == "diagnostic" else 3
        calib_w = 4 if mode == "diagnostic" else 6
        n_lb = 6 if mode == "diagnostic" else 12
        n_niah_rep = 1 if mode == "diagnostic" else 2
        corpus_split = "wide_confirm" if mode == "wide" else "diagnostic"

    corpus: CorpusBundle = load_corpus_bundle(
        tok,
        seq_lens=seq_lens,
        calib_windows=calib_w,
        calib_seq_len=2048,
        eval_windows_per_stratum=eval_w_per_stratum,
        n_longbench=n_lb,
        n_niah_repeats=n_niah_rep,
        eval_split=corpus_split,
    )

    scales_k, scales_v, scales_k_rope, calib_summary, calib_stopped = run_calibration(
        model, corpus.calib_windows, partial_rope_layers, device, brake=brake
    )
    print(
        f"[m3] Calibrated {model_key}: {len(scales_k)} K / {len(scales_v)} V layers (stopped={calib_stopped})",
        flush=True,
    )
    stopped_early = calib_stopped
    if mode == "task_gate_2b":
        smap = {"model": hf_id, "skipped": True, "reason": "task_gate_2b"}
        head_probe = {}
    else:
        smap, head_probe, sens_stopped = run_sensitivity_sweep(
            model,
            corpus.calib_windows,
            attn_layers,
            probe_codec_name="geom_rht_spherical_2b",
            device=device,
            calib_scales_k=scales_k,
            calib_scales_v=scales_v,
            partial_rope_layers=partial_rope_layers,
            sliding_layers=sliding_layers,
            brake=brake,
        )
        stopped_early = stopped_early or sens_stopped
        smap["model"] = hf_id

    arm_names = get_arm_list(mode, model_key)
    codec_kw = dict(calib_scales_k=scales_k, calib_scales_v=scales_v, partial_rope_layers=partial_rope_layers)

    arm_maps: dict[str, tuple[str, dict[int, tuple[BaseKVCodec, BaseKVCodec]], dict[str, Any]]] = {}
    for aname in arm_names:
        c = build_codec(aname, **codec_kw)
        arm_maps[aname] = (
            c.spec.description,
            {il: (c, c) for il in attn_layers},
            {
                "family": c.spec.family,
                "tier_bpb": c.spec.tier_bpb,
                "bpb_k": c.spec.bpb_k,
                "bpb_v": c.spec.bpb_v,
                "bpb_avg": c.spec.bpb_avg,
                "bytes_k": c.spec.bytes_k_per_vec,
                "bytes_v": c.spec.bytes_v_per_vec,
            },
        )

    if mode != "task_gate_2b":
        # Also test RoPE-commuting runtime diagonal equilibration variants (paired [j, j+D/2] vs unrestricted [D]).
        c_eq_rc = build_codec("geom_equil_rht_sph_3b", calib_scales_k=scales_k_rope, calib_scales_v=scales_v, partial_rope_layers=partial_rope_layers)
        arm_maps["geom_equil_rc_sph_3b"] = (
            "Paired RoPE-commuting runtime equilibrated RHT + 3b Spherical (runtime Q scale)",
            {il: (c_eq_rc, c_eq_rc) for il in attn_layers},
            {"family": "G5a_equil_rope_commute", "tier_bpb": 3.5, "bpb_k": 3.125, "bpb_v": 3.125, "bpb_avg": 3.125, "bytes_k": 50.0, "bytes_v": 50.0},
        )
        c_eq_rc_iq4 = build_codec("equil_sandrune_rot_iq4_nl", calib_scales_k=scales_k_rope, calib_scales_v=scales_v, partial_rope_layers=partial_rope_layers)
        arm_maps["equil_rc_sandrune_rot_iq4_nl"] = (
            "Paired RoPE-commuting runtime equilibrated Sandrune Rotated IQ4_NL (runtime Q scale)",
            {il: (c_eq_rc_iq4, c_eq_rc_iq4) for il in attn_layers},
            {"family": "equil_baseline_rope_commute", "tier_bpb": 4.5, "bpb_k": 4.5, "bpb_v": 4.5, "bpb_avg": 4.5, "bytes_k": 72.0, "bytes_v": 72.0},
        )

    if mode == "wide":
        sliding_win = getattr(model.config, "sliding_window", 256)
        sel_schedules = _build_selective_schedules(
            model_key,
            attn_layers,
            sliding_layers,
            smap,
            seq_lens=seq_lens,
            sliding_window=sliding_win,
            calib_scales_k=scales_k,
            calib_scales_v=scales_v,
            partial_rope_layers=partial_rope_layers,
        )
        for sname, (sdesc, smap_layers, smeta) in sel_schedules.items():
            arm_maps[sname] = (
                sdesc,
                smap_layers,
                {"family": "Axis2_selective", **smeta},
            )

    # Evaluate per (seq_len, window) keeping ONE ref_logits tensor hot on GPU.
    arm_rows: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    monitors: dict[tuple[int, str], StratifiedArmMonitor] = {}

    if eval_w_per_stratum > 0:
        for slen in seq_lens:
            if stopped_early or brake.check_or_stop():
                stopped_early = True
                break
            windows_by_stratum = corpus.eval_windows[slen]
            # Interleave strata round-robin so stratified abort guard sees >=2 strata immediately.
            max_w = max((len(v) for v in windows_by_stratum.values()), default=0)
            interleaved: list[TokenWindowSample] = []
            for wi in range(max_w):
                for st in EVAL_STRATA:
                    wlist = windows_by_stratum.get(st, [])
                    if wi < len(wlist):
                        interleaved.append(wlist[wi])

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
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if stopped_early:
                break

    # Evaluate LongBench-v2 MCQ & NIAH on key representative arms (baseline + top geometric + selective).
    if mode == "task_gate_2b":
        task_arms = [
            "identity",
            "sandrune_rot_ll2_qk32",
            "equil_sandrune_rot_ll2_qk32",
            "geom_equil_rht_sph_2b",
            "geom_equil_d4_2b",
        ]
    else:
        task_arms = ["identity", "sandrune_rot_q4_0", "sandrune_rot_iq4_nl", "sandrune_rot_ll3_qk32", "sandrune_rot_ll2_qk32"]
        diag_task_cands = (
            "geom_rht_spherical_4b",
            "geom_rht_spherical_3b",
            "geom_rht_turbo_prod_4b",
            "geom_rht_turbo_prod_3b",
            "geom_equil_rht_sph_3b",
            "geom_split_rope_nope_3b",
        )
        wide_task_cands = (
            "sandrune_rot_u3_qk32",
            "equil_sandrune_rot_iq4_nl",
            "equil_rc_sandrune_rot_iq4_nl",
            "equil_sandrune_rot_ll3_qk32",
            "equil_rht_ll3_qk32",
            "geom_equil_rht_sph_4b",
            "geom_equil_rht_sph_3b",
            "asym_k_eq_iq4_v_eq_sph3",
            "selective_sens_safe_q8_eq3_le4.5b",
            "selective_sens_safe_iq4_eq2_le3.5b",
            "selective_surgical_top_le3.5b",
            "lfm3_sliding_lossless_full_eq3b",
        )
        for cand in (diag_task_cands if mode == "diagnostic" else wide_task_cands):
            if cand in arm_maps:
                task_arms.append(cand)

    task_evals: dict[int, dict[str, Any]] = {}
    for slen in seq_lens:
        if stopped_early or brake.check_or_stop():
            stopped_early = True
            break
        # Keep NIAH / MCQ at <= 8192 for fast bounded runtime; LFM3 16K tests KLD/PPL scaling.
        if slen > 8192:
            continue
        task_evals[slen] = {}
        mcqs = corpus.longbench_mcqs.get(slen, [])
        niahs = corpus.niah_samples.get(slen, [])
        for aname in task_arms:
            mon = monitors.get((slen, aname))
            if aname != "identity" and mon is not None and mon.aborted:
                continue
            if brake.check_or_stop():
                stopped_early = True
                break
            cmap = {} if aname == "identity" else arm_maps[aname][1]
            t_arm0 = time.monotonic()
            mcq_res, mcq_stopped = evaluate_longbench_mcqs(model, mcqs, cmap, device, brake=brake)
            if mcq_stopped:
                stopped_early = True
                break
            niah_res, niah_stopped = evaluate_niah_samples(model, tok, niahs, cmap, device, brake=brake)
            if niah_stopped:
                stopped_early = True
                break
            task_evals[slen][aname] = {"longbench_v2_mcq": mcq_res, "niah": niah_res}
            print(
                f"[m3]   task_eval {model_key} slen={slen} arm={aname} "
                f"mcq={mcq_res['hits']}/{mcq_res['n']} niah={niah_res['hits']}/{niah_res['n']} "
                f"({time.monotonic() - t_arm0:.1f}s)",
                flush=True,
            )

    active_compute_s += time.monotonic() - t_c0

    # Assemble structured results per (seq_len, arm).
    results_summary: dict[str, Any] = {}
    for slen in seq_lens:
        skey = str(slen)
        results_summary[skey] = {}
        for aname, (desc, _cmap, meta) in arm_maps.items():
            mon = monitors.get((slen, aname))
            per_stratum: dict[str, Any] = {}
            all_rows: list[dict[str, Any]] = []
            for st in EVAL_STRATA:
                rlist = arm_rows.get((slen, aname, st), [])
                if rlist:
                    per_stratum[st] = _aggregate_metrics(rlist)
                    all_rows.extend(rlist)
            overall = _aggregate_metrics(all_rows)
            arm_entry: dict[str, Any] = {
                "description": desc,
                **meta,
                "aborted": bool(mon.aborted) if mon else False,
                "abort_reason": mon.abort_reason if mon else None,
                "overall": overall,
                "per_stratum": per_stratum,
                "tasks": task_evals.get(slen, {}).get(aname, {}),
            }
            if "effective_bpb_by_seq_len" in meta and skey in meta["effective_bpb_by_seq_len"]:
                arm_entry["tier_bpb"] = meta["effective_bpb_by_seq_len"][skey]["effective_bpb"]
                arm_entry["bpb_avg"] = meta["effective_bpb_by_seq_len"][skey]["effective_bpb"]
                arm_entry["sandrune_padded_bpb"] = meta["effective_bpb_by_seq_len"][skey]["sandrune_padded_bpb"]
            results_summary[skey][aname] = arm_entry

    if "identity" in task_evals.get(seq_lens[0], {}):
        for slen, tmap in task_evals.items():
            if "identity" in tmap:
                results_summary[str(slen)]["identity"] = {
                    "family": "reference",
                    "tier_bpb": 16.0,
                    "bpb_avg": 16.0,
                    "tasks": tmap["identity"],
                }

    first_task_seq = next((s for s in seq_lens if s <= 8192), seq_lens[0])
    model_report = {
        "model_key": model_key,
        "hf_id": hf_id,
        "n_attn_layers": len(attn_layers),
        "partial_rope_layers": sorted(partial_rope_layers),
        "sliding_layers": sorted(sliding_layers),
        "expected_seq_lens": list(seq_lens),
        "expected_windows_per_stratum": eval_w_per_stratum,
        "expected_task_arms": list(task_arms),
        "expected_mcq_n": len(corpus.longbench_mcqs.get(first_task_seq, [])),
        "expected_niah_n": len(corpus.niah_samples.get(first_task_seq, [])),
        "identity_parity_max_diff": parity_diff,
        "load_s": round(load_s, 2),
        "active_compute_s": round(active_compute_s, 2),
        "stopped_early_wall_brake": stopped_early,
        "calibration_summary": calib_summary,
        "head_probe_summary": head_probe,
        "corpus_fingerprints": corpus.fingerprints,
        "seq_len_results": results_summary,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model_report, smap


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Moonshot M3 Colab GPU evaluation runner.")
    ap.add_argument("--mode", choices=("diagnostic", "wide", "task_gate_2b"), default="diagnostic")
    ap.add_argument("--models", type=str, default="lfm3,qwen3", help="Comma-separated model keys")
    ap.add_argument("--max-wall-s", type=float, default=1400.0, help="Hard in-code wall-clock cap (seconds)")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    brake = WallBrake(start_monotonic=t0, max_wall_s=float(args.max_wall_s))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    model_keys = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for mk in model_keys:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {mk!r}")

    out_models: dict[str, Any] = {}
    smaps: dict[str, dict[str, Any]] = {}
    total_active_compute_s = 0.0

    wall_brake_triggered = False
    for mk in model_keys:
        if brake.check_or_stop(reserve_s=60.0):
            wall_brake_triggered = True
            print(f"[m3] Wall-clock brake triggered before {mk} ({brake.remaining_s():.1f}s remaining)", flush=True)
            break
        rep, smap = evaluate_model(mk, args.mode, brake, device)
        out_models[mk] = rep
        smaps[mk] = smap
        total_active_compute_s += float(rep["active_compute_s"])

    total_wall_s = time.monotonic() - t0
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
    )
    paid_resource_pct = min(100.0, max(0.0, 100.0 * total_active_compute_s / max(1.0, total_wall_s)))
    expected_w = 0 if args.mode == "task_gate_2b" else (2 if args.mode == "diagnostic" else 3)
    passed, completion_audit = audit_run_completion(
        out_models,
        model_keys,
        expected_windows_per_stratum=expected_w,
        wall_brake_triggered_before_model=wall_brake_triggered,
    )

    # Emit sensitivity maps first so wide-stage org-run-gate receipts can reference them directly.
    if args.mode != "task_gate_2b":
        for mk, smap in smaps.items():
            emit_json_artifact(f"sensitivity_map_{mk}.json", smap)

    results_name = (
        "task_gate_2b_results.json"
        if args.mode == "task_gate_2b"
        else ("pilot_results.json" if args.mode == "diagnostic" else "wide_results.json")
    )
    bundle_out = {
        "mode": args.mode,
        "passed": passed,
        "completion_audit": completion_audit,
        "gpu_name": gpu_name,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "total_wall_s": round(total_wall_s, 2),
        "active_compute_s": round(total_active_compute_s, 2),
        "paid_resource_pct": round(paid_resource_pct, 2),
        "models": out_models,
    }
    emit_json_artifact(results_name, bundle_out)
    print(
        f"[m3] Completed mode={args.mode} passed={passed} wall={total_wall_s:.1f}s active={total_active_compute_s:.1f}s "
        f"util={paid_resource_pct:.1f}% peak_vram={peak_vram_gib:.2f}GiB",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
