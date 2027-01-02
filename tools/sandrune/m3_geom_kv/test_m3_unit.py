"""Unit & mathematical-invariant tests for Sandrune Moonshot M3."""

from __future__ import annotations

import json
import math
import time
import unittest
from pathlib import Path

import pytest
import torch

from m3_geom_kv import KVALUES_IQ4NL
from m3_geom_kv.artifact_framing import format_framed_artifact, parse_framed_artifacts, write_verified_artifacts
from m3_geom_kv.codecs import (
    IdentityKVCodec,
    build_codec,
    d4_codebook_256,
    d4_lattice_quant,
    fwht,
    fwht_butterfly,
    hadamard_matrix,
    polar_recursive_bit_count,
    polar_recursive_quant,
    quant_dequant_iq4_nl,
    quant_dequant_q4_0,
    rht_forward,
    rht_inverse,
    rope_nope_indices,
    spherical_mse_quant,
    split_rope_nope_quant,
    turbo_prod_quant,
)
from m3_geom_kv.eval_m3 import StratifiedArmMonitor, WallBrake, chunked_kld_and_nll
from m3_geom_kv.roofline_vulkan_fa import evaluate_roofline


def _ref_ggml_gen_hadamard(n: int) -> torch.Tensor:
    """Direct port of src/llama-kv-cache.cpp:23-59 ggml_gen_hadamard."""
    data = torch.zeros((n, n), dtype=torch.float32)
    data[0, 0] = 1.0 / math.sqrt(float(n))
    s = 1
    while s < n:
        for i in range(s):
            for j in range(s):
                v = data[i, j].item()
                data[i + s, j] = v
                data[i, j + s] = v
                data[i + s, j + s] = -v
        s *= 2
    return data


def _ref_copy_to_quant_q4_0(x_32: list[float]) -> list[float]:
    """Direct scalar port of copy_to_quant.comp:50-73."""
    amax = 0.0
    vmax = 0.0
    for v in x_32:
        if amax < abs(v):
            amax = abs(v)
            vmax = v
    d = vmax / -8.0
    inv_d = (1.0 / d) if d != 0.0 else 0.0
    d_fp16 = float(torch.tensor(d, dtype=torch.float16).item())
    out = []
    for v in x_32:
        xi = min(15, int(v * inv_d + 8.5))
        out.append(d_fp16 * (xi - 8.0))
    return out


def _ref_copy_to_quant_iq4_nl(x_32: list[float]) -> list[float]:
    """Direct scalar port of copy_to_quant.comp:241-286."""
    amax = 0.0
    vmax = 0.0
    for v in x_32:
        if amax < abs(v):
            amax = abs(v)
            vmax = v
    d = vmax / float(KVALUES_IQ4NL[0])
    inv_d = (1.0 / d) if d != 0.0 else 0.0
    sumqx = 0.0
    sumq2 = 0.0
    chosen = []
    for v in x_32:
        val = v * inv_d
        if val <= KVALUES_IQ4NL[0]:
            idx = 0
        elif val >= KVALUES_IQ4NL[15]:
            idx = 15
        else:
            ml, mu = 0, 15
            while mu - ml > 1:
                mav = (ml + mu) // 2
                if val < KVALUES_IQ4NL[mav]:
                    mu = mav
                else:
                    ml = mav
            idx = (mu - 1) if (val - KVALUES_IQ4NL[mu - 1] < KVALUES_IQ4NL[mu] - val) else mu
        kv = float(KVALUES_IQ4NL[idx])
        chosen.append(kv)
        w = v * v
        sumqx += w * kv * v
        sumq2 += w * kv * kv
    d_opt = (sumqx / sumq2) if sumq2 > 0.0 else d
    d_fp16 = float(torch.tensor(d_opt, dtype=torch.float16).item())
    return [d_fp16 * kv for kv in chosen]


def test_hadamard_matches_ggml_gen_hadamard() -> None:
    for n in (64, 128):
        h_ref = _ref_ggml_gen_hadamard(n)
        h_mod = hadamard_matrix(n)
        assert torch.max(torch.abs(h_ref - h_mod)).item() < 1e-6
        # Orthonormal & involution: H^2 = I
        ident = h_mod @ h_mod
        assert torch.max(torch.abs(ident - torch.eye(n))).item() < 1e-5

        gen = torch.Generator().manual_seed(42 + n)
        x = torch.randn(5, 128, generator=gen)
        y_mat = fwht(x, block_size=n)
        y_but = fwht_butterfly(x, block_size=n)
        assert torch.max(torch.abs(y_mat - y_but)).item() < 1e-5
        x_back = fwht(y_mat, block_size=n)
        assert torch.max(torch.abs(x_back - x)).item() < 1e-5


def test_q4_0_and_iq4_nl_match_vulkan_shader() -> None:
    gen = torch.Generator().manual_seed(1234)
    x = torch.randn(8, 128, generator=gen) * 0.75
    q4_vec = quant_dequant_q4_0(x)
    iq4_vec = quant_dequant_iq4_nl(x)

    for row_i in range(x.shape[0]):
        for blk_i in range(4):
            sl = x[row_i, blk_i * 32 : (blk_i + 1) * 32].tolist()
            ref_q4 = torch.tensor(_ref_copy_to_quant_q4_0(sl))
            ref_iq4 = torch.tensor(_ref_copy_to_quant_iq4_nl(sl))
            assert torch.max(torch.abs(q4_vec[row_i, blk_i * 32 : (blk_i + 1) * 32] - ref_q4)).item() < 1e-5
            assert torch.max(torch.abs(iq4_vec[row_i, blk_i * 32 : (blk_i + 1) * 32] - ref_iq4)).item() < 1e-5


def test_iq4_nl_exact_midpoint_upper_tiebreak() -> None:
    """Finding #5: exact midpoint (-127 + -104)/2 = -115.5 with scale=1 chooses upper index -104."""
    vec = torch.zeros(32, dtype=torch.float32)
    vec[0] = -127.0  # forces d_init = -127 / -127 = 1.0
    vec[1] = -115.5  # exact midpoint between KVALUES_IQ4NL[0]=-127 and KVALUES_IQ4NL[1]=-104
    out = quant_dequant_iq4_nl(vec)
    ref = torch.tensor(_ref_copy_to_quant_iq4_nl(vec.tolist()))
    assert torch.max(torch.abs(out - ref)).item() < 1e-5
    # Index 1 must select upper index -104 (ratio -104 / -127 under WLS d_opt).
    assert abs((out[1] / out[0]).item() - (104.0 / 127.0)) < 1e-4


def test_rht_inner_product_and_rope_nope_partition() -> None:
    gen = torch.Generator().manual_seed(77)
    q = torch.randn(2, 4, 16, 128, generator=gen)
    k = torch.randn(2, 4, 16, 128, generator=gen)
    qy, qs = rht_forward(q, layer_idx=3, tag="ip_test", block_size=128)
    ky, ks = rht_forward(k, layer_idx=3, tag="ip_test", block_size=128)
    ip_orig = (q * k).sum(dim=-1)
    ip_rot = (qy * ky).sum(dim=-1)
    assert torch.max(torch.abs(ip_orig - ip_rot)).item() < 1e-4

    k_back = rht_inverse(ky, ks, block_size=128)
    assert torch.max(torch.abs(k_back - k)).item() < 1e-5

    rope_idx, nope_idx = rope_nope_indices(128, 0.5)
    assert rope_idx[:4] == [0, 1, 2, 3] and rope_idx[31] == 31 and rope_idx[32] == 64 and rope_idx[-1] == 95
    assert nope_idx[0] == 32 and nope_idx[31] == 63 and nope_idx[32] == 96 and nope_idx[-1] == 127
    assert sorted(rope_idx + nope_idx) == list(range(128))

    # High-bit check or sanity check on split_rope_nope_quant preserves shape and finiteness
    k_srn = split_rope_nope_quant(k, layer_idx=2, tag="srn", bits_rope=4, bits_nope=4)
    assert k_srn.shape == k.shape and torch.isfinite(k_srn).all()


def test_turbo_prod_qjl_unbiased_inner_product() -> None:
    # Verify E[<q, k_eff>] eliminates 1b Spherical MSE's radial shrinkage AND is conditionally
    # unbiased even on 1-sparse residual vector e_1 (Finding #3: zero 25% RHT sparse bias).
    e1 = torch.zeros(1, 1, 1, 128, dtype=torch.float32)
    e1[0, 0, 0, 0] = 1.0
    est_e1 = torch.zeros(512)
    for seed_idx in range(512):
        k_eff_e1 = turbo_prod_quant(e1, bits=2, layer_idx=2000 + seed_idx, tag="e1_mc")
        est_e1[seed_idx] = k_eff_e1[0, 0, 0, 0]
    mean_e1 = float(est_e1.mean().item())
    se_e1 = float(est_e1.std().item()) / math.sqrt(512.0)
    assert abs(mean_e1 - 1.0) < max(3.5 * se_e1, 0.08), f"1-sparse e1 bias={mean_e1 - 1.0:.4f}"

    gen = torch.Generator().manual_seed(999)
    k_base = torch.randn(32, 128, generator=gen)
    q_base = k_base + 0.5 * torch.randn(32, 128, generator=gen)
    true_ip = (q_base * k_base).sum(dim=-1)

    y_rot = k_base.unsqueeze(0).unsqueeze(0)
    mse_only = spherical_mse_quant(y_rot, bits=1)[0, 0]
    bias_mse = float(((q_base * mse_only).sum(dim=-1) - true_ip).mean().item())

    est_ips = torch.zeros(256, 32)
    for seed_idx in range(256):
        k_eff = turbo_prod_quant(y_rot, bits=2, layer_idx=1000 + seed_idx, tag="mc")[0, 0]
        est_ips[seed_idx] = (q_base * k_eff).sum(dim=-1)

    mean_est = est_ips.mean(dim=0)
    bias_turbo = float((mean_est - true_ip).mean().item())
    assert abs(bias_mse) > 20.0
    assert abs(bias_turbo) < 0.05 * abs(bias_mse)


def test_polar_bit_budget_and_roundtrip() -> None:
    assert polar_recursive_bit_count(4) <= 576  # 72 B
    assert polar_recursive_bit_count(3) <= 448  # 56 B
    assert polar_recursive_bit_count(2) <= 320  # 40 B

    gen = torch.Generator().manual_seed(555)
    x = torch.randn(16, 128, generator=gen)
    y_4 = polar_recursive_quant(x, bits=4)
    y_3 = polar_recursive_quant(x, bits=3)
    y_2 = polar_recursive_quant(x, bits=2)
    err4 = float(((x - y_4) ** 2).mean().item())
    err3 = float(((x - y_3) ** 2).mean().item())
    err2 = float(((x - y_2) ** 2).mean().item())
    assert err4 < err3 < err2 < 0.25


def test_d4_cardinality_boundary_and_voronoi_mse() -> None:
    cb2 = d4_codebook_256()
    assert cb2.shape[0] <= 256 and cb2.shape[1] == 4
    assert ((cb2.sum(dim=-1).to(torch.int64) & 1) == 0).all()
    # Finding #11: exact antipodal symmetry -> coordinate sums are zero and every -v exists.
    assert torch.equal(cb2.sum(dim=0), torch.zeros(4))
    rows = {tuple(int(v) for v in row.tolist()) for row in cb2}
    for row in rows:
        assert (-row[0], -row[1], -row[2], -row[3]) in rows

    gen = torch.Generator().manual_seed(888)
    g = torch.randn(1024, 128, generator=gen)
    u = g / torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    mses_d4 = {}
    mses_sph = {}
    for b in (2, 3, 4):
        u_hat = d4_lattice_quant(u, bits=b)
        u_sph = spherical_mse_quant(u, bits=b)
        assert torch.isfinite(u_hat).all()
        mses_d4[b] = float(((u - u_hat) ** 2).mean().item())
        mses_sph[b] = float(((u - u_sph) ** 2).mean().item())
    assert mses_d4[4] < mses_d4[3] < mses_d4[2]
    assert mses_d4[2] <= mses_sph[2] * 1.02
    assert mses_d4[3] <= mses_sph[3] * 1.02


def test_all_codecs_byte_budgets_and_roofline() -> None:
    tier_max = {4.5: 72.0, 3.5: 56.0, 2.5: 40.0}
    names = [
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
        "geom_split_rope_nope_4b",
        "geom_split_rope_nope_3b",
        "geom_split_rope_nope_2b",
    ]
    x = torch.randn(1, 4, 8, 128)
    for name in names:
        c = build_codec(name, partial_rope_layers={2})
        assert c.spec.bpb_avg <= c.spec.tier_bpb + 1e-9
        assert 0.5 * (c.spec.bytes_k_per_vec + c.spec.bytes_v_per_vec) <= tier_max[c.spec.tier_bpb] + 1e-9
        xk = c(x, layer_idx=2, kind="k")
        xv = c(x, layer_idx=2, kind="v")
        assert xk.shape == x.shape and xv.shape == x.shape
        assert torch.isfinite(xk).all() and torch.isfinite(xv).all()

    # Finding #6 & #7 & #8: self-consistent Q4 vs Q4 == 1.0 across GQA=4 & GQA=8,
    # pure attention AI_W = 14.22 at GQA=4, and kv_len sensitivity.
    rf4 = evaluate_roofline(kv_len=8192, gqa_ratio=4)
    rf8 = evaluate_roofline(kv_len=8192, gqa_ratio=8)
    rf64k = evaluate_roofline(kv_len=65536, gqa_ratio=4)
    by4 = {r["codec_name"]: r for r in rf4["codecs"]}
    by8 = {r["codec_name"]: r for r in rf8["codecs"]}
    by64k = {r["codec_name"]: r for r in rf64k["codecs"]}

    assert abs(by4["sandrune_rot_q4_0"]["useful_attn_ai_w"] - 14.22) < 0.02
    for gname, gstats in by4["sandrune_rot_q4_0"]["per_gpu"].items():
        assert gstats["pred_speedup_vs_q4_0"] == 1.0
    for gname, gstats in by8["sandrune_rot_q4_0"]["per_gpu"].items():
        assert gstats["pred_speedup_vs_q4_0"] == 1.0

    # D4-3b LUT is 15,844 B (+ base shmem), fits in 32 KiB AGX shmem; D4-4b exceeds shmem.
    assert by4["geom_d4_lattice_3b"]["extra_shmem_bytes"] == 3961 * 4
    assert by4["geom_d4_lattice_3b"]["shmem_ok_all_gpus"] is True
    assert by4["geom_d4_lattice_4b"]["shmem_ok_all_gpus"] is False
    assert by4["geom_rht_spherical_4b"]["vulkan_fa_compiled_verified"] is False
    # kv_len changes amortized split-K/Pi@Q time.
    t8k = by4["geom_rht_turbo_prod_4b"]["per_gpu"]["Apple M1 Pro (Honeykrisp AGX)"]["t_total_ns_per_tok"]
    t64k = by64k["geom_rht_turbo_prod_4b"]["per_gpu"]["Apple M1 Pro (Honeykrisp AGX)"]["t_total_ns_per_tok"]
    assert t8k != t64k


def test_artifact_framing_and_corruption_rejection(tmp_path: Path) -> None:
    payload = b'{"hello": "world", "val": 123}\n'
    framed = "noise log line\n" + format_framed_artifact("test_res.json", payload) + "\nmore logs\n"
    manifest = write_verified_artifacts(framed, tmp_path)
    assert manifest["test_res.json"]["bytes"] == len(payload)
    assert (tmp_path / "test_res.json").read_bytes() == payload

    # Planted SHA-256 / header / payload corruptions must all fail closed.
    bad_hdr = framed.replace("sha256=", "sha256=0000")[:-20]
    with pytest.raises(ValueError):
        parse_framed_artifacts(bad_hdr)

    # Valid 64-hex header with wrong digest must fail closed.
    import hashlib
    real_sha = hashlib.sha256(payload).hexdigest()
    wrong_sha = ("0" if real_sha[0] != "0" else "1") + real_sha[1:]
    bad_sha = framed.replace(real_sha, wrong_sha)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        parse_framed_artifacts(bad_sha)


def test_kld_zero_identity_and_stratified_early_stop() -> None:
    logits = torch.randn(32, 100)
    tgt = torch.randint(0, 100, (32,))
    m = chunked_kld_and_nll(logits, logits, tgt, chunk_tokens=16)
    assert m["kld_mean"] < 1e-6
    assert m["top1_agree"] == 1.0
    assert abs(m["delta_ppl"]) < 1e-5

    # Stratified brake must NOT fire on 1 stratum alone, and MUST fire when >= 2 strata fail.
    mon = StratifiedArmMonitor(max_kld_nats=2.0, min_strata=2)
    assert mon.record("prose_long", 5.0) is False
    assert mon.aborted is False
    assert mon.record("code_long", 2.5) is True
    assert mon.aborted is True

    # Wall brake test.
    brake = WallBrake(start_monotonic=time.monotonic() - 100.0, max_wall_s=120.0)
    assert brake.check_or_stop(reserve_s=30.0) is True


def test_pooled_p95_completion_audit_and_lfm3_slot_bpb() -> None:
    """Verify Findings #1, #4, #9: pooled p95, fail-closed completion audit, LFM3 slot-weighted bpb."""
    from m3_geom_kv.eval_m3 import (
        _aggregate_metrics,
        _select_stratified_sensitivity_windows,
        audit_run_completion,
        compute_effective_model_bpb,
    )
    from m3_geom_kv.corpora import TokenWindowSample

    # Finding #9: pooled p95 is quantile over pooled tokens, NOT max(window_p95).
    r1 = {"n_tokens": 100, "kld_mean": 0.1, "kld_p95": 10.0, "kld_max": 12.0, "ppl_ref": 5.0, "ppl_quant": 5.5, "top1_agree": 0.9, "_raw_kld": torch.zeros(100)}
    r2 = {"n_tokens": 100, "kld_mean": 0.1, "kld_p95": 0.2, "kld_max": 0.3, "ppl_ref": 5.0, "ppl_quant": 5.5, "top1_agree": 0.9, "_raw_kld": torch.ones(100) * 0.1}
    agg = _aggregate_metrics([r1, r2])
    assert abs(agg["kld_p95"] - 0.1) < 1e-5

    # Stratified sensitivity selection picks prose + code rather than prefix-only prose.
    cw = [
        TokenWindowSample("calib_prose", "p0", [1] * 16, 4),
        TokenWindowSample("calib_prose", "p1", [1] * 16, 4),
        TokenWindowSample("calib_code", "c0", [1] * 16, 4),
    ]
    sel = _select_stratified_sensitivity_windows(cw)
    assert [w.stratum for w in sel] == ["calib_prose", "calib_code"]

    # Finding #4: LFM3 6-full + 5-sliding lossless SWA + Split-RoPE/NoPE-3b effective bpb.
    srn3 = build_codec("geom_split_rope_nope_3b", partial_rope_layers={2, 6, 10, 14, 18, 22})
    sph3 = build_codec("geom_rht_spherical_3b")
    ident = IdentityKVCodec()
    full_l = [2, 6, 10, 14, 18, 22]
    sliding_l = {4, 8, 12, 16, 20}
    attn_l = sorted(full_l + list(sliding_l))
    cmap = {il: ((ident, ident) if il in sliding_l else (srn3, sph3)) for il in attn_l}
    assert abs(compute_effective_model_bpb(cmap, attn_l, sliding_l, 4096)["effective_bpb"] - 3.8218) < 0.001
    assert abs(compute_effective_model_bpb(cmap, attn_l, sliding_l, 8192)["effective_bpb"] - 3.5127) < 0.001
    assert abs(compute_effective_model_bpb(cmap, attn_l, sliding_l, 16384)["effective_bpb"] - 3.3522) < 0.001

    # Finding #1: incomplete or wall-braked run must return passed=False.
    bad_models = {
        "lfm3": {
            "stopped_early_wall_brake": True,
            "expected_seq_lens": [4096],
            "expected_task_arms": ["sandrune_rot_q4_0"],
            "expected_mcq_n": 6,
            "expected_niah_n": 5,
            "seq_len_results": {"4096": {"sandrune_rot_q4_0": {"aborted": False, "per_stratum": {}, "tasks": {}}}},
        }
    }
    ok, audit = audit_run_completion(bad_models, ["lfm3", "qwen3"], expected_windows_per_stratum=2)
    assert ok is False and len(audit["issues"]) >= 2


def test_hook_and_quantized_cache_integration_qwen3() -> None:
    """Exercise attention_hook, calibration, sensitivity sweep, MCQ, and NIAH cache on real Qwen3ForCausalLM."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from m3_geom_kv.corpora import LongBenchMCQSample, NIAHSample, TokenWindowSample
    from m3_geom_kv.eval_m3 import (
        evaluate_longbench_mcqs,
        evaluate_niah_samples,
        run_calibration,
        run_sensitivity_sweep,
        verify_identity_parity,
    )

    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg).eval()

    class _DummyTok:
        def encode(self, txt: str, return_tensors: str | None = None, add_special_tokens: bool = True):
            ids = [10 + (ord(c) % 200) for c in txt[:32]] or [10, 11]
            if return_tensors == "pt":
                return torch.tensor([ids], dtype=torch.long)
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(65 + (int(i) % 26)) for i in ids)

    tok = _DummyTok()
    diff = verify_identity_parity(model, tok, torch.device("cpu"))
    assert diff < 1e-4

    calib = [
        TokenWindowSample("calib_prose", "c0", [10 + (i % 200) for i in range(64)], 16),
        TokenWindowSample("calib_code", "c1", [20 + (i % 190) for i in range(64)], 16),
    ]
    sk, sv, sk_rc, summary, _ = run_calibration(model, calib, set(), torch.device("cpu"))
    assert set(sk.keys()) == {0, 1}
    assert sk[0].shape == (1, 2, 1, 128)
    assert sk_rc[0].shape == (1, 2, 1, 128)
    assert "0" in summary["layers"]

    smap, probe, _ = run_sensitivity_sweep(
        model,
        calib,
        [0, 1],
        probe_codec_name="geom_rht_spherical_2b",
        device=torch.device("cpu"),
        calib_scales_k=sk,
        calib_scales_v=sv,
        partial_rope_layers=set(),
        sliding_layers=set(),
    )
    assert set(smap["components"].keys()) == {"layer_00_k", "layer_00_v", "layer_01_k", "layer_01_v"}
    assert all(isinstance(v["safe"], bool) and math.isfinite(v["delta_metric"]) for v in smap["components"].values())
    assert "0" in probe["layer_head_k_logit_rmse"]

    c4 = build_codec("geom_rht_spherical_4b")
    cmap = {0: (c4, c4), 1: (c4, c4)}
    mcq = LongBenchMCQSample(
        "m0", "code", "py", [1, 2, 3, 4, 5], {"A": [6], "B": [7], "C": [8], "D": [9]}, "A"
    )
    mcq_res, _ = evaluate_longbench_mcqs(model, [mcq], cmap, torch.device("cpu"))
    assert mcq_res["n"] == 1

    niah = NIAHSample("n0", 0.5, "K", "VAL", [1, 2, 3, 4, 5, 6])
    niah_res, _ = evaluate_niah_samples(model, tok, [niah], cmap, torch.device("cpu"))
    assert niah_res["n"] == 1


def test_hook_and_quantized_cache_integration_lfm3_hybrid() -> None:
    """Exercise hybrid conv + partial-RoPE full + sliding_window Lfm3ForCausalLM hook & cache."""
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from m3_geom_kv.corpora import NIAHSample, TokenWindowSample
    from m3_geom_kv.eval_m3 import (
        MODEL_SPECS,
        _ensure_transformers_kernel_fallback_compat,
        _get_attention_layers,
        evaluate_niah_samples,
        run_calibration,
        run_sensitivity_sweep,
        verify_identity_parity,
    )

    _ensure_transformers_kernel_fallback_compat()
    rev = MODEL_SPECS["lfm3"]["revision"]
    cfg = AutoConfig.from_pretrained("LiquidAI/LFM3-1.7B", revision=rev, trust_remote_code=True)
    cfg.num_hidden_layers = 4
    cfg.layer_types = ["conv", "full_attention", "sliding_attention", "conv"]
    cfg.hidden_size = 512
    cfg.intermediate_size = 1024
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 128
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.bos_token_id = 1
    cfg.eos_token_id = 2
    cfg.sliding_window = 16
    cfg._attn_implementation = "sdpa"
    cls = get_class_from_dynamic_module("modeling_lfm3.Lfm3ForCausalLM", "LiquidAI/LFM3-1.7B", revision=rev)
    model = cls(cfg).eval()

    class _DummyTok:
        def encode(self, txt: str, return_tensors: str | None = None, add_special_tokens: bool = True):
            ids = [10 + (ord(c) % 200) for c in txt[:32]] or [10, 11]
            if return_tensors == "pt":
                return torch.tensor([ids], dtype=torch.long)
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(65 + (int(i) % 26)) for i in ids)

    tok = _DummyTok()
    diff = verify_identity_parity(model, tok, torch.device("cpu"))
    assert diff < 1e-5

    attn_layers, partial_rope, sliding = _get_attention_layers(model)
    assert attn_layers == [1, 2]
    assert partial_rope == {1}
    assert sliding == {2}

    calib = [TokenWindowSample("calib_prose", "c0", [10 + (i % 200) for i in range(64)], 16)]
    sk, sv, sk_rc, _, _ = run_calibration(model, calib, partial_rope, torch.device("cpu"))
    smap, _, _ = run_sensitivity_sweep(
        model,
        calib,
        attn_layers,
        probe_codec_name="geom_rht_spherical_2b",
        device=torch.device("cpu"),
        calib_scales_k=sk,
        calib_scales_v=sv,
        partial_rope_layers=partial_rope,
        sliding_layers=sliding,
    )
    assert set(smap["components"].keys()) == {"layer_01_k", "layer_01_v", "layer_02_k", "layer_02_v"}
    srn = build_codec("geom_split_rope_nope_3b", partial_rope_layers=partial_rope)
    cmap = {1: (srn, srn), 2: (srn, srn)}
    niah = NIAHSample("n0", 0.5, "K", "VAL", [1, 2, 3, 4, 5, 6])
    res, _ = evaluate_niah_samples(model, tok, [niah], cmap, torch.device("cpu"))
    assert res["n"] == 1


def test_colab_flat_bundle_entrypoint(tmp_path: Path) -> None:
    """Verify eval_m3.py runs directly when extracted into /content/bundle/ (not named m3_geom_kv)."""
    import shutil
    import subprocess
    import sys

    src_dir = Path(__file__).resolve().parent
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    for p in src_dir.glob("*.py"):
        shutil.copy2(p, bundle_dir / p.name)
    proc = subprocess.run(
        [sys.executable, str(bundle_dir / "eval_m3.py"), "--help"],
        cwd=str(bundle_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--max-wall-s" in proc.stdout


def test_equilibrated_baselines_and_surgical_selective_budgets() -> None:
    """Verify Astra-remediated equilibrated baselines, roofline parity, strict selective budgets, and safe-only targeting."""
    import json
    from m3_geom_kv.codecs import build_codec
    from m3_geom_kv.eval_m3 import _build_selective_schedules, get_arm_list
    from m3_geom_kv.roofline_vulkan_fa import evaluate_roofline

    x = torch.randn(1, 4, 8, 128)
    ones_k = {0: torch.ones(1, 4, 1, 128)}
    ones_v = {0: torch.ones(1, 4, 1, 128)}
    pairs = [
        ("equil_sandrune_rot_q4_0", "sandrune_rot_q4_0", 72.0, 4.5),
        ("equil_sandrune_rot_iq4_nl", "sandrune_rot_iq4_nl", 72.0, 4.5),
        ("equil_sandrune_rot_q8_0", "sandrune_rot_q8_0", 136.0, 8.5),
        ("equil_sandrune_rot_ll3_qk32", "sandrune_rot_ll3_qk32", 56.0, 3.5),
        ("equil_sandrune_rot_ll2_qk32", "sandrune_rot_ll2_qk32", 40.0, 2.5),
    ]
    for eq_name, base_name, exp_bytes, exp_bpb in pairs:
        eq_c = build_codec(eq_name, calib_scales_k=ones_k, calib_scales_v=ones_v)
        base_c = build_codec(base_name)
        assert eq_c.spec.bytes_k_per_vec == exp_bytes
        assert eq_c.spec.bytes_v_per_vec == exp_bytes
        assert eq_c.spec.bpb_avg == exp_bpb
        assert torch.max(torch.abs(eq_c(x, 0, "k") - base_c(x, 0, "k"))).item() < 1e-6
        assert torch.max(torch.abs(eq_c(x, 0, "v") - base_c(x, 0, "v"))).item() < 1e-6

    rht_ll3 = build_codec("equil_rht_ll3_qk32", calib_scales_k=ones_k, calib_scales_v=ones_v)
    assert rht_ll3.spec.bytes_k_per_vec == 56.0 and rht_ll3.spec.bpb_avg == 3.5
    assert torch.isfinite(rht_ll3(x, 0, "k")).all()

    d4_eq = build_codec("geom_equil_d4_2b", calib_scales_k=ones_k, calib_scales_v=ones_v)
    assert d4_eq.spec.bytes_k_per_vec == 34.0
    assert d4_eq.spec.bpb_avg == 2.125

    wide_arms = get_arm_list("wide", "lfm3")
    assert "equil_sandrune_rot_q8_0" in wide_arms and "equil_rht_ll3_qk32" in wide_arms

    rf = evaluate_roofline(kv_len=8192, gqa_ratio=4)
    assert "mixed_selective_notes" in rf
    by_name = {r["codec_name"]: r for r in rf["codecs"]}
    assert by_name["sandrune_rot_q4_0"]["q_online_flops_per_qhead"] == 1664
    assert by_name["equil_rc_sandrune_rot_iq4_nl"]["q_online_flops_per_qhead"] == 1664 + 128
    assert by_name["geom_equil_rht_sph_3b"]["q_online_flops_per_qhead"] == 2 * 896 + 128
    for needed in (
        "equil_sandrune_rot_q4_0",
        "equil_sandrune_rot_iq4_nl",
        "equil_rc_sandrune_rot_iq4_nl",
        "equil_sandrune_rot_ll3_qk32",
        "equil_sandrune_rot_ll2_qk32",
        "equil_rht_ll3_qk32",
        "geom_equil_d4_2b",
    ):
        assert needed in by_name
        assert by_name[needed]["shmem_ok_all_gpus"] is True

    # Load actual pilot_v1 sensitivity maps if present, else realistic mirror maps.
    pilot_dir = Path(__file__).resolve().parent / "results" / "pilot_v1"
    q_smap_path = pilot_dir / "sensitivity_map_qwen3.json"
    l_smap_path = pilot_dir / "sensitivity_map_lfm3.json"
    qwen_layers = list(range(36))
    lfm_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    lfm_sliding = {4, 8, 12, 16, 20}

    qwen_smap = (
        json.loads(q_smap_path.read_text())
        if q_smap_path.is_file()
        else {
            "components": {
                f"layer_{il:02d}_{role}": {"delta_metric": 1.1 if (il == 0 and role == "k") else float(36 - il) * 0.001, "safe": not (role == "k" and il < 18)}
                for il in qwen_layers
                for role in ("k", "v")
            }
        }
    )
    lfm_smap = (
        json.loads(l_smap_path.read_text())
        if l_smap_path.is_file()
        else {
            "components": {
                f"layer_{il:02d}_{role}": {
                    "delta_metric": 0.28 if (il == 2 and role == "k") else (0.14 if (il == 2 and role == "v") else float(30 - il) * 0.002),
                    "safe": f"layer_{il:02d}_{role}" not in {"layer_02_k", "layer_02_v", "layer_06_k", "layer_04_k", "layer_06_v", "layer_14_k"},
                }
                for il in lfm_layers
                for role in ("k", "v")
            }
        }
    )

    qwen_sched = _build_selective_schedules(
        "qwen3",
        qwen_layers,
        set(),
        qwen_smap,
        seq_lens=(4096, 8192),
        sliding_window=None,
        calib_scales_k={il: torch.ones(1, 8, 1, 128) for il in qwen_layers},
        calib_scales_v={il: torch.ones(1, 8, 1, 128) for il in qwen_layers},
        partial_rope_layers=set(),
    )
    lfm_sched = _build_selective_schedules(
        "lfm3",
        lfm_layers,
        lfm_sliding,
        lfm_smap,
        seq_lens=(4096, 8192, 16384),
        sliding_window=256,
        calib_scales_k={il: torch.ones(1, 4, 1, 128) for il in lfm_layers},
        calib_scales_v={il: torch.ones(1, 4, 1, 128) for il in lfm_layers},
        partial_rope_layers={2, 6, 10, 14, 18, 22},
    )

    for label, sched, smap in (("qwen3", qwen_sched, qwen_smap), ("lfm3", lfm_sched, lfm_smap)):
        assert abs(sched["asym_k_eq_iq4_v_eq_sph3"][2]["tier_bpb"] - 3.8125) < 1e-6
        caps = {
            "selective_sens_safe_q8_eq3_le4.5b": 4.50,
            "selective_sens_safe_iq4_eq2_le3.5b": 3.50,
            "selective_surgical_top_le3.5b": 3.50,
        }
        for sname, cap in caps.items():
            meta = sched[sname][2]
            for skey, bstats in meta["effective_bpb_by_seq_len"].items():
                assert bstats["effective_bpb"] <= cap + 1e-6, f"{label}:{sname}@{skey} eff={bstats['effective_bpb']}"
                assert bstats["sandrune_padded_bpb"] <= cap + 1e-6, f"{label}:{sname}@{skey} pad={bstats['sandrune_padded_bpb']}"
        for sname in ("selective_sens_safe_q8_eq3_le4.5b", "selective_sens_safe_iq4_eq2_le3.5b"):
            for comp in sched[sname][2]["compressed_components"]:
                assert smap["components"][comp]["safe"] is True, f"{label}:{sname} compressed unsafe {comp}"

    assert "lfm3_sliding_lossless_full_eq3b" in lfm_sched


def test_wide_confirm_corpus_disjoint_and_fingerprinted() -> None:
    """Verify Finding #4: wide_confirm skips pilot prefix, is cross-seq_len disjoint, and records SHA-256 hashes."""
    from m3_geom_kv.corpora import assemble_corpus_bundle_from_texts

    class _SeqTok:
        eos_token_id = 2
        bos_token_id = 1

        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 200) for c in txt]

    # Unique per-file content ensures distinct non-overlapping chunks across streams.
    wt_cal = [f"cal_prose_{i}_" + ("A" * 120 + chr(65 + (i % 26))) for i in range(60)]
    wt_ev = [f"eval_prose_{i}_" + ("B" * 200 + chr(65 + (i % 26)) + str(i * 17)) for i in range(300)]
    cp_cal = [f"cal_code_{i}_" + ("C" * 120 + chr(97 + (i % 26))) for i in range(60)]
    cp_ev = [f"eval_code_{i}_" + ("D" * 200 + chr(97 + (i % 26)) + str(i * 31)) for i in range(300)]
    cp_niah = [f"niah_hay_{i}_" + ("E" * 200 + str(i * 43)) for i in range(90)]
    lb_rows = [
        {
            "_id": f"lb_{i}",
            "domain": "code",
            "sub_domain": "repo",
            "context": f"lb_ctx_{i}_" + ("F" * 400 + str(i * 59)),
            "question": f"Q{i}?",
            "choice_A": "1",
            "choice_B": "2",
            "choice_C": "3",
            "choice_D": "4",
            "answer": "A",
        }
        for i in range(60)
    ]

    diag = assemble_corpus_bundle_from_texts(
        _SeqTok(),
        wt_calib_texts=wt_cal,
        wt_eval_texts=wt_ev,
        cp_calib_texts=cp_cal,
        cp_eval_texts=cp_ev,
        cp_niah_texts=cp_niah,
        lb_ordered=lb_rows,
        seq_lens=(64,),
        calib_windows=4,
        calib_seq_len=32,
        eval_windows_per_stratum=2,
        n_longbench=6,
        n_niah_repeats=1,
        eval_split="diagnostic",
    )
    wide = assemble_corpus_bundle_from_texts(
        _SeqTok(),
        wt_calib_texts=wt_cal,
        wt_eval_texts=wt_ev,
        cp_calib_texts=cp_cal,
        cp_eval_texts=cp_ev,
        cp_niah_texts=cp_niah,
        lb_ordered=lb_rows,
        seq_lens=(64, 128),
        calib_windows=4,
        calib_seq_len=32,
        eval_windows_per_stratum=2,
        n_longbench=12,
        n_niah_repeats=2,
        eval_split="wide_confirm",
    )
    assert diag.fingerprints is not None and wide.fingerprints is not None
    assert wide.fingerprints["calib_eval_window_overlap"] == 0
    assert wide.fingerprints["cross_seq_len_window_overlap"] == 0
    diag_mcqs = set(diag.fingerprints["longbench_mcq_ids_by_seq"]["64"])
    wide_mcqs = set(wide.fingerprints["longbench_mcq_ids_by_seq"]["64"])
    assert diag_mcqs.isdisjoint(wide_mcqs)
    diag_niahs = set(diag.fingerprints["niah_prompt_hashes_by_seq"]["64"])
    wide_niahs = set(wide.fingerprints["niah_prompt_hashes_by_seq"]["64"])
    assert diag_niahs.isdisjoint(wide_niahs)


def test_skvp_exporter_roundtrip_and_fail_closed(tmp_path: Path) -> None:
    """Verify SKVP v1 binary wire format, LFM3 component routing, and fail-closed parser checks."""
    import json
    import struct

    from m3_geom_kv.export_skv import (
        GGML_TYPE_IDS,
        build_layout_from_args,
        build_skv_policy,
        inspect_gguf_kv_layout,
        read_skv,
        validate_skv,
        write_skv,
    )

    kv_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    layout = build_layout_from_args(24, kv_layers, n_head_kv=4, head_dim_k=128, head_dim_v=128)

    # 1. Identity mode: -1 types/rots and 1.0 scales strictly on KV layers.
    id_pol = build_skv_policy(layout, mode="identity")
    id_path = tmp_path / "lfm3_id.skv"
    write_skv(id_pol, id_path)
    summary = validate_skv(id_path, layout)
    assert summary["equil_layers"] == 11
    rt = read_skv(id_path)
    assert rt.layers[0].d_k == [] and rt.layers[0].n_rot_k == -1
    assert len(rt.layers[2].d_k) == 4 * 128 and all(x == 1.0 for x in rt.layers[2].d_k)
    assert len(rt.layers[2].d_v) == 4 * 128 and all(x == 1.0 for x in rt.layers[2].d_v)

    # 2. Sensitivity mixed mode on real wide_v1 LFM3 sensitivity map.
    sens_json = Path(__file__).resolve().parent / "results" / "wide_v1" / "sensitivity_map_lfm3.json"
    if sens_json.exists():
        mix_pol = build_skv_policy(
            layout,
            mode="sensitivity_mixed",
            sensitivity_json=sens_json,
            test_fixture_scales=True,
        )
        mix_path = tmp_path / "lfm3_mix.skv"
        write_skv(mix_pol, mix_path)
        mix_rt = read_skv(mix_path)
        # L04-K is unsafe -> Q8_0 (8), L04-V is safe -> IQ4_NL (20)
        assert mix_rt.layers[4].type_k == GGML_TYPE_IDS["q8_0"]
        assert mix_rt.layers[4].type_v == GGML_TYPE_IDS["iq4_nl"]
        # L14-K is unsafe -> Q8_0 (8), L14-V is safe -> IQ4_NL (20)
        assert mix_rt.layers[14].type_k == GGML_TYPE_IDS["q8_0"]
        assert mix_rt.layers[14].type_v == GGML_TYPE_IDS["iq4_nl"]
        # L02-K/V both unsafe -> Q8_0, L08-K/V both safe -> IQ4_NL
        assert mix_rt.layers[2].type_k == GGML_TYPE_IDS["q8_0"]
        assert mix_rt.layers[2].type_v == GGML_TYPE_IDS["q8_0"]
        assert mix_rt.layers[8].type_k == GGML_TYPE_IDS["iq4_nl"]
        assert mix_rt.layers[8].type_v == GGML_TYPE_IDS["iq4_nl"]
        # Equilibration fixture scales should include both signs and stay within [1e-6, 1e6]
        assert any(v < 0.0 for v in mix_rt.layers[4].d_k)
        assert any(v > 0.0 for v in mix_rt.layers[4].d_k)
    else:
        # Fallback if test file copied standalone
        fake_sens = tmp_path / "sens.json"
        fake_sens.write_text(json.dumps({
            "components": {
                "layer_04_k": {"layer_idx": 4, "role": "k", "safe": False},
                "layer_04_v": {"layer_idx": 4, "role": "v", "safe": True},
            }
        }), encoding="utf-8")
        mix_pol = build_skv_policy(layout, mode="sensitivity_mixed", sensitivity_json=fake_sens)
        assert mix_pol.layers[4].type_k == GGML_TYPE_IDS["q8_0"]
        assert mix_pol.layers[4].type_v == GGML_TYPE_IDS["iq4_nl"]

    # 3. Synthetic minimal GGUF v3 header parsing test (no external deps)
    gguf_path = tmp_path / "mini.gguf"
    def _gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    kvs = (
        _gstr("general.architecture") + struct.pack("<I", 8) + _gstr("lfm3")
        + _gstr("lfm3.block_count") + struct.pack("<II", 4, 2)
        + _gstr("lfm3.attention.head_count_kv") + struct.pack("<IIQII", 9, 4, 2, 0, 4)
        + _gstr("lfm3.attention.key_length") + struct.pack("<II", 4, 128)
        + _gstr("lfm3.attention.value_length") + struct.pack("<II", 4, 128)
    )
    gguf_path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 5) + kvs)
    parsed_layout = inspect_gguf_kv_layout(gguf_path)
    assert parsed_layout.arch == "lfm3"
    assert parsed_layout.n_head_kv_per_layer == [0, 4]
    assert parsed_layout.head_dim_k == 128 and parsed_layout.head_dim_v == 128

    # 4. Fail-closed checks on corrupted SKVP files
    raw = bytearray(id_path.read_bytes())
    bad_magic = tmp_path / "bad_magic.skv"
    bad_magic.write_bytes(b"NOPE" + raw[4:])
    with pytest.raises(ValueError, match="Invalid SKVP header"):
        read_skv(bad_magic)

    trunc = tmp_path / "trunc.skv"
    trunc.write_bytes(bytes(raw[:-4]))
    with pytest.raises(ValueError):
        read_skv(trunc)

    trailing = tmp_path / "trailing.skv"
    trailing.write_bytes(bytes(raw) + b"\x00")
    with pytest.raises(ValueError, match="Trailing"):
        read_skv(trailing)

    # Zero scale value must fail closed
    bad_scale_pol = build_skv_policy(layout, mode="identity")
    bad_scale_pol.layers[2].d_k[0] = 0.0
    bad_scale_path = tmp_path / "zero_scale.skv"
    write_skv(bad_scale_pol, bad_scale_path)
    with pytest.raises(ValueError, match="out of allowed range"):
        read_skv(bad_scale_path)


def test_skvp_spherical_asym_and_selective_35b_roundtrip(tmp_path: Path):
    """Verify SPH3_KV/SPH2_KV SKVP export, asym_iq4_sph3, and strict <=3.50 bpb selective_35b."""
    import json
    from m3_geom_kv.export_skv import (
        GGML_TYPE_IDS,
        build_layout_from_args,
        build_skv_policy,
        compute_skv_effective_bpb,
        read_skv,
        validate_skv,
        write_skv,
    )

    kv_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    sliding = [4, 8, 12, 16, 20]
    layout = build_layout_from_args(24, kv_layers, n_head_kv=4, head_dim_k=128, head_dim_v=128)

    # 1. rht_equil with uniform sph3_kv / sph2_kv types
    sph_pol = build_skv_policy(
        layout,
        mode="rht_equil",
        type_k="sph3_kv",
        type_v="sph2_kv",
        n_rot_k=128,
        n_rot_v=128,
        test_fixture_scales=True,
    )
    sph_path = tmp_path / "sph_uniform.skv"
    write_skv(sph_pol, sph_path)
    sph_rt = read_skv(sph_path)
    assert sph_rt.layers[2].type_k == GGML_TYPE_IDS["sph3_kv"] == 44
    assert sph_rt.layers[2].type_v == GGML_TYPE_IDS["sph2_kv"] == 45
    assert sph_rt.layers[2].n_rot_k == 128 and sph_rt.layers[2].n_rot_v == 128
    assert any(x < 0.0 for x in sph_rt.layers[2].d_k)
    assert any(x < 0.0 for x in sph_rt.layers[2].d_v)

    # 2. asym_iq4_sph3: K=IQ4_NL (n_rot=128, positive D), V=SPH3_KV (n_rot=128, Rademacher D)
    asym_pol = build_skv_policy(layout, mode="asym_iq4_sph3", test_fixture_scales=True)
    asym_path = tmp_path / "asym_iq4_sph3.skv"
    write_skv(asym_pol, asym_path)
    asym_rt = read_skv(asym_path)
    assert asym_rt.layers[6].type_k == GGML_TYPE_IDS["iq4_nl"]
    assert asym_rt.layers[6].type_v == GGML_TYPE_IDS["sph3_kv"]
    assert asym_rt.layers[6].n_rot_k == 128 and asym_rt.layers[6].n_rot_v == 128
    assert all(x > 0.0 for x in asym_rt.layers[6].d_k)
    assert any(x < 0.0 for x in asym_rt.layers[6].d_v)

    # 3. selective_35b on real wide_v1 LFM3 and Qwen3 sensitivity maps
    root = Path(__file__).resolve().parent
    lfm3_sens = root / "results" / "wide_v1" / "sensitivity_map_lfm3.json"
    if lfm3_sens.exists():
        sel_pol = build_skv_policy(
            layout,
            mode="selective_35b",
            sensitivity_json=lfm3_sens,
            test_fixture_scales=True,
            sliding_layers=sliding,
            sliding_window=256,
            eval_seq_lens=(4096, 8192, 16384),
            budget_bpb=3.50,
        )
        sel_path = tmp_path / "lfm3_sel_35b.skv"
        write_skv(sel_pol, sel_path)
        validate_skv(sel_path, layout)
        sel_rt = read_skv(sel_path)
        sdata = json.loads(lfm3_sens.read_text(encoding="utf-8"))
        for _ckey, entry in sdata["components"].items():
            il = int(entry["layer_idx"])
            role = str(entry["role"]).lower()
            lp = sel_rt.layers[il]
            tid = lp.type_k if role == "k" else lp.type_v
            rot = lp.n_rot_k if role == "k" else lp.n_rot_v
            scales = lp.d_k if role == "k" else lp.d_v
            if not entry["safe"]:
                assert tid == GGML_TYPE_IDS["iq4_nl"]
                assert all(x > 0.0 for x in scales)
                assert rot == (128 if role == "k" else 64)
            else:
                assert tid in (GGML_TYPE_IDS["sph3_kv"], GGML_TYPE_IDS["sph2_kv"])
                assert rot == 128
                assert any(x < 0.0 for x in scales)
        tmap = {il: (sel_rt.layers[il].type_k, sel_rt.layers[il].type_v) for il in kv_layers}
        bpbs = compute_skv_effective_bpb(layout, tmap, sliding_layers=sliding, seq_lens=(4096, 8192, 16384), sliding_window=256)
        for st in bpbs.values():
            assert st["effective_bpb"] <= 3.50 + 1e-6
            assert st["sandrune_padded_bpb"] <= 3.50 + 1e-6

    qwen_sens = root / "results" / "wide_v1" / "sensitivity_map_qwen3.json"
    if qwen_sens.exists():
        qlayout = build_layout_from_args(36, None, n_head_kv=8, head_dim_k=128, head_dim_v=128)
        qpol = build_skv_policy(
            qlayout,
            mode="selective_35b",
            sensitivity_json=qwen_sens,
            test_fixture_scales=True,
            eval_seq_lens=(4096, 8192, 16384),
            budget_bpb=3.50,
        )
        tmap_q = {il: (qpol.layers[il].type_k, qpol.layers[il].type_v) for il in range(36)}
        bpbs_q = compute_skv_effective_bpb(qlayout, tmap_q, seq_lens=(4096, 8192, 16384))
        for st in bpbs_q.values():
            assert st["effective_bpb"] <= 3.50 + 1e-6
            assert st["sandrune_padded_bpb"] <= 3.50 + 1e-6


def test_c_glsl_beta_sphere_constants_match_python():
    """Verify Beta(128) Lloyd-Max centroids/midpoints in C and GLSL match codecs.beta_sphere_codebook."""
    import re
    from m3_geom_kv.codecs import beta_sphere_codebook

    repo = Path(__file__).resolve().parents[3]
    c3 = beta_sphere_codebook(3, 128).tolist()
    c2 = beta_sphere_codebook(2, 128).tolist()
    m3 = [0.5 * (c3[i] + c3[i + 1]) for i in range(len(c3) - 1)]
    m2 = [0.5 * (c2[i] + c2[i + 1]) for i in range(len(c2) - 1)]

    common_h = (repo / "ggml" / "src" / "ggml-common.h").read_text(encoding="utf-8")
    types_glsl = (repo / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "types.glsl").read_text(encoding="utf-8")
    quants_c = (repo / "ggml" / "src" / "ggml-quants.c").read_text(encoding="utf-8")
    cpy_comp = (repo / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "copy_to_quant.comp").read_text(encoding="utf-8")

    def _extract_floats(blob: str, pattern: str) -> list[float]:
        m = re.search(pattern, blob, re.S)
        assert m is not None, f"Pattern not found: {pattern}"
        return [float(x.rstrip("f")) for x in re.findall(r"-?\d+\.\d+f?", m.group(1))]

    c_sph3 = _extract_floats(common_h, r"kvalues_sph3,\s*8\)(.*?)GGML_TABLE_END")
    c_sph2 = _extract_floats(common_h, r"kvalues_sph2,\s*4\)(.*?)GGML_TABLE_END")
    g_sph3 = _extract_floats(types_glsl, r"kvalues_sph3\[8\]\s*=\s*\{(.*?)\};")
    g_sph2 = _extract_floats(types_glsl, r"kvalues_sph2\[4\]\s*=\s*\{(.*?)\};")

    assert len(c_sph3) == 8 and len(g_sph3) == 8
    assert len(c_sph2) == 4 and len(g_sph2) == 4
    for ref, cv, gv in zip(c3, c_sph3, g_sph3):
        assert abs(ref - cv) < 1e-6 and abs(ref - gv) < 1e-6
    for ref, cv, gv in zip(c2, c_sph2, g_sph2):
        assert abs(ref - cv) < 1e-6 and abs(ref - gv) < 1e-6

    # Verify thresholds in quantize_row_sph{3,2}_kv_ref and quantize_sph{3,2} match Beta(128) midpoints numerically.
    q_c_sph3 = _extract_floats(quants_c, r"void quantize_row_sph3_kv_ref\b.*?(uint32_t q = .*?)(?=\n\})")
    q_g_sph3 = _extract_floats(cpy_comp, r"uint quantize_sph3\b(.*?)\}")
    q_c_sph2 = _extract_floats(quants_c, r"void quantize_row_sph2_kv_ref\b.*?(uint32_t q = .*?)(?=\n\})")
    q_g_sph2 = _extract_floats(cpy_comp, r"uint quantize_sph2\b(.*?)\}")
    for expected in (m3[0], m3[1], m3[2], m3[4], m3[5], m3[6]):
        assert any(abs(v - expected) < 1e-6 for v in q_c_sph3), f"Midpoint {expected} missing in quantize_row_sph3_kv_ref"
        assert any(abs(v - expected) < 1e-6 for v in q_g_sph3), f"Midpoint {expected} missing in copy_to_quant.comp quantize_sph3"
    for expected in (m2[0], m2[2]):
        assert any(abs(v - expected) < 1e-6 for v in q_c_sph2), f"Midpoint {expected} missing in quantize_row_sph2_kv_ref"
        assert any(abs(v - expected) < 1e-6 for v in q_g_sph2), f"Midpoint {expected} missing in copy_to_quant.comp quantize_sph2"


def test_task_gate_2b_mode_and_completion_audit():
    """Verify Track 2B task_gate_2b arm selection, 0-window wide_confirm corpus, and fail-closed completion audit."""
    import json
    from m3_geom_kv.corpora import assemble_corpus_bundle_from_texts
    from m3_geom_kv.eval_m3 import audit_run_completion, get_arm_list

    arms = get_arm_list("task_gate_2b", "qwen3")
    assert arms == [
        "sandrune_rot_ll2_qk32",
        "equil_sandrune_rot_ll2_qk32",
        "geom_equil_rht_sph_2b",
        "geom_equil_d4_2b",
    ]
    assert get_arm_list("task_gate_2b", "lfm3") == arms

    class _Tok:
        eos_token_id = 2
        bos_token_id = 1

        def encode(self, txt: str, add_special_tokens: bool = False):
            del add_special_tokens
            return [10 + (abs(hash(w)) % 500) for w in txt.split()]

    tok = _Tok()
    cal_wt = [" ".join([f"wt_cal_{i}_{j}" for j in range(120)]) for i in range(60)]
    cal_cp = [" ".join([f"cp_cal_{i}_{j}" for j in range(120)]) for i in range(60)]
    ev_wt = [" ".join([f"wt_eval_{i}_{j}" for j in range(120)]) for i in range(180)]
    ev_cp = [" ".join([f"cp_eval_{i}_{j}" for j in range(180)] + [f"tail_{i}_{k}" for k in range(200)]) for i in range(180)]
    lb_rows = [
        {
            "_id": f"lb_{i}",
            "domain": "Code Repository Understanding",
            "sub_domain": "repo",
            "context": " ".join([f"lb_{i}_{j}" for j in range(500)]),
            "question": f"Which option matches item {i}?",
            "choice_A": "alpha",
            "choice_B": "beta",
            "choice_C": "gamma",
            "choice_D": "delta",
            "answer": "A",
        }
        for i in range(25)
    ]

    bundle = assemble_corpus_bundle_from_texts(
        tok,
        wt_calib_texts=cal_wt,
        wt_eval_texts=ev_wt,
        cp_calib_texts=cal_cp,
        cp_eval_texts=ev_cp,
        cp_niah_texts=ev_cp[:60],
        lb_ordered=lb_rows,
        seq_lens=(4096, 8192),
        calib_windows=6,
        calib_seq_len=2048,
        eval_windows_per_stratum=0,
        n_longbench=12,
        n_niah_repeats=2,
        eval_split="wide_confirm",
    )
    assert bundle.fingerprints["calib_eval_window_overlap"] == 0
    assert all(len(v) == 0 for v in bundle.eval_windows[4096].values())
    assert len(bundle.longbench_mcqs[4096]) == 12 and len(bundle.niah_samples[4096]) == 10
    assert len(bundle.longbench_mcqs[8192]) == 12 and len(bundle.niah_samples[8192]) == 10

    full_tasks = {"longbench_v2_mcq": {"n": 12, "hits": 8}, "niah": {"n": 10, "hits": 9}}
    all_task_arms = ["identity"] + arms
    good_rep = {
        "lfm3": {
            "expected_seq_lens": [4096, 8192],
            "expected_task_arms": all_task_arms,
            "expected_mcq_n": 12,
            "expected_niah_n": 10,
            "stopped_early_wall_brake": False,
            "seq_len_results": {
                str(sl): {a: {"tasks": full_tasks} for a in all_task_arms}
                for sl in (4096, 8192)
            },
        }
    }
    ok, info = audit_run_completion(good_rep, ["lfm3"], expected_windows_per_stratum=0)
    assert ok and not info["issues"], info

    # Missing identity or missing D4 task results must fail closed
    bad_missing = json.loads(json.dumps(good_rep))
    del bad_missing["lfm3"]["seq_len_results"]["8192"]["identity"]
    ok_b, info_b = audit_run_completion(bad_missing, ["lfm3"], expected_windows_per_stratum=0)
    assert not ok_b and any("identity:missing_task_arm" in x for x in info_b["issues"])

    bad_partial = json.loads(json.dumps(good_rep))
    bad_partial["lfm3"]["seq_len_results"]["4096"]["geom_equil_d4_2b"]["tasks"]["niah"]["n"] = 4
    ok_p, info_p = audit_run_completion(bad_partial, ["lfm3"], expected_windows_per_stratum=0)
    assert not ok_p and any("geom_equil_d4_2b:incomplete_niah" in x for x in info_p["issues"])


def test_pass2_export_skv_and_artifact_framing_guards() -> None:
    import io
    import re
    import struct
    from tools.sandrune.m3_geom_kv import artifact_framing, export_skv

    # Cross-check GGML_TYPE_IDS against ggml/include/ggml.h enum ggml_type.
    hdr = (Path(__file__).resolve().parents[3] / "ggml/include/ggml.h").read_text(encoding="utf-8")
    m = re.search(r"enum\s+ggml_type\s*\{(.*?)\};", hdr, re.S)
    assert m is not None
    cpp_ids = {name.lower(): int(val) for name, val in re.findall(r"\bGGML_TYPE_([A-Z0-9_]+)\s*=\s*(\d+)", m.group(1))}
    for k, v in export_skv.GGML_TYPE_IDS.items():
        if k == "inherit":
            continue
        assert cpp_ids.get(k) == v, f"GGML_TYPE_IDS mismatch for {k}: py={v}, cpp={cpp_ids.get(k)}"

    # Bounded GGUF reader rejects oversized strings, oversized arrays, and deep nesting.
    with pytest.raises(ValueError):
        export_skv._read_gguf_str(io.BytesIO(struct.pack("<Q", export_skv._MAX_GGUF_STR_BYTES + 1)))
    with pytest.raises(ValueError):
        export_skv._read_gguf_val(io.BytesIO(struct.pack("<IQ", 4, export_skv._MAX_GGUF_ARRAY_LEN + 1)), 9)
    with pytest.raises(ValueError):
        export_skv._read_gguf_val(io.BytesIO(b""), 8, depth=export_skv._MAX_GGUF_NESTING_DEPTH + 1)

    # parse_framed_artifacts rejects duplicate names and oversized declared sizes.
    frame = artifact_framing.format_framed_artifact("a.json", b"{}\n")
    with pytest.raises(ValueError):
        artifact_framing.parse_framed_artifacts(frame + "\n" + frame)
    with pytest.raises(ValueError):
        artifact_framing.parse_framed_artifacts(frame, max_artifact_bytes=1)


# --------------------------------------------------------------------------------------------------
# Law-23 Type II falsification rescue (Tracks 1 & 2). These classes subclass unittest.TestCase so they run under
# both `pytest` and `PYTHONPATH=tools/sandrune:. python3 -m unittest tools/sandrune/m3_geom_kv/test_m3_unit.py`.
# --------------------------------------------------------------------------------------------------


def _rescue_results_dir() -> Path | None:
    p = Path(__file__).resolve().parent / "results"
    return p if p.is_dir() else None


_RI = {"k": 0, "v": 1}  # (K tier, V tier) tuple index per role


def _qwen3_mirror_smap(layers: list[int]) -> dict:
    return {"components": {f"layer_{il:02d}_{role}": {"delta_metric": 1.1 if (il == 0 and role == "k") else float(36 - il) * 0.001, "safe": not (role == "k" and il < 18)} for il in layers for role in ("k", "v")}}


def _lfm3_mirror_smap(layers: list[int]) -> dict:
    return {"components": {
        f"layer_{il:02d}_{role}": {
            "delta_metric": 0.28 if (il == 2 and role == "k") else (0.14 if (il == 2 and role == "v") else float(30 - il) * 0.002),
            "safe": f"layer_{il:02d}_{role}" not in {"layer_02_k", "layer_02_v", "layer_06_k", "layer_04_k", "layer_06_v", "layer_14_k"},
        }
        for il in layers for role in ("k", "v")
    }}


class TestTurboFwht2BResidualCodec(unittest.TestCase):
    """Track 2: 2-bit structured FWHT antipodal residual KV (`turbo_fwht_2b`) vs 1-bit Gaussian-QJL `turbo_prod` at iso-bpb."""

    def test_exact_byte_budget_structured_transform_and_no_dense_projection(self) -> None:
        from m3_geom_kv import codecs
        from m3_geom_kv.codecs import fwht_butterfly, rademacher_signs, rht_forward, turbo_fwht_bytes, turbo_fwht_quant
        from m3_geom_kv.roofline_vulkan_fa import evaluate_roofline

        self.assertEqual(turbo_fwht_bytes(2), (52.0, 50.0))
        self.assertEqual(turbo_fwht_bytes(3), (68.0, 66.0))
        pairs = (("geom_rht_turbo_fwht_2b", "geom_rht_turbo_prod_3b", 52.0, 50.0, 3.1875), ("geom_equil_turbo_fwht_2b", "geom_equil_turbo_prod_3b", 52.0, 50.0, 3.1875), ("geom_rht_turbo_fwht_3b", "geom_rht_turbo_prod_4b", 68.0, 66.0, 4.1875))
        for fw_name, tp_name, bk, bv, bpb in pairs:
            fw, tp = build_codec(fw_name), build_codec(tp_name)
            self.assertEqual((fw.spec.bytes_k_per_vec, fw.spec.bytes_v_per_vec), (bk, bv))
            self.assertEqual((tp.spec.bytes_k_per_vec, tp.spec.bytes_v_per_vec), (bk, bv))
            self.assertEqual((fw.spec.bpb_k, fw.spec.bpb_v, fw.spec.bpb_avg), (bk * 8.0 / 128.0, bv * 8.0 / 128.0, bpb))
            self.assertEqual(fw.spec.bpb_avg, tp.spec.bpb_avg)
        self.assertEqual(build_codec("geom_rht_turbo_fwht_2b").spec.family, "G6_turbo_fwht")
        self.assertEqual(build_codec("geom_equil_turbo_fwht_2b").spec.family, "G6_equil_turbo_fwht")

        # K = fp16 norm (2 B) + 128 x 1b signs (16 B) + fp16 ||r||_2 (2 B) + 128 x 2b (32 B) = 52 B exactly.
        self.assertEqual(2.0 + 16.0 * 1 + 2.0 + 16.0 * 2, 52.0)

        gen = torch.Generator().manual_seed(11)
        x = torch.randn(1, 4, 8, 128, generator=gen)
        probe_layer = 777  # fresh (tag, layer) so the QJL projection cache key cannot pre-exist from earlier tests
        n_proj = len(codecs._QJL_PROJ_CACHE)
        k_fw = build_codec("geom_rht_turbo_fwht_2b")(x, probe_layer, "k")
        self.assertEqual(len(codecs._QJL_PROJ_CACHE), n_proj, "turbo_fwht must not materialise a dense D x D projection")
        self.assertTrue(torch.isfinite(k_fw).all())
        _ = build_codec("geom_rht_turbo_prod_3b")(x, probe_layer, "k")
        self.assertEqual(len(codecs._QJL_PROJ_CACHE), n_proj + 1)
        new_key = next(k for k in codecs._QJL_PROJ_CACHE if k[0] == "shared_qjl_k" and k[1] == probe_layer)
        self.assertEqual(tuple(codecs._QJL_PROJ_CACHE[new_key].shape), (4, 128, 128))

        # The residual rotation is the exact structured O(D log D) butterfly FWHT with an independent Rademacher seed.
        y = torch.randn(1, 1, 16, 128, generator=gen)
        y_hat = turbo_fwht_quant(y, bits=2, layer_idx=5, tag="shared_fwht_k")
        self.assertTrue(torch.isfinite(y_hat).all())
        self.assertTrue(torch.equal(y_hat, turbo_fwht_quant(y, bits=2, layer_idx=5, tag="shared_fwht_k")))
        main_signs = rademacher_signs("shared_rht_k", 5, 1, 128, "cpu")
        res_signs = rademacher_signs("shared_fwht_k_fwht_res", 5, 1, 128, "cpu")
        self.assertFalse(torch.equal(main_signs, res_signs))
        res = y - spherical_mse_quant(y, bits=1)
        rot, signs = rht_forward(res, layer_idx=5, tag="shared_fwht_k_fwht_res", block_size=128)
        self.assertTrue(torch.allclose(rot, fwht_butterfly(res * signs, block_size=128), atol=1e-5))
        y_hat_2d = turbo_fwht_quant(y[0, 0], bits=2, layer_idx=5, tag="shared_fwht_k")
        self.assertEqual(y_hat_2d.shape, y[0, 0].shape)
        self.assertTrue(torch.isfinite(y_hat_2d).all())
        d4_variant = turbo_fwht_quant(y, bits=2, layer_idx=5, tag="shared_fwht_k", residual_quant="d4")
        self.assertTrue(torch.isfinite(d4_variant).all())
        with self.assertRaises(ValueError):
            turbo_fwht_quant(y, bits=1, layer_idx=5, tag="shared_fwht_k")
        with self.assertRaises(ValueError):
            turbo_fwht_quant(y, bits=2, layer_idx=5, tag="shared_fwht_k", residual_quant="qjl")

        # Analytical roofline: the O(D^2) Pi@Q online projection (2 * 128 * 128 FLOPs/head) disappears.
        by_name = {r["codec_name"]: r for r in evaluate_roofline(kv_len=8192, gqa_ratio=4)["codecs"]}
        self.assertEqual(by_name["geom_rht_turbo_prod_3b"]["q_online_flops_per_qhead"], 2 * 896 + 2 * 128 * 128)
        self.assertEqual(by_name["geom_rht_turbo_fwht_2b"]["q_online_flops_per_qhead"], 2 * 896)
        self.assertEqual(by_name["geom_equil_turbo_fwht_2b"]["q_online_flops_per_qhead"], 2 * 896 + 128)
        self.assertLess(by_name["geom_rht_turbo_fwht_2b"]["q_online_flops_per_qhead"] * 16, by_name["geom_rht_turbo_prod_3b"]["q_online_flops_per_qhead"])
        self.assertEqual(by_name["geom_rht_turbo_fwht_2b"]["total_kv_bytes_per_tok"], by_name["geom_rht_turbo_prod_3b"]["total_kv_bytes_per_tok"])
        self.assertTrue(by_name["geom_rht_turbo_fwht_2b"]["shmem_ok_all_gpus"] and by_name["geom_equil_turbo_fwht_2b"]["shmem_ok_all_gpus"])

    def test_unbiased_inner_product_reconstruction(self) -> None:
        from m3_geom_kv.law23_rescue import turbo_fwht_unbiasedness

        unb = turbo_fwht_unbiasedness()
        t = unb["table"]
        self.assertTrue(unb["passed"], unb["checks"])
        # 1-bit base alone shrinks aligned inner products by ~36%; the 2-bit residual removes all but <5% of it.
        self.assertGreater(abs(t["sph1_base_only"]["aligned_bias"]), 0.3)
        self.assertLess(abs(t["turbo_fwht_2b"]["aligned_bias"]), 0.05 * abs(t["sph1_base_only"]["aligned_bias"]))
        self.assertLess(t["turbo_fwht_2b"]["random_q_rmse"], 0.5 * t["sph1_base_only"]["random_q_rmse"])
        self.assertLess(t["turbo_fwht_2b"]["random_q_rmse"], t["turbo_prod_2b_qjl"]["random_q_rmse"])
        self.assertLess(t["turbo_fwht_2b"]["mse"], 0.5 * t["turbo_prod_2b_qjl"]["mse"])
        self.assertGreater(t["turbo_fwht_2b"]["cosine"], t["turbo_prod_2b_qjl"]["cosine"])

    def test_strict_dominance_vs_qjl_on_measured_outlier_profiles(self) -> None:
        from m3_geom_kv.law23_rescue import load_measured_qwen3, turbo_fwht_dominance

        measured = load_measured_qwen3(_rescue_results_dir())
        self.assertEqual(len(measured.profiles), 36)
        self.assertEqual(sum(1 for (il, r), s in measured.safety.items() if not s and r == "k"), 18)
        self.assertFalse(any(not s for (il, r), s in measured.safety.items() if r == "v"))
        dom = turbo_fwht_dominance(measured, layer_indices=(0, 5, 2, 30), seq_len=512, n_queries=12)
        self.assertTrue(dom["passed"], dom["checks"])
        t = dom["table"]
        for fw_name, tp_name in (("geom_rht_turbo_fwht_2b", "geom_rht_turbo_prod_3b"), ("geom_equil_turbo_fwht_2b", "geom_equil_turbo_prod_3b"), ("geom_rht_turbo_fwht_3b", "geom_rht_turbo_prod_4b")):
            self.assertLess(t[fw_name]["logit_rmse"], t[tp_name]["logit_rmse"])
            self.assertGreater(t[fw_name]["cosine"], t[tp_name]["cosine"])
            self.assertLess(t[fw_name]["attn_kl"], t[tp_name]["attn_kl"])
            self.assertLess(t[fw_name]["mse"], 0.5 * t[tp_name]["mse"])
        # Phase 1 root cause reproduced: the QJL residual is noisier than its own spherical base ...
        self.assertGreater(t["geom_rht_turbo_prod_3b"]["mse"], t["geom_rht_spherical_2b"]["mse"])
        self.assertGreater(t["geom_rht_turbo_prod_3b"]["attn_kl"], t["geom_rht_spherical_2b"]["attn_kl"])
        # ... while the FWHT residual beats the 2-bit spherical reference at +2 B and approaches 3-bit at -2 B.
        self.assertLess(t["geom_rht_turbo_fwht_2b"]["attn_kl"], t["geom_rht_spherical_2b"]["attn_kl"])
        self.assertLess(t["geom_rht_turbo_fwht_2b"]["mse"], t["geom_rht_spherical_2b"]["mse"])
        self.assertTrue(all(s["residual_kurtosis_after_residual_rht"] < s["residual_kurtosis_raw"] for s in dom["rotation_stats"]))


class TestSelectiveD4Rescue(unittest.TestCase):
    """Track 1: selective `D4-2b` lattice KV (`selective_sens_safe_iq4_d4_2b`) vs uniform `geom_equil_d4_2b`."""

    def test_d4_strictly_below_sph2_at_iso_bpb_on_sphere(self) -> None:
        from m3_geom_kv.law23_rescue import spherical_iso_bpb_distortion

        res = spherical_iso_bpb_distortion()
        self.assertTrue(res["passed"], res["checks"])
        self.assertEqual((res["bytes_per_vec"], res["bpb"]), (34.0, 2.125))
        self.assertLess(res["d4_2b_mse"], res["sph2_mse"])
        self.assertGreater(res["d4_2b_inner_product_retention"], res["sph2_inner_product_retention"])
        d4 = build_codec("geom_equil_d4_2b")
        sph2 = build_codec("geom_equil_rht_sph_2b")
        self.assertEqual((d4.spec.bytes_k_per_vec, d4.spec.bytes_v_per_vec), (sph2.spec.bytes_k_per_vec, sph2.spec.bytes_v_per_vec))

    def test_selective_schedule_routing_and_budgets(self) -> None:
        from m3_geom_kv.codecs import SELECTIVE_D4_TIER_BYTES, plan_selective_d4_tiers
        from m3_geom_kv.eval_m3 import _build_selective_schedules

        root = Path(__file__).resolve().parent / "results"
        q_smap_path, l_smap_path = root / "wide_v1" / "sensitivity_map_qwen3.json", root / "wide_v1" / "sensitivity_map_lfm3.json"
        qwen_layers = list(range(36))
        lfm_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
        lfm_sliding = {4, 8, 12, 16, 20}
        qwen_smap = json.loads(q_smap_path.read_text()) if q_smap_path.is_file() else _qwen3_mirror_smap(qwen_layers)
        lfm_smap = json.loads(l_smap_path.read_text()) if l_smap_path.is_file() else _lfm3_mirror_smap(lfm_layers)
        qwen_sched = _build_selective_schedules(
            "qwen3", qwen_layers, set(), qwen_smap, seq_lens=(4096, 8192), sliding_window=None,
            calib_scales_k={il: torch.ones(1, 8, 1, 128) for il in qwen_layers}, calib_scales_v={il: torch.ones(1, 8, 1, 128) for il in qwen_layers}, partial_rope_layers=set(),
        )
        lfm_sched = _build_selective_schedules(
            "lfm3", lfm_layers, lfm_sliding, lfm_smap, seq_lens=(4096, 8192, 16384), sliding_window=256,
            calib_scales_k={il: torch.ones(1, 4, 1, 128) for il in lfm_layers}, calib_scales_v={il: torch.ones(1, 4, 1, 128) for il in lfm_layers}, partial_rope_layers={2, 6, 10, 14, 18, 22},
        )
        for label, sched, smap, layers in (("qwen3", qwen_sched, qwen_smap, qwen_layers), ("lfm3", lfm_sched, lfm_smap, lfm_layers)):
            for sname in ("selective_sens_safe_iq4_d4_2b", "selective_sens_safe_iq4_sph3_d4_2b"):
                desc, cmap, meta = sched[sname]
                self.assertLessEqual(meta["tier_bpb"], 3.125 + 1e-6, f"{label}:{sname}")
                for skey, st in meta["effective_bpb_by_seq_len"].items():
                    self.assertLessEqual(st["effective_bpb"], 3.125 + 1e-6, f"{label}:{sname}@{skey}")
                    self.assertLessEqual(st["sandrune_padded_bpb"], 3.125 + 1e-6, f"{label}:{sname}@{skey}")
                for il in layers:
                    k_safe = smap["components"][f"layer_{il:02d}_k"]["safe"]
                    v_safe = smap["components"][f"layer_{il:02d}_v"]["safe"]
                    ck, cv = cmap[il]
                    if not k_safe:
                        self.assertEqual(ck.spec.name, "equil_sandrune_rot_iq4_nl", f"{label}:{sname}: L{il:02d}_k must be protected")
                        self.assertEqual((ck.spec.bytes_k_per_vec, ck.spec.bpb_k), (72.0, 4.5))
                    else:
                        self.assertIn(ck.spec.name, ("geom_equil_d4_2b", "geom_equil_rht_sph_3b"), f"{label}:{sname}: L{il:02d}_k must be compressed")
                        self.assertLessEqual(ck.spec.bpb_k, 3.125 + 1e-9)
                    if not v_safe:
                        self.assertEqual(cv.spec.name, "equil_sandrune_rot_iq4_nl")
                    else:
                        self.assertIn(cv.spec.name, ("geom_equil_d4_2b", "geom_equil_rht_sph_3b"))
                for comp in meta["compressed_components"]:
                    self.assertTrue(smap["components"][comp]["safe"], f"{label}:{sname} compressed unsafe {comp}")
                for comp in meta["protected_components"]:
                    self.assertFalse(smap["components"][comp]["safe"], f"{label}:{sname} protected safe {comp}")
            two_desc, two_map, two_meta = sched["selective_sens_safe_iq4_d4_2b"]
            for il in layers:
                self.assertEqual(two_map[il][0].spec.name, "equil_sandrune_rot_iq4_nl" if not smap["components"][f"layer_{il:02d}_k"]["safe"] else "geom_equil_d4_2b")
                self.assertEqual(two_map[il][1].spec.name, "equil_sandrune_rot_iq4_nl" if not smap["components"][f"layer_{il:02d}_v"]["safe"] else "geom_equil_d4_2b")
            three_map = sched["selective_sens_safe_iq4_sph3_d4_2b"][1]
            n_sph3 = sum(1 for il in layers for c in three_map[il] if c.spec.name == "geom_equil_rht_sph_3b")
            self.assertGreaterEqual(n_sph3, 1)
            self.assertGreaterEqual(sched["selective_sens_safe_iq4_sph3_d4_2b"][2]["tier_bpb"], two_meta["tier_bpb"])

        # Standalone allocator: uniform slot weighting reproduces 18 x (72 + 34) + 18 x (34 + 34) = 87 B/slot -> 2.71875 bpb.
        safety = {(il, r): qwen_smap["components"][f"layer_{il:02d}_{r}"]["safe"] for il in qwen_layers for r in ("k", "v")}
        eff = lambda tiers: sum(SELECTIVE_D4_TIER_BYTES[t[0]][0] + SELECTIVE_D4_TIER_BYTES[t[1]][1] for t in tiers.values()) * 8.0 / (36 * 256.0)  # noqa: E731
        two, upgraded_two = plan_selective_d4_tiers(safety, qwen_layers, effective_bpb=eff, budget_bpb=3.125)
        self.assertEqual(upgraded_two, [])
        self.assertAlmostEqual(eff(two), 2.71875, places=6)
        with self.assertRaises(ValueError):
            plan_selective_d4_tiers(safety, qwen_layers, effective_bpb=eff, budget_bpb=2.0)
        three, upgraded_three = plan_selective_d4_tiers(safety, qwen_layers, effective_bpb=eff, budget_bpb=3.0, sensitivity={(il, r): qwen_smap["components"][f"layer_{il:02d}_{r}"]["delta_metric"] for il in qwen_layers for r in ("k", "v")}, three_tier=True)
        self.assertTrue(upgraded_three and all(safety[(int(u[1:3]), u[4])] for u in upgraded_three))
        self.assertLessEqual(eff(three), 3.125 + 1e-9)
        self.assertGreater(eff(three), eff(two))
        for il in qwen_layers:
            for role in ("k", "v"):
                self.assertEqual(three[il][_RI[role]], "iq4_nl" if not safety[(il, role)] else three[il][_RI[role]])
                if safety[(il, role)]:
                    self.assertIn(three[il][_RI[role]], ("d4_2b", "sph3"))
                    self.assertEqual(two[il][_RI[role]], "d4_2b")

    def test_export_skv_plan_selective_d4_2b_tiers(self) -> None:
        from m3_geom_kv.export_skv import build_layout_from_args, compute_skv_effective_bpb, plan_selective_d4_2b_tiers
        from m3_geom_kv.eval_m3 import compute_effective_model_bpb

        qwen_layers = list(range(36))
        q_smap_path = Path(__file__).resolve().parent / "results" / "wide_v1" / "sensitivity_map_qwen3.json"
        qwen_smap = json.loads(q_smap_path.read_text()) if q_smap_path.is_file() else _qwen3_mirror_smap(qwen_layers)
        layout = build_layout_from_args(36, None, n_head_kv=8, head_dim_k=128, head_dim_v=128)
        tiers, by_seq, upgraded = plan_selective_d4_2b_tiers(layout, qwen_smap, eval_seq_lens=(4096, 8192, 16384), budget_bpb=3.125)
        self.assertEqual(upgraded, [])
        for il in qwen_layers:
            self.assertEqual(tiers[il], ("d4_2b" if qwen_smap["components"][f"layer_{il:02d}_k"]["safe"] else "iq4_nl", "d4_2b" if qwen_smap["components"][f"layer_{il:02d}_v"]["safe"] else "iq4_nl"))
        for st in by_seq.values():
            self.assertAlmostEqual(st["effective_bpb"], 2.71875, places=3)
            self.assertAlmostEqual(st["sandrune_padded_bpb"], 2.71875, places=3)
        # Byte-identical native stand-in (sph2_kv = 34 B like d4_2b) reproduces the tier-name budget exactly.
        native = {il: tuple(45 if tiers[il][_RI[r]] == "d4_2b" else 20 for r in ("k", "v")) for il in qwen_layers}
        self.assertEqual(compute_skv_effective_bpb(layout, native, seq_lens=(4096, 8192, 16384)), by_seq)
        with self.assertRaises(ValueError):
            plan_selective_d4_2b_tiers(layout, qwen_smap, budget_bpb=2.5)
        three, by_seq3, upgraded3 = plan_selective_d4_2b_tiers(layout, qwen_smap, budget_bpb=3.125, three_tier=True)
        self.assertTrue(upgraded3)
        for st in by_seq3.values():
            self.assertLessEqual(st["effective_bpb"], 3.125 + 1e-6)
            self.assertLessEqual(st["sandrune_padded_bpb"], 3.125 + 1e-6)
            self.assertGreater(st["effective_bpb"], 2.71875)
        for il in qwen_layers:
            for role in ("k", "v"):
                tier = three[il][_RI[role]]
                if not qwen_smap["components"][f"layer_{il:02d}_{role}"]["safe"]:
                    self.assertEqual(tier, "iq4_nl")
                else:
                    self.assertIn(tier, ("d4_2b", "sph3_kv"))

        # LFM3 hybrid layout (sliding=256) with the real map when present: protection still fits <= 3.125 bpb (exact 3.105 at 16K).
        lfm_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
        l_smap_path = Path(__file__).resolve().parent / "results" / "wide_v1" / "sensitivity_map_lfm3.json"
        lfm_smap = json.loads(l_smap_path.read_text()) if l_smap_path.is_file() else _lfm3_mirror_smap(lfm_layers)
        llayout = build_layout_from_args(24, lfm_layers, n_head_kv=4, head_dim_k=128, head_dim_v=128)
        ltiers, lby_seq, _ = plan_selective_d4_2b_tiers(llayout, lfm_smap, sliding_layers={4, 8, 12, 16, 20}, sliding_window=256, eval_seq_lens=(4096, 8192, 16384), budget_bpb=3.125)
        for il in lfm_layers:
            for role in ("k", "v"):
                self.assertEqual(ltiers[il][_RI[role]], "iq4_nl" if not lfm_smap["components"][f"layer_{il:02d}_{role}"]["safe"] else "d4_2b")
        for st in lby_seq.values():
            self.assertLessEqual(st["effective_bpb"], 3.125 + 1e-6)
            self.assertLessEqual(st["sandrune_padded_bpb"], 3.125 + 1e-6)

        # Cross-check: eval_m3 slot accounting and the stdlib SKVP planner agree byte-for-byte on the Qwen3 (no-SWA) plan.
        tier_codec = {"iq4_nl": build_codec("equil_sandrune_rot_iq4_nl"), "sph3_kv": build_codec("geom_equil_rht_sph_3b"), "d4_2b": build_codec("geom_equil_d4_2b")}
        cmap = {il: (tier_codec[three[il][0]], tier_codec[three[il][1]]) for il in qwen_layers}
        for sl in (4096, 8192, 16384):
            em = compute_effective_model_bpb(cmap, qwen_layers, set(), sl, sliding_window=None)
            self.assertEqual(em["effective_bpb"], by_seq3[str(sl)]["effective_bpb"])
            self.assertEqual(em["sandrune_padded_bpb"], by_seq3[str(sl)]["sandrune_padded_bpb"])

    def test_simulated_multilayer_niah_rescue_and_quality_gate(self) -> None:
        import copy

        from m3_geom_kv.law23_rescue import NiahConfig, load_measured_qwen3, rescue_schedules, selective_d4_quality_gate, simulate_multilayer_niah

        measured = load_measured_qwen3(_rescue_results_dir())
        schedules = rescue_schedules(measured)
        self.assertEqual(len(schedules["selective_sens_safe_iq4_d4_2b"]), 36)
        for il in range(36):
            k_safe = measured.safety[(il, "k")]
            self.assertEqual(schedules["selective_sens_safe_iq4_d4_2b"][il][0], "d4_2b" if k_safe else "iq4_nl")
            self.assertEqual(schedules["selective_sens_safe_iq4_d4_2b"][il][1], "d4_2b")
        niah = simulate_multilayer_niah(NiahConfig(seq_len=1024, n_needles=10, n_queries=2), measured, schedules)
        s = niah["schedules"]
        self.assertEqual(len(niah["critical_layers"]), 18)
        self.assertEqual(s["identity"]["needle_top1_critical"], 10)
        self.assertEqual(s["identity"]["critical_layer_misses"], 0)
        self.assertGreaterEqual(s["equil_iq4_nl"]["needle_top1_critical"], 9)
        sel = s["selective_sens_safe_iq4_d4_2b"]
        uni = s["uniform_geom_equil_d4_2b"]
        iso = s["uniform_geom_equil_rht_sph_2b"]
        self.assertGreaterEqual(sel["needle_top1_critical"], 8, f"selective retrieval {sel['needle_top1_critical']}/10 (uniform D4 {uni['needle_top1_critical']}/10)")
        self.assertLess(uni["needle_top1_critical"], 8, f"uniform D4-2b must collapse on the simulated chain (got {uni['needle_top1_critical']}/10)")
        self.assertLessEqual(iso["needle_top1_critical"], uni["needle_top1_critical"])
        self.assertLess(sel["attn_kl_critical_mean"], 0.1 * uni["attn_kl_critical_mean"])
        self.assertLess(sel["attn_kl_mean"], uni["attn_kl_mean"])
        self.assertLess(abs(sel["needle_score_critical_mean"] - sel["reference_needle_score"]), 0.1)
        self.assertGreater(sel["needle_score_critical_mean"], uni["needle_score_critical_mean"] + 0.2)
        self.assertLess(sel["logit_rmse_critical_mean"], 0.5 * uni["logit_rmse_critical_mean"])
        # Iso-bpb safe-slice dominance: D4-2b beats scalar SPH2 on safe=true Key slices inside the same simulation.
        self.assertGreater(sel["cosine_safe_k_mean"], iso["cosine_safe_k_mean"])
        self.assertLess(sel["mse_safe_k_mean"], iso["mse_safe_k_mean"])
        self.assertLessEqual(niah["effective_bpb"]["selective_sens_safe_iq4_d4_2b"], 3.125)
        self.assertAlmostEqual(niah["effective_bpb"]["uniform_geom_equil_d4_2b"], 2.125)
        self.assertEqual(niah["effective_bpb"]["uniform_geom_equil_rht_sph_2b"], 2.125)
        gate = selective_d4_quality_gate(niah)
        self.assertTrue(gate["passed"], gate["abort_reason"])
        self.assertTrue(gate["uniform_d4_2b_abort"])

        # Fail-closed early abort: a degraded selective arm (retrieval < 8/10) or a leaked unsafe slice must trip the gate.
        bad = copy.deepcopy(niah)
        bad["schedules"]["selective_sens_safe_iq4_d4_2b"]["needle_top1_critical"] = 3
        gate_bad = selective_d4_quality_gate(bad)
        self.assertFalse(gate_bad["passed"])
        self.assertIn("selective_retrieval_ge_min", gate_bad["abort_reason"])
        bad2 = copy.deepcopy(niah)
        crit0 = str(niah["critical_layers"][0])
        bad2["schedules"]["selective_sens_safe_iq4_d4_2b"]["layer_logit_rmse"][crit0] = uni["layer_logit_rmse"][crit0] + 1.0
        self.assertIn("protected_critical_slices_never_worse_than_uniform", selective_d4_quality_gate(bad2)["abort_reason"])
        bad3 = copy.deepcopy(niah)
        bad3["schedules"]["uniform_geom_equil_d4_2b"]["needle_top1_critical"] = 10
        self.assertFalse(selective_d4_quality_gate(bad3)["checks"]["uniform_d4_2b_collapsed"])


class TestModelSpecs2026FrontierAnchors(unittest.TestCase):
    """MODEL_SPECS / CLI defaults anchor on the 2026 frontier targets; the retired 2025 Qwen3-4B weights stay only as the legacy fixture."""

    def test_model_specs_anchor_on_2026_targets_with_legacy_qwen3_fixture(self) -> None:
        from m3_geom_kv.eval_m3 import MODEL_SPECS

        expected_hf = {
            "lfm3": "LiquidAI/LFM3-1.7B",
            "dory2_4b": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
            "gemma4_e4b": "google/gemma-4-e4b-it",
            "gemma4_12b": "google/gemma-4-12B-it",
            "selfforge_12b": "joshuaswarren/SelfForge-12B-Dense",
            "qwen38_27b": "Qwen/Qwen3.8-27B",
            "gemma4_31b": "google/gemma-4-31B-it",
            "selfforge_30b": "joshuaswarren/SelfForge-30B-Dense",
            "qwen35_4b": "Qwen/Qwen3.5-4B",
            "qwen4_35b_a3b": "Qwen/Qwen4-35B-A3B",
            "minicpm_o_5_5": "openbmb/MiniCPM-o-5_5",
            "qwen3": "Qwen/Qwen3-4B",
        }
        self.assertEqual({k: v["hf_id"] for k, v in MODEL_SPECS.items()}, expected_hf)
        # Only Dory 2.0-4B is looped; every other spec is a single run.
        self.assertEqual([k for k, v in MODEL_SPECS.items() if v.get("num_loops")], ["dory2_4b"])
        for key, spec in MODEL_SPECS.items():
            self.assertTrue(spec["seq_lens_diag"] and spec["seq_lens_wide"], key)
            self.assertIsInstance(spec["trust_remote_code"], bool, key)
        # The legacy qwen3 fixture keeps the exact 2025 spec the offline sensitivity_map_qwen3.json tests were built on.
        self.assertEqual(MODEL_SPECS["qwen3"], {"hf_id": "Qwen/Qwen3-4B", "trust_remote_code": False, "seq_lens_diag": (4096,), "seq_lens_wide": (4096, 8192)})

    def test_dory2_loop_sweep_runs_every_num_loops(self) -> None:
        from m3_geom_kv.eval_m3 import MODEL_SPECS, audit_run_completion, effective_layer_count, expand_model_runs, loop_run_key

        dory = MODEL_SPECS["dory2_4b"]
        self.assertEqual(dory["num_loops"], (1, 2, 3, 4))
        self.assertEqual((dory["n_input_layers"], dory["n_recurrent_layers"], dory["n_output_layers"]), (14, 24, 14))
        # 14 input + 24 recurrent x L + 14 output -> 52 / 76 / 100 / 124 effective layers.
        self.assertEqual([effective_layer_count(dory, L) for L in dory["num_loops"]], [52, 76, 100, 124])
        self.assertEqual([loop_run_key("dory2_4b", L) for L in dory["num_loops"]], [f"dory2_4b_loops{L}" for L in (1, 2, 3, 4)])
        self.assertEqual(
            expand_model_runs(["lfm3", "dory2_4b", "gemma4_e4b"]),
            [("lfm3", "lfm3", None)] + [(f"dory2_4b_loops{L}", "dory2_4b", L) for L in (1, 2, 3, 4)] + [("gemma4_e4b", "gemma4_e4b", None)],
        )
        # The completion audit is per loop amount: a missing loop run fails closed exactly like a missing model.
        run_keys = [rk for rk, _, _ in expand_model_runs(["dory2_4b"])]
        ok, audit = audit_run_completion({rk: {} for rk in run_keys[:3]}, run_keys, expected_windows_per_stratum=0)
        self.assertFalse(ok)
        self.assertEqual(audit["issues"], ["missing_models=['dory2_4b_loops4']"])
        ok_full, audit_full = audit_run_completion({rk: {} for rk in run_keys}, run_keys, expected_windows_per_stratum=0)
        self.assertTrue(ok_full, audit_full)

    def test_loop_overridden_config_sets_n_recurrent_loops_and_fails_closed_above_max(self) -> None:
        from unittest.mock import patch

        import m3_geom_kv.eval_m3 as eval_m3

        class _FakeCfg:
            loop_conditioning_max_loops = 4

            def __init__(self, **kw: object) -> None:
                self.__dict__.update(kw)

        calls: list[tuple[str, bool, dict]] = []

        def _fake_from_pretrained(hf_id: str, trust_remote_code: bool = False, **kw: object) -> _FakeCfg:
            calls.append((hf_id, trust_remote_code, kw))
            return _FakeCfg(**kw)

        hf_id = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
        with patch.object(eval_m3.AutoConfig, "from_pretrained", _fake_from_pretrained):
            cfg = eval_m3.loop_overridden_config(hf_id, trust_remote_code=True, num_loops=4)
            self.assertEqual(cfg.n_recurrent_loops, 4)
            self.assertEqual(calls, [(hf_id, True, {"n_recurrent_loops": 4})])
            eval_m3.loop_overridden_config(hf_id, trust_remote_code=True, num_loops=2, revision="rev123")
            self.assertEqual(calls[-1], (hf_id, True, {"n_recurrent_loops": 2, "revision": "rev123"}))
            with self.assertRaises(ValueError):
                eval_m3.loop_overridden_config(hf_id, trust_remote_code=True, num_loops=5)

    def test_cli_default_models_name_2026_targets_only(self) -> None:
        from m3_geom_kv.eval_m3 import DEFAULT_MODELS, MODEL_SPECS, _build_parser, main

        parsed = _build_parser().parse_args([])
        default_keys = [k.strip().lower() for k in parsed.models.split(",") if k.strip()]
        self.assertEqual(parsed.models, DEFAULT_MODELS)
        self.assertEqual(default_keys, ["dory2_4b", "gemma4_e4b", "selfforge_12b", "lfm3"])
        self.assertTrue(all(k in MODEL_SPECS for k in default_keys))
        self.assertNotIn("qwen3", default_keys)
        # An unregistered key still fails closed before any weights are loaded.
        with self.assertRaises(ValueError):
            main(["--models", "qwen3_4b_retired"])

    def test_law23_gate_mode_arms_cpu_cap_and_completion_audit(self) -> None:
        from unittest.mock import patch

        import m3_geom_kv.eval_m3 as eval_m3

        # Parser accepts law23_gate and --device.
        parsed = eval_m3._build_parser().parse_args(["--mode", "law23_gate", "--models", "lfm3"])
        self.assertEqual(parsed.mode, "law23_gate")
        self.assertEqual(parsed.device, "auto")

        # Base arm list matches focused Law-23 rescue/frontier comparison (including production 2-bit baseline).
        arms = eval_m3.get_arm_list("law23_gate", "lfm3")
        for req in (
            "equil_sandrune_rot_iq4_nl",
            "sandrune_rot_ll2_qk32",
            "equil_sandrune_rot_ll2_qk32",
            "geom_equil_rht_sph_2b",
            "geom_equil_d4_2b",
        ):
            self.assertIn(req, arms)
        self.assertNotIn("geom_equil_turbo_fwht_2b", arms)

        # _build_arm_maps keeps only evaluated task arms (zero empty arms in law23_gate_results.json).
        attn_layers = [0, 1, 2, 3]
        sliding_layers = {0, 2}
        smap = {
            "components": {
                f"layer_{il:02d}_{r}": {"delta_metric": 0.01 * (il + 1), "safe": il in (1, 3)}
                for il in attn_layers
                for r in ("k", "v")
            }
        }
        sk = {il: torch.ones(128) for il in attn_layers}
        sv = {il: torch.ones(128) for il in attn_layers}
        arm_maps = eval_m3._build_arm_maps(
            "lfm3", "law23_gate", attn_layers, sliding_layers, smap,
            (4096, 8192), 256, sk, sv, sk, set(),
        )
        self.assertIn("selective_sens_safe_iq4_d4_2b", arm_maps)
        self.assertIn("selective_sens_safe_iq4_sph3_d4_2b", arm_maps)
        self.assertIn("lfm3_sliding_lossless_full_eq3b", arm_maps)
        task_arms = eval_m3._select_task_arms("law23_gate", arm_maps)
        self.assertEqual(task_arms[0], "identity")
        self.assertIn("sandrune_rot_ll2_qk32", task_arms)
        self.assertIn("selective_sens_safe_iq4_d4_2b", task_arms)
        self.assertIn("lfm3_sliding_lossless_full_eq3b", task_arms)
        self.assertEqual(set(arm_maps.keys()) | {"identity"}, set(task_arms))

        # evaluate_model caps lfm3 wide seq_lens to (4096, 8192) on CPU too, and law23_gate runs sensitivity sweep.
        captured: dict[str, object] = {}

        class _FakeTok:
            pass

        class _FakeCfg:
            sliding_window = 256

        class _FakeModel:
            config = _FakeCfg()

            def to(self, _dev: object) -> "_FakeModel":
                return self

            def eval(self) -> "_FakeModel":
                return self

        class _FakeCorpus:
            calib_windows: list = []
            eval_windows: dict = {4096: {}, 8192: {}}
            longbench_mcqs: dict = {4096: [], 8192: []}
            niah_samples: dict = {4096: [], 8192: []}
            fingerprints: dict = {}

        def _fake_load_corpus(_tok: object, **kw: object) -> _FakeCorpus:
            captured["seq_lens"] = kw["seq_lens"]
            captured["eval_w"] = kw["eval_windows_per_stratum"]
            captured["calib_w"] = kw["calib_windows"]
            captured["n_longbench"] = kw["n_longbench"]
            captured["n_niah_repeats"] = kw["n_niah_repeats"]
            return _FakeCorpus()

        def _fake_sens(*_args: object, **_kw: object) -> tuple[dict, dict, bool]:
            captured["sens_called"] = True
            return smap, {}, False

        self.assertEqual(eval_m3._select_model_dtype(torch.device("cpu")), torch.float32)
        self.assertEqual(eval_m3._select_model_dtype(torch.device("cuda")), torch.bfloat16)

        with (
            patch.object(eval_m3.AutoTokenizer, "from_pretrained", return_value=_FakeTok()) as tok_mock,
            patch.object(eval_m3.AutoModelForCausalLM, "from_pretrained", return_value=_FakeModel()) as mdl_mock,
            patch.object(eval_m3, "verify_identity_parity", return_value=0.0),
            patch.object(eval_m3, "_get_attention_layers", return_value=(attn_layers, set(), sliding_layers)),
            patch.object(eval_m3, "load_corpus_bundle", side_effect=_fake_load_corpus),
            patch.object(eval_m3, "run_calibration", return_value=(sk, sv, sk, {}, False)),
            patch.object(eval_m3, "run_sensitivity_sweep", side_effect=_fake_sens),
            patch.object(eval_m3.torch.cuda, "is_available", return_value=False),
            patch.object(eval_m3, "evaluate_longbench_mcqs", return_value=({"n": 0, "hits": 0, "accuracy": None}, False)),
            patch.object(eval_m3, "evaluate_niah_samples", return_value=({"n": 0, "hits": 0, "accuracy": None}, False)),
        ):
            self.assertEqual(eval_m3.MODEL_SPECS["lfm3"]["revision"], "f382538cba9c99c6706a608e91c567c7b530b751")
            rep, out_smap = eval_m3.evaluate_model("lfm3", "law23_gate", eval_m3.WallBrake(time.monotonic(), 600.0), torch.device("cpu"))
            self.assertEqual(tok_mock.call_args.kwargs.get("revision"), "f382538cba9c99c6706a608e91c567c7b530b751")
            self.assertEqual(mdl_mock.call_args.kwargs.get("revision"), "f382538cba9c99c6706a608e91c567c7b530b751")
            self.assertEqual(mdl_mock.call_args.kwargs.get("torch_dtype"), torch.float32)
            self.assertEqual(rep["model_dtype"], "float32")
            self.assertEqual(captured["seq_lens"], (4096, 8192))
            self.assertEqual(captured["eval_w"], 0)
            self.assertEqual(captured["calib_w"], 4)
            self.assertTrue(captured.get("sens_called"))
            self.assertFalse(out_smap.get("skipped", False))
            self.assertEqual(rep["expected_seq_lens"], [4096, 8192])

            with self.assertRaises(ValueError):
                eval_m3.evaluate_model("lfm3", "law23_gate", eval_m3.WallBrake(time.monotonic(), 600.0), torch.device("cpu"), n_longbench=0)
            with self.assertRaises(ValueError):
                eval_m3.evaluate_model("lfm3", "law23_gate", eval_m3.WallBrake(time.monotonic(), 600.0), torch.device("cpu"), n_niah_repeats=0)

            captured.clear()
            emitted: dict[str, dict] = {}
            with patch.object(eval_m3, "emit_json_artifact", side_effect=lambda name, payload: emitted.__setitem__(name, payload)):
                rc = eval_m3.main(["--mode", "law23_gate", "--models", "lfm3", "--device", "cpu", "--n-longbench", "4", "--n-niah-repeats", "1"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["n_longbench"], 4)
            self.assertEqual(captured["n_niah_repeats"], 1)
            self.assertTrue(emitted["law23_gate_results.json"]["passed"])
            self.assertTrue(emitted["law23_gate_results.json"]["completion_audit"]["ok"])
            self.assertEqual(emitted["sensitivity_map_lfm3.json"]["model_dtype"], "float32")
            self.assertEqual(emitted["sensitivity_map_lfm3.json"]["device"], "cpu")
            self.assertEqual(emitted["sensitivity_map_lfm3.json"]["revision"], "f382538cba9c99c6706a608e91c567c7b530b751")

            captured.clear()
            rep_wide, _ = eval_m3.evaluate_model("lfm3", "wide", eval_m3.WallBrake(time.monotonic(), 600.0), torch.device("cpu"))
            self.assertEqual(captured["seq_lens"], (4096, 8192))
            self.assertEqual(rep_wide["expected_seq_lens"], [4096, 8192])

        # Verify device selection picks MPS when CUDA is absent and MPS is available.
        import types
        fake_mps = types.SimpleNamespace(is_available=lambda: True)
        with (
            patch.object(eval_m3.torch.cuda, "is_available", return_value=False),
            patch.object(eval_m3.torch.backends, "mps", fake_mps),
        ):
            self.assertEqual(eval_m3._select_default_device("auto"), torch.device("mps"))

        # Verify transformers kernel-fallback compat shim installs when missing and preserves existing attr.
        fake_ti = types.SimpleNamespace(use_kernel_forward_from_hub=lambda _n: (lambda fn: fn))
        self.assertTrue(eval_m3._ensure_transformers_kernel_fallback_compat(fake_ti))
        self.assertTrue(hasattr(fake_ti, "use_kernel_func_from_hub_with_fallback"))
        sentinel = object()
        fake_ti.use_kernel_func_from_hub_with_fallback = sentinel
        self.assertFalse(eval_m3._ensure_transformers_kernel_fallback_compat(fake_ti))
        self.assertIs(fake_ti.use_kernel_func_from_hub_with_fallback, sentinel)
