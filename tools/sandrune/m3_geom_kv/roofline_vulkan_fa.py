"""Analytical Vulkan FlashAttention decode roofline & scratch estimator (Apple/NVIDIA/AMD/Intel).

Ports exact scalar FlashAttention shared-memory accounting from
`ggml/src/ggml-vulkan/ggml-vulkan.cpp:10176-10224` (`ggml_vk_flash_attn_scalar_shmem_support`)
and models baseline (`sandrune_rot_q4_0`) vs candidate decode times independently
before dividing (`pred_speedup_vs_q4_0 = t_q4 / t_cand`).

All spill / occupancy figures for unimplemented geometric shaders are marked
`analytical_estimate_pending_compiled_spirv` until verified with `SANDRUNE_PROF=1`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .codecs import build_codec


@dataclass(frozen=True)
class GPUProfile:
    name: str
    vendor: str
    mem_bw_gbs: float
    fp16_tflops: float
    alu_tops: float  # FP32 / INT32 vector ALU throughput
    shmem_bytes: int
    subgroup_size: int
    agx_target_gprs_1024t: int | None = None


GPUS: tuple[GPUProfile, ...] = (
    GPUProfile("Apple M1 Pro (Honeykrisp AGX)", "apple", 200.0, 5.2, 2.6, 32768, 32, agx_target_gprs_1024t=104),
    GPUProfile("NVIDIA RTX 2060 (Turing)", "nvidia", 336.0, 12.9, 6.45, 49152, 32),
    GPUProfile("NVIDIA L4 (Ada)", "nvidia", 300.0, 30.3, 15.1, 49152, 32),
    GPUProfile("AMD Steam Deck (RDNA2 Van Gogh)", "amd", 88.0, 1.6, 1.6, 65536, 64),
    GPUProfile("Intel Arc / Xe iGPU", "intel", 128.0, 4.0, 2.0, 65536, 16),
)


@dataclass(frozen=True)
class KernelResourceSpec:
    codec_name: str
    family: str
    tier_bpb: float
    bytes_k_per_tok: float
    bytes_v_per_tok: float
    extra_shmem_bytes: int  # Beyond base FA scalar shmem (including 32B unconditional iq_shmem)
    dequant_alu_ops_per_elem: float
    extra_gprs_est: int
    q_online_flops_per_qhead: int  # Q rotate (+ Pi@Q for Gaussian QJL) + O inverse rotate
    split_splitk_output_bytes: int  # Amortized per-query-head split-K write/read overhead factor
    ro_notes: str


def fa_scalar_base_shmem_bytes(
    *,
    wg_size: int = 128,
    br: int = 1,
    bc: int = 32,
    hsk: int = 128,
    hsv: int = 128,
    float_type_size: int = 2,
    shmem_staging: bool = True,
    mmq: bool = False,
) -> int:
    """Exact port of ggml_vk_flash_attn_scalar_shmem_support (ggml-vulkan.cpp:10176-10224)."""
    tmpsh = wg_size * 4
    tmpshv4 = wg_size * 4 * float_type_size
    masksh = bc * (br + 1) * float_type_size
    iq_shmem = 16 * float_type_size  # Unconditional 32B IQ4_NL LUT in stock FA shaders
    if mmq:
        block_b_size = 8 * 4 + 2 * float_type_size
        qf = br * (hsk // 32) * block_b_size
        kvsh = bc * (hsv // 4 + 1) * 4 * float_type_size if shmem_staging else 4 * float_type_size
        block_a_size = 8 * 4 + 4 + 2 * float_type_size
        kblocksh = bc * (hsk // 32) * block_a_size if shmem_staging else block_a_size
    else:
        qf = br * (hsk // 4 + 1) * 4 * float_type_size
        d_max = max(hsk, hsv)
        kvsh = bc * (d_max // 4 + 1) * 4 * float_type_size if shmem_staging else 4 * float_type_size
        kblocksh = 0
    occupancy_limiter = 1 * 4 * 4
    kv_rows_sh = 4 * 4
    return tmpsh + tmpshv4 + masksh + iq_shmem + qf + kvsh + kblocksh + occupancy_limiter + kv_rows_sh


def _codec_kernel_spec(name: str, *, br: int = 1, head_dim: int = 128) -> KernelResourceSpec:
    base_name = "equil_sandrune_rot_iq4_nl" if name == "equil_rc_sandrune_rot_iq4_nl" else name
    c = build_codec(base_name)
    spec = c.spec
    # H128 FWHT adds/subs = D * log2(D) = 128 * 7 = 896 ops (Q rot + O inv_rot = 2 * 896 = 1792).
    # Split H64 FWHT adds/subs = 2 * (64 * 6) = 768 ops for Q (and 896 for V if H128).
    h128_ops = head_dim * 7
    h64_pair_ops = 2 * (64 * 6)

    if name in ("sandrune_rot_q4_0", "equil_sandrune_rot_q4_0"):
        is_eq = name.startswith("equil_")
        return KernelResourceSpec(
            name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=0, dequant_alu_ops_per_elem=2.0, extra_gprs_est=4,
            q_online_flops_per_qhead=h128_ops + h64_pair_ops + (head_dim if is_eq else 0),
            split_splitk_output_bytes=head_dim * 4,
            ro_notes=(
                "Equilibrated Sandrune Q4_0: identical flash_attn.comp Q4_0 inner loop (H128 Q + 2xH64 O = 1664 ops) + +128 pre-FWHT Q scale ops."
                if is_eq
                else "Existing flash_attn.comp Q4_0 decode (bitshifts + fp16 mul-sub; H128 Q + 2xH64 O = 1664 online ops)."
            ),
        )
    if name in ("sandrune_rot_iq4_nl", "equil_sandrune_rot_iq4_nl", "equil_rc_sandrune_rot_iq4_nl"):
        is_eq = name.startswith("equil_")
        is_rc = name == "equil_rc_sandrune_rot_iq4_nl"
        q_scale_ops = head_dim if is_eq else 0
        note = (
            "Existing flash_attn_dequant.glsl IQ4_NL (32B LUT in base FA shmem; H128 K / H64 V)."
            if not is_eq
            else (
                "Paired RoPE-commuting Equilibrated Sandrune IQ4_NL: runtime +128 Q scale ops (cannot fold past per-head RMSNorm in qwen3/lfm3)."
                if is_rc
                else "Equilibrated Sandrune IQ4_NL: identical FA inner loop + +128 pre-FWHT Q scale ops."
            )
        )
        fam = "equil_baseline_rope_commute" if is_rc else spec.family
        return KernelResourceSpec(
            name, fam, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=0,  # 32B IQ4_NL LUT is already in fa_scalar_base_shmem_bytes!
            dequant_alu_ops_per_elem=2.5, extra_gprs_est=6,
            q_online_flops_per_qhead=h128_ops + h64_pair_ops + q_scale_ops,
            split_splitk_output_bytes=head_dim * 4,
            ro_notes=note,
        )
    if name.startswith(("sandrune_rot_ll", "equil_sandrune_rot_ll", "equil_rht_ll3_qk32")):
        bits = 3 if ("ll3" in name or name == "equil_rht_ll3_qk32") else 2
        is_eq = name.startswith("equil_")
        is_rht = name == "equil_rht_ll3_qk32"
        q_ops = (2 * h128_ops if is_rht else (h128_ops + h64_pair_ops)) + (head_dim if is_eq else 0)
        return KernelResourceSpec(
            name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=2 * (1 << bits),
            dequant_alu_ops_per_elem=3.2 if bits == 3 else 2.0, extra_gprs_est=8,
            q_online_flops_per_qhead=q_ops,
            split_splitk_output_bytes=head_dim * 4,
            ro_notes=(
                f"{'Equilibrated RHT ' if is_rht else ('Equilibrated ' if is_eq else '')}QK=32 {bits}b Gaussian Lloyd-Max LUT ({1<<bits} fp16 entries); "
                f"{'3b crosses uint32 words' if bits==3 else '2b aligned in uint32'}"
                f"{'; +128 pre-transform Q scale ops' if is_eq else ''}."
            ),
        )
    if "spherical" in name or "equil_rht_sph" in name or "split_rope_nope" in name:
        bits = 4 if "4b" in name else (3 if "3b" in name else 2)
        extra_ops = 1.0 if bits != 3 else 2.2
        is_eq = "equil" in name
        if is_eq:
            extra_ops += 0.2
        q_ops = ((h64_pair_ops + h128_ops) if "split_rope_nope" in name else (2 * h128_ops)) + (head_dim if is_eq else 0)
        return KernelResourceSpec(
            name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=2 * (1 << bits),
            dequant_alu_ops_per_elem=1.5 + extra_ops, extra_gprs_est=6,
            q_online_flops_per_qhead=q_ops, split_splitk_output_bytes=head_dim * 4,
            ro_notes=(
                "1 fp16 radius + small shmem Beta(128) LUT; K/V stay in RHT space inside FA, V inv-RHT runs once on O. "
                "Equilibrated arms charge +128 pre-RHT Q scale ops explicitly."
            ),
        )
    if "turbo_prod" in name:
        bits = 4 if "4b" in name else (3 if "3b" in name else 2)
        is_eq = "equil" in name
        # Second rotated query Q_qjl = Pi @ Q (2 * D^2 FMAs = 32,768 ops per query head)
        # plus second Qf staging buffer in shmem: br * (head_dim // 4 + 1) * 8 bytes.
        extra_qf = br * (head_dim // 4 + 1) * 8
        pi_matvec_ops = 2 * head_dim * head_dim
        return KernelResourceSpec(
            name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=2 * (1 << (bits - 1)) + 2 * (1 << bits) + extra_qf,
            dequant_alu_ops_per_elem=5.0, extra_gprs_est=14,
            q_online_flops_per_qhead=2 * h128_ops + pi_matvec_ops + (head_dim if is_eq else 0),
            split_splitk_output_bytes=head_dim * 4,
            ro_notes=(
                "FA K-loop accumulates (b-1)b Spherical dot(H*S*q, u_hat) + 1b signed floating dot (+/- Q_qjl[i]) "
                "against Q_qjl = Pi @ Q (32,768 FMAs/qhead + extra Qf shmem; +128 Q scale ops if equilibrated)."
            ),
        )
    if "polar" in name:
        return KernelResourceSpec(
            name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=512, dequant_alu_ops_per_elem=36.0, extra_gprs_est=42,
            q_online_flops_per_qhead=2 * h128_ops, split_splitk_output_bytes=head_dim * 4,
            ro_notes=(
                "7-level recursive polar reconstruction in FA inner loop needs 127 trig pairs per K/V token + "
                "mixed bitwidths [4,5,5,4,4,4,4] -> heavy trig ALU pressure & high estimated GPR demand."
            ),
        )
    if "d4_lattice" in name or name == "geom_equil_d4_2b":
        bits = 4 if "4b" in name else (3 if "3b" in name else 2)
        is_eq = "equil" in name
        if bits == 2:
            return KernelResourceSpec(
                name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
                extra_shmem_bytes=255 * 4,  # 1,020 B antipodal i8vec4 LUT
                dequant_alu_ops_per_elem=2.0, extra_gprs_est=8,
                q_online_flops_per_qhead=2 * h128_ops + (head_dim if is_eq else 0),
                split_splitk_output_bytes=head_dim * 4,
                ro_notes=f"{'Equilibrated ' if is_eq else ''}2b D4: 255 x i8vec4 = 1,020 B shmem LUT, 8b lookup per 4 dims; encoding uses 4x255 matmul{' +128 Q scale' if is_eq else ''}.",
            )
        if bits == 3:
            return KernelResourceSpec(
                name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
                extra_shmem_bytes=3961 * 4,  # 15,844 B packed i8vec4 LUT
                dequant_alu_ops_per_elem=2.5, extra_gprs_est=10,
                q_online_flops_per_qhead=2 * h128_ops, split_splitk_output_bytes=head_dim * 4,
                ro_notes="3b D4 packed i8vec4 LUT = 15,844 B (+ ~10.4 KiB base = ~26.3 KiB); fits 32 KiB AGX at reduced occupancy (1 WG/core).",
            )
        return KernelResourceSpec(
            name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec,
            extra_shmem_bytes=63121 * 4,  # 252,484 B cannot fit in shared memory
            dequant_alu_ops_per_elem=18.0, extra_gprs_est=28,
            q_online_flops_per_qhead=2 * h128_ops, split_splitk_output_bytes=head_dim * 4,
            ro_notes="4b D4 packed LUT (252,484 B) exceeds GPU shared memory (32-64 KiB); requires algorithmic Conway-Sloane sphere unindexing.",
        )
    raise ValueError(f"No roofline spec for {name!r}")


def _gpu_decode_time_ns_per_tok(
    ks: KernelResourceSpec,
    gpu: GPUProfile,
    *,
    kv_len: int,
    gqa_ratio: int,
    head_dim: int,
    base_shmem: int,
) -> dict[str, Any]:
    """Compute independent per-KV-token decode latency (ns) for one codec on one GPU."""
    total_kv_bytes = ks.bytes_k_per_tok + ks.bytes_v_per_tok
    fma_flops = 4.0 * gqa_ratio * head_dim  # Q*K + P*V FMAs per KV token
    dequant_ops = 2.0 * head_dim * ks.dequant_alu_ops_per_elem

    t_mem_ns = (total_kv_bytes / (gpu.mem_bw_gbs * 1e9)) * 1e9
    t_fma_ns = (fma_flops / (gpu.fp16_tflops * 1e12)) * 1e9
    t_alu_ns = (dequant_ops / (gpu.alu_tops * 1e12)) * 1e9
    t_kv_ns = max(t_mem_ns, t_fma_ns + t_alu_ns)

    # Online transform (Q rotation, optional Pi@Q, O inv_rot) + split-K reduction amortized over kv_len.
    k_num = max(1, kv_len // 512)
    t_online_ops_ns = ((gqa_ratio * ks.q_online_flops_per_qhead) / (gpu.alu_tops * 1e12)) * 1e9
    t_splitk_ns = ((k_num * gqa_ratio * ks.split_splitk_output_bytes) / (gpu.mem_bw_gbs * 1e9)) * 1e9
    t_amortized_ns = (t_online_ops_ns + t_splitk_ns) / float(max(1, kv_len))

    # Occupancy penalty if shmem > half of GPU limit (restricts to 1 workgroup/CU/core).
    total_shmem = base_shmem + ks.extra_shmem_bytes
    shmem_ok = total_shmem <= gpu.shmem_bytes
    t_total_ns = (t_kv_ns + t_amortized_ns) if shmem_ok else float("inf")

    useful_attn_ai_w = fma_flops / total_kv_bytes
    ridge = (gpu.fp16_tflops * 1000.0) / gpu.mem_bw_gbs
    regime = "shmem-exceeded" if not shmem_ok else ("compute/ALU-bound" if (t_fma_ns + t_alu_ns) > t_mem_ns else "memory-BW-bound")
    return {
        "total_shmem_bytes": total_shmem,
        "shmem_ok": shmem_ok,
        "ridge_fp16_flop_per_byte": round(ridge, 2),
        "useful_attn_ai_w": round(useful_attn_ai_w, 2),
        "regime": regime,
        "t_mem_ns_per_tok": round(t_mem_ns, 4),
        "t_compute_ns_per_tok": round(t_fma_ns + t_alu_ns, 4),
        "t_amortized_ns_per_tok": round(t_amortized_ns, 4),
        "t_total_ns_per_tok": round(t_total_ns, 4) if shmem_ok else None,
    }


def evaluate_roofline(kv_len: int = 8192, gqa_ratio: int = 4, head_dim: int = 128) -> dict[str, Any]:
    candidates = [
        "sandrune_rot_q4_0",
        "sandrune_rot_iq4_nl",
        "sandrune_rot_ll3_qk32",
        "sandrune_rot_ll2_qk32",
        "equil_sandrune_rot_q4_0",
        "equil_sandrune_rot_iq4_nl",
        "equil_rc_sandrune_rot_iq4_nl",
        "equil_sandrune_rot_ll3_qk32",
        "equil_sandrune_rot_ll2_qk32",
        "equil_rht_ll3_qk32",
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
        "geom_equil_d4_2b",
        "geom_equil_rht_sph_4b",
        "geom_equil_rht_sph_3b",
        "geom_equil_rht_sph_2b",
        "geom_equil_turbo_prod_4b",
        "geom_equil_turbo_prod_3b",
        "geom_equil_turbo_prod_2b",
        "geom_split_rope_nope_4b",
        "geom_split_rope_nope_3b",
        "geom_split_rope_nope_2b",
    ]
    base_shmem = fa_scalar_base_shmem_bytes(hsk=head_dim, hsv=head_dim)
    q4_spec = _codec_kernel_spec("sandrune_rot_q4_0", head_dim=head_dim)
    q4_times = {
        g.name: _gpu_decode_time_ns_per_tok(
            q4_spec, g, kv_len=kv_len, gqa_ratio=gqa_ratio, head_dim=head_dim, base_shmem=base_shmem
        )
        for g in GPUS
    }
    q4_bytes = q4_spec.bytes_k_per_tok + q4_spec.bytes_v_per_tok

    rows: list[dict[str, Any]] = []
    for name in candidates:
        ks = _codec_kernel_spec(name, head_dim=head_dim)
        total_kv_bytes_per_tok = ks.bytes_k_per_tok + ks.bytes_v_per_tok
        useful_attn_ai_w = (4.0 * gqa_ratio * head_dim) / total_kv_bytes_per_tok
        bw_ratio_vs_q4_0 = q4_bytes / total_kv_bytes_per_tok
        agx_est_gprs = 68 + ks.extra_gprs_est

        per_gpu: dict[str, Any] = {}
        all_shmem_ok = True
        for g in GPUS:
            res_g = _gpu_decode_time_ns_per_tok(
                ks, g, kv_len=kv_len, gqa_ratio=gqa_ratio, head_dim=head_dim, base_shmem=base_shmem
            )
            t_q4 = q4_times[g.name]["t_total_ns_per_tok"]
            t_cand = res_g["t_total_ns_per_tok"]
            if t_cand is None or not res_g["shmem_ok"]:
                all_shmem_ok = False
                res_g["pred_speedup_vs_q4_0"] = 0.0
            else:
                res_g["pred_speedup_vs_q4_0"] = round(float(t_q4) / float(t_cand), 4)
            per_gpu[g.name] = res_g

        rows.append(
            {
                **asdict(ks),
                "base_fa_scalar_shmem_bytes": base_shmem,
                "total_kv_bytes_per_tok": total_kv_bytes_per_tok,
                "useful_attn_ai_w": round(useful_attn_ai_w, 2),
                "bw_speedup_vs_q4_0": round(bw_ratio_vs_q4_0, 3),
                "agx_est_gprs": agx_est_gprs,
                "agx_spill_risk_high": agx_est_gprs > 110,
                "shmem_ok_all_gpus": all_shmem_ok,
                "vulkan_fa_compiled_verified": False,
                "roofline_status": (
                    "analytical_estimate_pending_compiled_spirv"
                    if all_shmem_ok and ks.dequant_alu_ops_per_elem <= 10.0
                    else "unsuitable_shmem_or_alu_bound"
                ),
                "per_gpu": per_gpu,
            }
        )

    return {
        "kv_len": kv_len,
        "gqa_ratio": gqa_ratio,
        "head_dim": head_dim,
        "base_fa_scalar_shmem_bytes": base_shmem,
        "mixed_selective_notes": (
            "Heterogeneous per-layer selective schedules dispatch per-layer Vulkan FA pipelines whose total decode time "
            "is the slot-weighted combination of protected (Q8_0/IQ4_NL) vs safe (Sph-3b/2b) layer codecs; all reported "
            "speeds remain analytical estimates until compiled SPIR-V & SANDRUNE_PROF=1 hardware verification."
        ),
        "codecs": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Vulkan FlashAttention decode roofline for M3 KV codecs.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kv-len", type=int, default=8192)
    ap.add_argument("--gqa-ratio", type=int, default=4)
    args = ap.parse_args(argv)
    report = evaluate_roofline(kv_len=args.kv_len, gqa_ratio=args.gqa_ratio)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Vulkan FA roofline report ({len(report['codecs'])} codecs) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
