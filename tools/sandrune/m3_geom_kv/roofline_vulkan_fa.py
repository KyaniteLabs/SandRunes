"""Analytical Vulkan FlashAttention decode roofline & scratch estimator."""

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
    alu_tops: float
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

CANDIDATES: tuple[str, ...] = (
    "sandrune_rot_q4_0", "sandrune_rot_iq4_nl", "sandrune_rot_ll3_qk32", "sandrune_rot_ll2_qk32",
    "equil_sandrune_rot_q4_0", "equil_sandrune_rot_iq4_nl", "equil_rc_sandrune_rot_iq4_nl",
    "equil_sandrune_rot_ll3_qk32", "equil_sandrune_rot_ll2_qk32", "equil_rht_ll3_qk32",
    "geom_rht_spherical_4b", "geom_rht_spherical_3b", "geom_rht_spherical_2b",
    "geom_rht_turbo_prod_4b", "geom_rht_turbo_prod_3b", "geom_rht_turbo_prod_2b",
    "geom_polar_recursive_4b", "geom_polar_recursive_3b", "geom_polar_recursive_2b",
    "geom_d4_lattice_4b", "geom_d4_lattice_3b", "geom_d4_lattice_2b", "geom_equil_d4_2b",
    "geom_equil_rht_sph_4b", "geom_equil_rht_sph_3b", "geom_equil_rht_sph_2b",
    "geom_equil_turbo_prod_4b", "geom_equil_turbo_prod_3b", "geom_equil_turbo_prod_2b",
    "geom_rht_turbo_fwht_2b", "geom_rht_turbo_fwht_3b", "geom_equil_turbo_fwht_2b", "geom_equil_turbo_fwht_3b",
    "geom_split_rope_nope_4b", "geom_split_rope_nope_3b", "geom_split_rope_nope_2b",
)

_D4_SPECS: dict[int, tuple[int, float, int, str]] = {
    2: (255 * 4, 2.0, 8, "2b D4: 255 x i8vec4 = 1,020 B shmem LUT, 8b lookup per 4 dims."),
    3: (3961 * 4, 2.5, 10, "3b D4 packed i8vec4 LUT = 15,844 B; fits 32 KiB AGX at 1 WG/core."),
    4: (63121 * 4, 18.0, 28, "4b D4 packed LUT (252,484 B) exceeds GPU shared memory."),
}


@dataclass(frozen=True)
class KernelResourceSpec:
    codec_name: str
    family: str
    tier_bpb: float
    bytes_k_per_tok: float
    bytes_v_per_tok: float
    extra_shmem_bytes: int
    dequant_alu_ops_per_elem: float
    extra_gprs_est: int
    q_online_flops_per_qhead: int
    split_splitk_output_bytes: int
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
    base = wg_size * 4 + wg_size * 4 * float_type_size + bc * (br + 1) * float_type_size + 16 * float_type_size + 32
    if mmq:
        qf = br * (hsk // 32) * (32 + 2 * float_type_size)
        kvsh = bc * (hsv // 4 + 1) * 4 * float_type_size if shmem_staging else 4 * float_type_size
        kblocksh = (bc * (hsk // 32) if shmem_staging else 1) * (36 + 2 * float_type_size)
    else:
        qf = br * (hsk // 4 + 1) * 4 * float_type_size
        kvsh = bc * (max(hsk, hsv) // 4 + 1) * 4 * float_type_size if shmem_staging else 4 * float_type_size
        kblocksh = 0
    return base + qf + kvsh + kblocksh


def _bits_from_name(name: str) -> int:
    return 4 if "4b" in name else (3 if ("3b" in name or "ll3" in name) else 2)


def _codec_kernel_spec(name: str, *, br: int = 1, head_dim: int = 128) -> KernelResourceSpec:
    base_name = "equil_sandrune_rot_iq4_nl" if name == "equil_rc_sandrune_rot_iq4_nl" else name
    spec = build_codec(base_name).spec
    h128_ops = head_dim * 7
    h64_pair_ops = 2 * (64 * 6)
    is_eq = "equil" in name
    eq_ops = head_dim if is_eq else 0
    splitk = head_dim * 4

    if name in ("sandrune_rot_q4_0", "equil_sandrune_rot_q4_0"):
        note = "Equilibrated Sandrune Q4_0 (+128 Q scale ops)." if is_eq else "flash_attn.comp Q4_0 decode (H128 Q + 2xH64 O)."
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, 0, 2.0, 4, h128_ops + h64_pair_ops + eq_ops, splitk, note)
    if name in ("sandrune_rot_iq4_nl", "equil_sandrune_rot_iq4_nl", "equil_rc_sandrune_rot_iq4_nl"):
        is_rc = name == "equil_rc_sandrune_rot_iq4_nl"
        fam = "equil_baseline_rope_commute" if is_rc else spec.family
        note = "Paired RoPE-commuting Equilibrated IQ4_NL (+128 Q scale)." if is_rc else ("Equilibrated IQ4_NL (+128 Q scale)." if is_eq else "flash_attn_dequant.glsl IQ4_NL (32B LUT in base shmem).")
        return KernelResourceSpec(name, fam, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, 0, 2.5, 6, h128_ops + h64_pair_ops + eq_ops, splitk, note)
    if name.startswith(("sandrune_rot_ll", "equil_sandrune_rot_ll", "equil_rht_ll3_qk32")):
        bits = 3 if ("ll3" in name or name == "equil_rht_ll3_qk32") else 2
        q_ops = (2 * h128_ops if name == "equil_rht_ll3_qk32" else h128_ops + h64_pair_ops) + eq_ops
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, 2 * (1 << bits), 3.2 if bits == 3 else 2.0, 8, q_ops, splitk, f"QK=32 {bits}b Lloyd-Max LUT ({1 << bits} fp16 entries).")
    if "spherical" in name or "equil_rht_sph" in name or "split_rope_nope" in name:
        bits = _bits_from_name(name)
        extra_ops = (2.2 if bits == 3 else 1.0) + (0.2 if is_eq else 0.0)
        q_ops = ((h64_pair_ops + h128_ops) if "split_rope_nope" in name else 2 * h128_ops) + eq_ops
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, 2 * (1 << bits), 1.5 + extra_ops, 6, q_ops, splitk, "1 fp16 radius + Beta(128) LUT; O inv-RHT runs once.")
    if "turbo_fwht" in name:
        bits = _bits_from_name(name)
        extra_sh = 2 * (1 << 1) + 2 * (1 << bits) + head_dim
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, extra_sh, 1.5 + 2.2 + 1.0 + (0.2 if is_eq else 0.0), 6, 2 * h128_ops + eq_ops, splitk, "1b Sph base + FWHT-antipodal residual: Q rotated by both RHT seeds (2x H128), O(D log D), no Pi@Q matmul.")
    if "turbo_prod" in name:
        bits = _bits_from_name(name)
        extra_qf = br * (head_dim // 4 + 1) * 8
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, 2 * (1 << (bits - 1)) + 2 * (1 << bits) + extra_qf, 5.0, 14, 2 * h128_ops + 2 * head_dim * head_dim + eq_ops, splitk, "(b-1)b Spherical + 1b QJL dot against Pi @ Q.")
    if "polar" in name:
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, 512, 36.0, 42, 2 * h128_ops, splitk, "7-level recursive polar (127 trig pairs per token).")
    if "d4_lattice" in name or name == "geom_equil_d4_2b":
        bits = _bits_from_name(name)
        ex_sh, ops, gprs, note = _D4_SPECS[bits]
        return KernelResourceSpec(name, spec.family, spec.tier_bpb, spec.bytes_k_per_vec, spec.bytes_v_per_vec, ex_sh, ops, gprs, 2 * h128_ops + (eq_ops if bits == 2 else 0), splitk, note)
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
    total_kv_bytes = ks.bytes_k_per_tok + ks.bytes_v_per_tok
    fma_flops = 4.0 * gqa_ratio * head_dim
    dequant_ops = 2.0 * head_dim * ks.dequant_alu_ops_per_elem
    t_mem_ns = total_kv_bytes / gpu.mem_bw_gbs
    t_fma_ns = fma_flops / (gpu.fp16_tflops * 1e3)
    t_alu_ns = dequant_ops / (gpu.alu_tops * 1e3)
    t_kv_ns = max(t_mem_ns, t_fma_ns + t_alu_ns)
    k_num = max(1, kv_len // 512)
    t_amortized_ns = (
        (gqa_ratio * ks.q_online_flops_per_qhead) / (gpu.alu_tops * 1e3)
        + (k_num * gqa_ratio * ks.split_splitk_output_bytes) / gpu.mem_bw_gbs
    ) / float(max(1, kv_len))
    total_shmem = base_shmem + ks.extra_shmem_bytes
    shmem_ok = total_shmem <= gpu.shmem_bytes
    t_total_ns = (t_kv_ns + t_amortized_ns) if shmem_ok else float("inf")
    ridge = (gpu.fp16_tflops * 1000.0) / gpu.mem_bw_gbs
    regime = "shmem-exceeded" if not shmem_ok else ("compute/ALU-bound" if (t_fma_ns + t_alu_ns) > t_mem_ns else "memory-BW-bound")
    return {
        "total_shmem_bytes": total_shmem,
        "shmem_ok": shmem_ok,
        "ridge_fp16_flop_per_byte": round(ridge, 2),
        "useful_attn_ai_w": round(fma_flops / total_kv_bytes, 2),
        "regime": regime,
        "t_mem_ns_per_tok": round(t_mem_ns, 4),
        "t_compute_ns_per_tok": round(t_fma_ns + t_alu_ns, 4),
        "t_amortized_ns_per_tok": round(t_amortized_ns, 4),
        "t_total_ns_per_tok": round(t_total_ns, 4) if shmem_ok else None,
    }


def evaluate_roofline(kv_len: int = 8192, gqa_ratio: int = 4, head_dim: int = 128) -> dict[str, Any]:
    base_shmem = fa_scalar_base_shmem_bytes(hsk=head_dim, hsv=head_dim)
    q4_spec = _codec_kernel_spec("sandrune_rot_q4_0", head_dim=head_dim)
    q4_times = {
        g.name: _gpu_decode_time_ns_per_tok(q4_spec, g, kv_len=kv_len, gqa_ratio=gqa_ratio, head_dim=head_dim, base_shmem=base_shmem)
        for g in GPUS
    }
    q4_bytes = q4_spec.bytes_k_per_tok + q4_spec.bytes_v_per_tok
    rows: list[dict[str, Any]] = []
    for name in CANDIDATES:
        ks = _codec_kernel_spec(name, head_dim=head_dim)
        total_kv = ks.bytes_k_per_tok + ks.bytes_v_per_tok
        agx_gprs = 68 + ks.extra_gprs_est
        per_gpu: dict[str, Any] = {}
        all_ok = True
        for g in GPUS:
            res_g = _gpu_decode_time_ns_per_tok(ks, g, kv_len=kv_len, gqa_ratio=gqa_ratio, head_dim=head_dim, base_shmem=base_shmem)
            t_cand = res_g["t_total_ns_per_tok"]
            if t_cand is None or not res_g["shmem_ok"]:
                all_ok = False
                res_g["pred_speedup_vs_q4_0"] = 0.0
            else:
                res_g["pred_speedup_vs_q4_0"] = round(float(q4_times[g.name]["t_total_ns_per_tok"]) / float(t_cand), 4)
            per_gpu[g.name] = res_g
        rows.append({
            **asdict(ks),
            "base_fa_scalar_shmem_bytes": base_shmem,
            "total_kv_bytes_per_tok": total_kv,
            "useful_attn_ai_w": round((4.0 * gqa_ratio * head_dim) / total_kv, 2),
            "bw_speedup_vs_q4_0": round(q4_bytes / total_kv, 3),
            "agx_est_gprs": agx_gprs,
            "agx_spill_risk_high": agx_gprs > 110,
            "shmem_ok_all_gpus": all_ok,
            "vulkan_fa_compiled_verified": False,
            "roofline_status": "analytical_estimate_pending_compiled_spirv" if all_ok and ks.dequant_alu_ops_per_elem <= 10.0 else "unsuitable_shmem_or_alu_bound",
            "per_gpu": per_gpu,
        })
    return {
        "kv_len": kv_len,
        "gqa_ratio": gqa_ratio,
        "head_dim": head_dim,
        "base_fa_scalar_shmem_bytes": base_shmem,
        "mixed_selective_notes": "Analytical estimate pending compiled SPIR-V & SANDRUNE_PROF=1 hardware verification.",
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
