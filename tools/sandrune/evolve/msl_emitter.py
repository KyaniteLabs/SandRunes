"""Dense Metal candidates. A and B are row-major MxK and NxK, D is NxM."""

from __future__ import annotations

from pathlib import Path
import subprocess

from .device_profiles import get_device_profile
from .kernel_space import KernelGenome


def geometry(g: KernelGenome) -> tuple[int, int, int, int]:
    profile = get_device_profile(g.device_profile)
    if profile.driver_backend != "apple_metal" or g.warp_size != profile.warp_size:
        raise ValueError("genome SIMD width must match the Metal profile")
    if g.op not in ("mul_mat_vec_fp", "mul_mm_scalar") or g.quant_type not in ("f16", "f32"):
        raise ValueError("Metal supports dense f16/f32 mul_mat_vec_fp and mul_mm_scalar")
    dims = (g.num_rows, 1, g.warp_size, g.k_unroll) if g.op == "mul_mat_vec_fp" else (g.bm, g.bn, g.bk, g.k_loop_unroll)
    if any(type(x) is not int or not 1 <= x <= 256 for x in dims) or dims[-1] > 16:
        raise ValueError("invalid tile or unroll")
    if type(g.block_size) is not int or not g.warp_size <= g.block_size <= profile.max_workgroup_size or g.block_size % g.warp_size:
        raise ValueError("invalid threadgroup size")
    if g.f16acc not in (0, 1) or (g.quant_type == "f32" and g.f16acc) or g.split_k != 1 or g.spec_overrides or g.swizzle_a or g.swizzle_b or g.lane_perm:
        raise ValueError("unsupported Metal specialization")
    return dims


def _simdgroup_mm_layout(g: KernelGenome, bm: int, bn: int, bk: int) -> tuple[int, int, int, int] | None:
    if g.op != "mul_mm_scalar" or g.f16acc != 0:
        return None
    if bm < 16 or bn < 16 or bk < 8 or any(x & (x - 1) for x in (bm, bn, bk)):
        return None
    elem_bytes = 2 if g.quant_type == "f16" else 4
    if (bm + bn) * bk * elem_bytes > get_device_profile(g.device_profile).max_shmem_bytes:
        return None
    rows, cols, groups = bm // 8, bn // 8, g.block_size // 32
    layouts = [
        (sgr, groups // sgr, rows // sgr, cols // (groups // sgr))
        for sgr in range(1, min(rows, groups) + 1)
        if rows % sgr == 0 and groups % sgr == 0 and cols % (groups // sgr) == 0
        and (rows // sgr) * (cols // (groups // sgr)) <= 8
    ]
    return min(layouts, key=lambda layout: layout[2] + layout[3], default=None)


def _emit_simdgroup_mm(layout: tuple[int, int, int, int], scalar: str, bk: int, unroll: int) -> str:
    sgr, _, rm, rn = layout
    vs = (bk // 4).bit_length() - 1
    return f"""    alignas(16) threadgroup {scalar} sh_a[BM * BK];
    alignas(16) threadgroup {scalar} sh_b[BN * BK];
    uint row0 = group.x * BM, col0 = group.y * BN;
    if (row0 + BM <= m && col0 + BN <= n && (k & (BK - 1)) == 0u) {{
        constexpr uint RM = {rm}, RN = {rn};
        uint sg_r = (sg & {sgr - 1}u) * (RM * 8u), sg_c = (sg >> {sgr.bit_length() - 1}u) * (RN * 8u);
        simdgroup_float8x8 acc[RN][RM];
        for (uint ci = 0; ci < RN; ++ci)
            for (uint ri = 0; ri < RM; ++ri)
                acc[ci][ri] = make_filled_simdgroup_matrix<float, 8>(0.f);
        for (uint start = 0; start < k; start += BK) {{
            for (uint i = tid; i < (BM * BK >> 2u); i += TG) {{
                uint row = row0 + (i >> {vs}u), kk = start + ((i << 2u) & (BK - 1u));
                ((threadgroup {scalar}4 *)sh_a)[i] = *(device const {scalar}4 *)(a + ulong(row) * ulong(k) + kk);
            }}
            for (uint i = tid; i < (BN * BK >> 2u); i += TG) {{
                uint col = col0 + (i >> {vs}u), kk = start + ((i << 2u) & (BK - 1u));
                ((threadgroup {scalar}4 *)sh_b)[i] = *(device const {scalar}4 *)(b + ulong(col) * ulong(k) + kk);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll_count({min(unroll, bk // 8)})
            for (uint kk = 0; kk < BK; kk += 8u) {{
                simdgroup_{scalar}8x8 mb[RN], ma[RM];
                for (uint ci = 0; ci < RN; ++ci) simdgroup_load(mb[ci], sh_b + (sg_c + ci * 8u) * BK + kk, BK, ulong2(0,0), false);
                for (uint ri = 0; ri < RM; ++ri) simdgroup_load(ma[ri], sh_a + (sg_r + ri * 8u) * BK + kk, BK, ulong2(0,0), true);
                for (uint ci = 0; ci < RN; ++ci)
                    for (uint ri = 0; ri < RM; ++ri)
                        simdgroup_multiply_accumulate(acc[ci][ri], mb[ci], ma[ri], acc[ci][ri]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        for (uint ci = 0; ci < RN; ++ci)
            for (uint ri = 0; ri < RM; ++ri)
                simdgroup_store(acc[ci][ri], out + ulong(col0 + sg_c + ci * 8u) * ulong(m) + (row0 + sg_r + ri * 8u), m, ulong2(0,0), false);
        return;
    }}
"""


def emit_msl(g: KernelGenome) -> str:
    bm, bn, bk, unroll = geometry(g)
    vec = g.op == "mul_mat_vec_fp"
    scalar = "half" if g.quant_type == "f16" else "float"
    acc = "half" if g.f16acc else "float"
    layout = _simdgroup_mm_layout(g, bm, bn, bk)
    code = "#include <metal_stdlib>\n" + ("#include <metal_simdgroup_matrix>\n" if layout else "")
    code += f"""using namespace metal;
constant uint BM={bm}, BN={bn}, BK={bk}, TG={g.block_size}, SIMD_GROUPS=TG/32;
using Acc = {acc};
kernel void candidate(device const {scalar} *a [[buffer(0)]], device const {scalar} *b [[buffer(1)]],
                      device float *out [[buffer(2)]], constant uint4 &shape [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
    uint m=shape.x, n=shape.y, k=shape.z;
{"" if not layout else _emit_simdgroup_mm(layout, scalar, bk, unroll)}    for(uint cell={"sg" if vec else "tid"}; cell<BM*BN; cell+={"SIMD_GROUPS" if vec else "TG"}) {{
        uint row=group.x*BM+cell%BM, col=group.y*BN+cell/BM;
        if(row>=m || col>=n) continue;
        Acc sum=Acc(0);
"""
    if vec:
        vec4, acc4 = f"{scalar}4", f"{acc}4"
        f16_branch = ""
        if g.quant_type == "f16":
            f16_branch = f"""        if ((k & 7u) == 0u) {{
            uint k8 = k >> 3u;
            device const {vec4} *a4 = (device const {vec4} *)(a + ulong(row)*ulong(k));
            device const {vec4} *b4 = (device const {vec4} *)(b + ulong(col)*ulong(k));
            {acc4} acc0 = {acc4}(0), acc1 = {acc4}(0);
            #pragma clang loop unroll_count({unroll})
            for(uint j=lane;j<k8;j+=32u) {{
                uint idx = j << 1u;
                acc0 = fma({acc4}(a4[idx]), {acc4}(b4[idx]), acc0);
                acc1 = fma({acc4}(a4[idx + 1u]), {acc4}(b4[idx + 1u]), acc1);
            }}
            {acc4} accv = acc0 + acc1;
            sum = (accv.x + accv.y) + (accv.z + accv.w);
        }} else """
        prefix = f16_branch if f16_branch else "        "
        code += f"""{prefix}if ((k & 3u) == 0u) {{
            uint k4 = k >> 2u;
            device const {vec4} *a4 = (device const {vec4} *)(a + ulong(row)*ulong(k));
            device const {vec4} *b4 = (device const {vec4} *)(b + ulong(col)*ulong(k));
            {acc4} accv = {acc4}(0);
            #pragma clang loop unroll_count({unroll})
            for(uint j=lane;j<k4;j+=32u) accv = fma({acc4}(a4[j]), {acc4}(b4[j]), accv);
            sum = (accv.x + accv.y) + (accv.z + accv.w);
        }} else {{
            #pragma clang loop unroll_count({unroll})
            for(uint j=lane;j<k;j+=32u)
                sum=fma(Acc(a[ulong(row)*ulong(k)+j]),Acc(b[ulong(col)*ulong(k)+j]),sum);
        }}
        sum=simd_sum(sum);
        if(lane==0u) out[ulong(col)*ulong(m)+row]=float(sum);
"""
    else:
        code += f"""        for(uint start=0;start<k;start+=BK) {{
            #pragma clang loop unroll_count({unroll})
            for(uint j=start;j<min(start+BK,k);++j)
                sum=fma(Acc(a[ulong(row)*ulong(k)+j]),Acc(b[ulong(col)*ulong(k)+j]),sum);
        }}
        out[ulong(col)*ulong(m)+row]=float(sum);
"""
    code += "    }\n}\n"
    code.encode("ascii")
    return code


def compile_msl(g: KernelGenome, path: Path, sdk: str = "macosx") -> Path:
    if sdk not in ("macosx", "iphoneos"):
        raise ValueError("expected macosx or iphoneos")
    path.write_text(emit_msl(g), encoding="ascii")
    air = path.with_suffix(".air")
    subprocess.run(["xcrun", "-sdk", sdk, "metal", "-fno-fast-math", "-c", str(path), "-o", str(air)], check=True)
    return air
