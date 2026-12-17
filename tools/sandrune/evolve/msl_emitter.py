"""Dense Metal candidates. A and B are row-major MxK and NxK, D is NxM."""

from pathlib import Path
import subprocess

from .device_profiles import get_device_profile
from .kernel_space import KernelGenome


def geometry(g: KernelGenome) -> tuple[int, int, int, int]:
    profile = get_device_profile(g.device_profile)
    if profile.driver_backend != "apple_metal" or g.warp_size != 32:
        raise ValueError("native Metal profile with SIMD width 32 required")
    if g.op not in ("mul_mat_vec_fp", "mul_mm_scalar") or g.quant_type not in (
        "f16",
        "f32",
    ):
        raise ValueError(
            "Metal supports dense f16/f32 mul_mat_vec_fp and mul_mm_scalar"
        )
    vec = g.op == "mul_mat_vec_fp"
    dims = (
        (g.num_rows, 1, 32, g.k_unroll) if vec else (g.bm, g.bn, g.bk, g.k_loop_unroll)
    )
    if any(type(x) is not int or not 1 <= x <= 256 for x in dims) or dims[-1] > 16:
        raise ValueError("invalid tile or unroll")
    if (
        type(g.block_size) is not int
        or not 32 <= g.block_size <= profile.max_workgroup_size
        or g.block_size % 32
    ):
        raise ValueError("invalid threadgroup size")
    if (
        g.f16acc not in (0, 1)
        or (g.quant_type == "f32" and g.f16acc)
        or g.split_k != 1
        or g.spec_overrides
        or g.swizzle_a
        or g.swizzle_b
        or g.lane_perm
    ):
        raise ValueError("unsupported Metal specialization")
    return dims


def emit_msl(g: KernelGenome) -> str:
    bm, bn, bk, unroll = geometry(g)
    vec = g.op == "mul_mat_vec_fp"
    scalar = "half" if g.quant_type == "f16" else "float"
    acc = "half" if g.f16acc else "float"
    code = f"""#include <metal_stdlib>
using namespace metal;
constant uint BM={bm}, BN={bn}, BK={bk}, TG={g.block_size}, SIMD_GROUPS=TG/32;
using Acc = {acc};
kernel void candidate(device const {scalar} *a [[buffer(0)]],
                      device const {scalar} *b [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant uint4 &shape [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {{
    uint m=shape.x, n=shape.y, k=shape.z;
    for(uint cell={"sg" if vec else "tid"}; cell<BM*BN; cell+={"SIMD_GROUPS" if vec else "TG"}) {{
        uint row=group.x*BM+cell%BM, col=group.y*BN+cell/BM;
        if(row>=m || col>=n) continue;
        Acc sum=Acc(0);
"""
    if vec:
        code += f"""        #pragma clang loop unroll_count({unroll})
        for(uint j=lane;j<k;j+=32)
            sum=fma(Acc(a[row*k+j]),Acc(b[col*k+j]),sum);
        sum=simd_sum(sum);
        if(lane==0) out[col*m+row]=float(sum);
"""
    else:
        code += f"""        for(uint start=0;start<k;start+=BK) {{
            #pragma clang loop unroll_count({unroll})
            for(uint j=start;j<min(start+BK,k);++j)
                sum=fma(Acc(a[row*k+j]),Acc(b[col*k+j]),sum);
        }}
        out[col*m+row]=float(sum);
"""
    code += "    }\n}\n"
    code.encode("ascii")
    return code


def compile_msl(g: KernelGenome, path: Path, sdk: str = "macosx") -> Path:
    if sdk not in ("macosx", "iphoneos"):
        raise ValueError("expected macosx or iphoneos")
    path.write_text(emit_msl(g), encoding="ascii")
    air = path.with_suffix(".air")
    subprocess.run(
        [
            "xcrun",
            "-sdk",
            sdk,
            "metal",
            "-fno-fast-math",
            "-c",
            str(path),
            "-o",
            str(air),
        ],
        check=True,
    )
    return air
