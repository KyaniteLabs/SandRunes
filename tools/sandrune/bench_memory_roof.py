#!/usr/bin/env python3
"""
Portable true-silicon Vulkan memory-roof microbenchmark & roofline calibrator.

Compiles standalone Vulkan 1.1+ compute shaders + dlopen-based C++ probe
(vk_roof_probe.cpp) and validates sandrunes.silicon_roof.v1 telemetry,
explicitly distinguishing theoretical DRAM spec bandwidth from true empirical
stream_read_gbs achieved on actual hardware.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import ntpath
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "sandrunes.silicon_roof.v1"
ADB_REMOTE_ROOT = "/data/local/tmp/sandrune-evolve"
ADB_ROOF_DIR = f"{ADB_REMOTE_ROOT}/roof"
ADB_LOCAL_PROBE_ENV = "SANDRUNE_ANDROID_VK_ROOF_PROBE"
_ADB_SERIAL_RE = re.compile(r"\A[A-Za-z0-9._:@-]{1,128}\Z")
_ADB_SAFE_PATH_RE = re.compile(r"\A/[A-Za-z0-9._/-]{1,240}\Z")
_ADB_RC_RE = re.compile(r"(?m)^__SANDRUNE_RC__=(\d+)\r?$")
STRIDED_MODES: tuple[str, ...] = ("sb8_144b", "aos_18b", "aos_34b", "aos_144b")
FMA_SWEEP_POINTS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
ALLOWED_TIMING_SOURCES = frozenset({"gpu_timestamp", "host_wall_clock"})
SHADER_NAMES: tuple[str, ...] = (
    "fill_entropy",
    "stream_read_uvec4",
    "stream_copy_uvec4",
    "strided_qblock_read",
    "fma_intensity_sweep",
)

SHADERS: dict[str, str] = {
    "fill_entropy": """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer SrcWords {
    uint src_words[];
};
layout(std430, binding = 2) buffer SinkBuf {
    uint sink_words[];
};
layout(push_constant) uniform PushConstants {
    uint count;
    uint param0;
    uint param1;
    uint param2;
    uint iter_salt;
    float mul;
    float add;
    float pad;
} pc;

shared uint sh_xor[256];

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * 256u;
    uint acc = 0u;
    for (uint i = gl_GlobalInvocationID.x; i < pc.count; i += stride) {
        uint h = i * 747796405u + 2891336453u + pc.iter_salt;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        uint w = 0x3F000000u | (h & 0x007FFFFFu);
        src_words[i] = w;
        acc ^= w;
    }
    sh_xor[lid] = acc;
    barrier();
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (lid < off) {
            sh_xor[lid] ^= sh_xor[lid + off];
        }
        barrier();
    }
    if (lid == 0u) {
        uint val = sh_xor[0];
        uint h = val ^ (pc.iter_salt * 2654435761u);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        if (gl_WorkGroupID.x == 0u && h == 0u) {
            h = 0x80000001u;
        }
        atomicAdd(sink_words[gl_WorkGroupID.x & 255u], h);
    }
}
""",
    "stream_read_uvec4": """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer SrcBuf {
    uvec4 src_data[];
};
layout(std430, binding = 1) readonly buffer SrcBuf2 {
    uvec2 src_data2[];
};
layout(std430, binding = 2) buffer SinkBuf {
    uint sink_words[];
};
layout(push_constant) uniform PushConstants {
    uint count;
    uint param0;
    uint param1;
    uint param2;
    uint iter_salt;
    float mul;
    float add;
    float pad;
} pc;

shared uint sh_xor[256];

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint h = 0u;
    if (pc.param0 == 0u) {
        // Mode 0: Low-register contiguous per-WG 128-bit uvec4 stream (zero inner multiply, max occupancy).
        uint per_wg = (pc.count + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
        per_wg = (per_wg + 255u) & ~255u;
        uint start = gl_WorkGroupID.x * per_wg;
        uint end = min(pc.count, start + per_wg);
        uvec4 a0 = uvec4(0u);
        for (uint idx = start + lid; idx < end; idx += 256u) {
            a0 ^= src_data[idx];
        }
        h = a0.x ^ a0.y ^ a0.z ^ a0.w;
    } else if (pc.param0 == 1u) {
        // Mode 1: 4x-unrolled contiguous per-WG 128-bit uvec4 stream (max MLP on wide-bus dGPUs).
        uint n_chunks = pc.count / 1024u;
        uint chunks_per_wg = (n_chunks + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
        uint c_start = gl_WorkGroupID.x * chunks_per_wg;
        uint c_end = min(n_chunks, c_start + chunks_per_wg);
        uvec4 a0 = uvec4(0u);
        uvec4 a1 = uvec4(0u);
        uvec4 a2 = uvec4(0u);
        uvec4 a3 = uvec4(0u);
        for (uint c = c_start; c < c_end; ++c) {
            uint idx = c * 1024u + lid;
            a0 ^= src_data[idx];
            a1 ^= src_data[idx + 256u];
            a2 ^= src_data[idx + 512u];
            a3 ^= src_data[idx + 768u];
        }
        uint fast_end = n_chunks * 1024u;
        for (uint t = fast_end + gl_GlobalInvocationID.x; t < pc.count; t += gl_NumWorkGroups.x * 256u) {
            a0 ^= src_data[t];
        }
        uvec4 v = (a0 ^ a1) ^ (a2 ^ a3);
        h = v.x ^ v.y ^ v.z ^ v.w;
    } else if (pc.param0 == 2u) {
        // Mode 2: 2x-unrolled contiguous per-WG 64-bit uvec2 stream.
        uint cnt2 = pc.count * 2u;
        uint n_chunks = cnt2 / 512u;
        uint chunks_per_wg = (n_chunks + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
        uint c_start = gl_WorkGroupID.x * chunks_per_wg;
        uint c_end = min(n_chunks, c_start + chunks_per_wg);
        uvec2 a0 = uvec2(0u);
        uvec2 a1 = uvec2(0u);
        for (uint c = c_start; c < c_end; ++c) {
            uint idx = c * 512u + lid;
            a0 ^= src_data2[idx];
            a1 ^= src_data2[idx + 256u];
        }
        uint fast_end = n_chunks * 512u;
        for (uint t = fast_end + gl_GlobalInvocationID.x; t < cnt2; t += gl_NumWorkGroups.x * 256u) {
            a0 ^= src_data2[t];
        }
        uvec2 v = a0 ^ a1;
        h = v.x ^ v.y;
    } else {
        // Mode 3: 4x-unrolled grid-stride coalesced 128-bit uvec4 stream (saturates wide UMA/VRAM channels).
        uint stride = gl_NumWorkGroups.x * 256u;
        uint step4 = stride * 4u;
        uint limit4 = (pc.count > stride * 3u) ? (pc.count - stride * 3u) : 0u;
        uvec4 a0 = uvec4(0u);
        uvec4 a1 = uvec4(0u);
        uvec4 a2 = uvec4(0u);
        uvec4 a3 = uvec4(0u);
        uint idx = gl_GlobalInvocationID.x;
        for (; idx < limit4; idx += step4) {
            a0 ^= src_data[idx];
            a1 ^= src_data[idx + stride];
            a2 ^= src_data[idx + stride * 2u];
            a3 ^= src_data[idx + stride * 3u];
        }
        for (; idx < pc.count; idx += stride) {
            a0 ^= src_data[idx];
        }
        uvec4 v = (a0 ^ a1) ^ (a2 ^ a3);
        h = v.x ^ v.y ^ v.z ^ v.w;
    }
    // Full-coverage epilogue outside the timed inner loop (2 barriers, 1 atomicAdd/WG):
    // every invocation across every workgroup mixes its accumulator with its global ID
    // so identical upper bits or duplicate words across lanes never cancel out.
    uint m = h ^ (gl_GlobalInvocationID.x * 2654435761u);
    m ^= m >> 16u;
    m *= 0x7feb352du;
    m ^= m >> 15u;
    sh_xor[lid] = m;
    barrier();
    if (lid < 32u) {
        sh_xor[lid] = sh_xor[lid] ^ sh_xor[lid + 32u] ^ sh_xor[lid + 64u] ^ sh_xor[lid + 96u] ^
                      sh_xor[lid + 128u] ^ sh_xor[lid + 160u] ^ sh_xor[lid + 192u] ^ sh_xor[lid + 224u];
    }
    barrier();
    if (lid == 0u) {
        uint s = 0u;
        for (uint i = 0u; i < 32u; ++i) {
            s ^= sh_xor[i];
        }
        uint x = s ^ (pc.iter_salt * 2654435761u) ^ (gl_WorkGroupID.x * 0x9e3779b9u);
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        if (gl_WorkGroupID.x == 0u && x == 0u) {
            x = 0x80000001u;
        }
        atomicAdd(sink_words[gl_WorkGroupID.x & 255u], x);
    }
}
""",
    "stream_copy_uvec4": """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer SrcBuf {
    uvec4 src_data[];
};
layout(std430, binding = 1) writeonly buffer DstBuf {
    uvec4 dst_data[];
};
layout(std430, binding = 2) buffer SinkBuf {
    uint sink_words[];
};
layout(push_constant) uniform PushConstants {
    uint count;
    uint param0;
    uint param1;
    uint param2;
    uint iter_salt;
    float mul;
    float add;
    float pad;
} pc;

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint base = gl_WorkGroupID.x * 1024u + lid;
    uint step_n = gl_NumWorkGroups.x * 1024u;
    uvec4 sample_v = uvec4(0u);

    for (uint idx = base; idx < pc.count; idx += step_n) {
        if (idx + 768u < pc.count) {
            uvec4 v0 = src_data[idx];
            uvec4 v1 = src_data[idx + 256u];
            uvec4 v2 = src_data[idx + 512u];
            uvec4 v3 = src_data[idx + 768u];
            dst_data[idx] = v0;
            dst_data[idx + 256u] = v1;
            dst_data[idx + 512u] = v2;
            dst_data[idx + 768u] = v3;
            sample_v ^= v0;
        } else {
            uvec4 v0 = src_data[idx];
            dst_data[idx] = v0;
            sample_v ^= v0;
            if (idx + 256u < pc.count) dst_data[idx + 256u] = src_data[idx + 256u];
            if (idx + 512u < pc.count) dst_data[idx + 512u] = src_data[idx + 512u];
            if (idx + 768u < pc.count) dst_data[idx + 768u] = src_data[idx + 768u];
        }
    }

    if (gl_GlobalInvocationID.x == 0u) {
        uint val = (sample_v.x ^ sample_v.y ^ sample_v.z ^ sample_v.w) | 1u;
        uint h = val ^ (pc.iter_salt * 2654435761u);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        if (gl_WorkGroupID.x == 0u && h == 0u) {
            h = 0x80000001u;
        }
        atomicAdd(sink_words[gl_WorkGroupID.x & 255u], h);
    }
}
""",
    "strided_qblock_read": """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer SrcVec4 {
    uvec4 src_u4[];
};
layout(std430, binding = 1) readonly buffer SrcWords {
    uint src_w[];
};
layout(std430, binding = 2) buffer SinkBuf {
    uint sink_words[];
};
layout(push_constant) uniform PushConstants {
    uint count;
    uint param0;
    uint param1;
    uint param2;
    uint iter_salt;
    float mul;
    float add;
    float pad;
} pc;

shared uint sh_xor[256];

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint mode = pc.param0;
    uint num_rows = pc.param1;
    uint blocks_per_row = pc.param2;

    uint acc = 0u;
    uvec4 acc4 = uvec4(0u);

    for (uint r = gl_WorkGroupID.x; r < num_rows; r += gl_NumWorkGroups.x) {
        if (mode == 0u) {
            uint row_u4 = blocks_per_row * 9u;
            uint base_u4 = r * row_u4;
            for (uint u = lid; u < row_u4; u += 256u) {
                acc4 ^= src_u4[base_u4 + u];
            }
        } else if (mode == 1u) {
            uint row_base_b = r * blocks_per_row * 18u;
            for (uint b = lid; b < blocks_per_row; b += 256u) {
                uint byte_off = row_base_b + b * 18u;
                uint wi = byte_off >> 2u;
                uint sh = (byte_off & 3u) * 8u;
                uint w0 = src_w[wi];
                uint w1 = src_w[wi + 1u];
                uint w2 = src_w[wi + 2u];
                uint w3 = src_w[wi + 3u];
                uint w4 = src_w[wi + 4u];
                uint d_bits = (w0 >> sh) & 0xFFFFu;
                uint q0 = (sh == 0u) ? ((w0 >> 16u) | (w1 << 16u)) : w1;
                uint q1 = (sh == 0u) ? ((w1 >> 16u) | (w2 << 16u)) : w2;
                uint q2 = (sh == 0u) ? ((w2 >> 16u) | (w3 << 16u)) : w3;
                uint q3 = (sh == 0u) ? ((w3 >> 16u) | (w4 << 16u)) : w4;
                acc ^= (d_bits ^ q0 ^ q1 ^ q2 ^ q3);
            }
        } else if (mode == 2u) {
            uint row_base_b = r * blocks_per_row * 34u;
            for (uint b = lid; b < blocks_per_row; b += 256u) {
                uint byte_off = row_base_b + b * 34u;
                uint wi = byte_off >> 2u;
                uint sh = (byte_off & 3u) * 8u;
                uint prev = src_w[wi];
                uint d_bits = (prev >> sh) & 0xFFFFu;
                acc ^= d_bits;
                for (uint j = 0u; j < 8u; ++j) {
                    uint cur = src_w[wi + 1u + j];
                    uint qw = (sh == 0u) ? ((prev >> 16u) | (cur << 16u)) : cur;
                    acc ^= qw;
                    prev = cur;
                }
            }
        } else {
            uint row_base_w = r * blocks_per_row * 36u;
            for (uint b = lid; b < blocks_per_row; b += 256u) {
                uint wi = row_base_w + b * 36u;
                uint b_acc = 0u;
                for (uint j = 0u; j < 36u; ++j) {
                    b_acc ^= src_w[wi + j];
                }
                acc ^= b_acc;
            }
        }
    }

    sh_xor[lid] = acc ^ acc4.x ^ acc4.y ^ acc4.z ^ acc4.w;
    barrier();
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (lid < off) {
            sh_xor[lid] ^= sh_xor[lid + off];
        }
        barrier();
    }
    if (lid == 0u) {
        uint val = sh_xor[0];
        uint h = val ^ (pc.iter_salt * 2654435761u);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        if (gl_WorkGroupID.x == 0u && h == 0u) {
            h = 0x80000001u;
        }
        atomicAdd(sink_words[gl_WorkGroupID.x & 255u], h);
    }
}
""",
    "fma_intensity_sweep": """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer SrcF4 {
    vec4 src_f4[];
};
layout(std430, binding = 2) buffer SinkBuf {
    uint sink_words[];
};
layout(push_constant) uniform PushConstants {
    uint count;
    uint param0;
    uint param1;
    uint param2;
    uint iter_salt;
    float mul;
    float add;
    float pad;
} pc;

shared uint sh_xor[256];

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint total_v4 = pc.count * 4u;
    uint base = gl_WorkGroupID.x * 1024u + lid;
    uint step_n = gl_NumWorkGroups.x * 1024u;
    vec4 mul4 = vec4(pc.mul);
    vec4 add4 = vec4(pc.add);
    vec4 acc = vec4(0.0);

    for (uint idx = base; idx < total_v4; idx += step_n) {
        vec4 v0 = src_f4[idx];
        vec4 v1 = (idx + 256u < total_v4) ? src_f4[idx + 256u] : vec4(0.5);
        vec4 v2 = (idx + 512u < total_v4) ? src_f4[idx + 512u] : vec4(0.5);
        vec4 v3 = (idx + 768u < total_v4) ? src_f4[idx + 768u] : vec4(0.5);

        for (uint k = 0u; k < pc.param0; ++k) {
            v0 = fma(v0, mul4, add4);
            v1 = fma(v1, mul4, add4);
            v2 = fma(v2, mul4, add4);
            v3 = fma(v3, mul4, add4);
            v0 = fma(v0, mul4, add4);
            v1 = fma(v1, mul4, add4);
            v2 = fma(v2, mul4, add4);
            v3 = fma(v3, mul4, add4);
        }
        acc += (v0 + v1) + (v2 + v3);
    }

    uvec4 bits = floatBitsToUint(acc);
    sh_xor[lid] = bits.x ^ bits.y ^ bits.z ^ bits.w;
    barrier();
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (lid < off) {
            sh_xor[lid] ^= sh_xor[lid + off];
        }
        barrier();
    }
    if (lid == 0u) {
        uint val = sh_xor[0];
        uint h = val ^ (pc.iter_salt * 2654435761u);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        if (gl_WorkGroupID.x == 0u && h == 0u) {
            h = 0x80000001u;
        }
        atomicAdd(sink_words[gl_WorkGroupID.x & 255u], h);
    }
}
""",
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _reject_json_constant(token: str) -> Any:
    raise RuntimeError(f"Non-finite JSON constant rejected: {token!r}")


def _strict_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    require(type(val) is str, f"{name} must be a strict str, got {type(val).__name__}")
    if not allow_empty:
        require(len(val.strip()) > 0, f"{name} must be non-empty")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    require(type(val) is bool, f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def _strict_int(val: Any, name: str) -> int:
    require(type(val) is int, f"{name} must be a strict int (not bool), got {type(val).__name__}")
    return val


def _strict_number(val: Any, name: str) -> float:
    require(type(val) in (int, float), f"{name} must be int or float (not bool), got {type(val).__name__}")
    try:
        fval = float(val)
    except OverflowError:
        require(False, f"{name} exceeds finite float range")
    require(math.isfinite(fval), f"{name} must be finite, got {val!r}")
    return fval


def _strict_dict(val: Any, name: str) -> Mapping[str, Any]:
    require(isinstance(val, dict), f"{name} must be a JSON object, got {type(val).__name__}")
    return val


def _check_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        require(math.isfinite(obj), f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            require(type(k) is str, f"JSON key at {path} must be str, got {type(k).__name__}")
            _check_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _check_all_finite_json(item, f"{path}[{idx}]")


def canonical_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    _check_all_finite_json(obj)
    return json.dumps(obj, allow_nan=False, indent=indent, sort_keys=True)


def resolve_spirv_tool(name: str) -> Path:
    require(bool(name) and "/" not in name and "\\" not in name, f"Invalid tool name: {name!r}")
    names = [name]
    if sys.platform == "win32" and not name.lower().endswith(".exe"):
        names = [f"{name}.exe", name]
    override_dir = os.environ.get("SANDRUNE_SPIRV_BIN_DIR", "").strip()
    if override_dir:
        for nm in names:
            candidate = Path(override_dir) / nm
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    for nm in names:
        found = shutil.which(nm)
        if found:
            cand_path = Path(found)
            if cand_path.is_file() and os.access(cand_path, os.X_OK):
                return cand_path
    vk_sdk = os.environ.get("VULKAN_SDK", "").strip()
    if vk_sdk:
        sdk_sub = "Bin" if sys.platform == "win32" else "bin"
        for nm in names:
            sdk_cand = Path(vk_sdk) / sdk_sub / nm
            if sdk_cand.is_file() and os.access(sdk_cand, os.X_OK):
                return sdk_cand
    if sys.platform != "win32":
        usr_cand = Path("/usr/bin") / name
        if usr_cand.is_file() and os.access(usr_cand, os.X_OK):
            return usr_cand
    raise RuntimeError(
        f"Required SPIR-V tool {name!r} not found in SANDRUNE_SPIRV_BIN_DIR, PATH, VULKAN_SDK, or /usr/bin"
    )


def compile_shaders(out_dir: Path, *, validate_spirv: bool = False) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    glslc = resolve_spirv_tool("glslc")
    spirv_val: Path | None = None
    if validate_spirv:
        spirv_val = resolve_spirv_tool("spirv-val")

    compiled: dict[str, Path] = {}
    for shader_name in SHADER_NAMES:
        comp_path = out_dir / f"{shader_name}.comp"
        spv_path = out_dir / f"{shader_name}.spv"
        comp_path.write_text(SHADERS[shader_name], encoding="ascii")
        res = subprocess.run(
            [str(glslc), "-O", "--target-env=vulkan1.1", "-fshader-stage=compute", str(comp_path), "-o", str(spv_path)],
            text=True,
            capture_output=True,
        )
        require(
            res.returncode == 0,
            f"glslc failed compiling {comp_path.name}: {res.stdout}\n{res.stderr}".strip(),
        )
        require(spv_path.is_file() and spv_path.stat().st_size > 0, f"Missing or empty SPV: {spv_path}")
        if spirv_val is not None:
            vres = subprocess.run(
                [str(spirv_val), "--target-env", "vulkan1.1", str(spv_path)],
                text=True,
                capture_output=True,
            )
            require(
                vres.returncode == 0,
                f"spirv-val failed for {spv_path.name}: {vres.stdout}\n{vres.stderr}".strip(),
            )
        compiled[shader_name] = spv_path
    return compiled


def build_probe_compile_cmd(
    src_path: Path,
    out_bin: Path,
    cxx: str | None = None,
    *,
    platform_name: str | None = None,
) -> tuple[list[str], Path]:
    plat = sys.platform if platform_name is None else platform_name
    if plat == "win32":
        resolved_out = out_bin if out_bin.suffix.lower() == ".exe" else Path(f"{out_bin}.exe")
        compiler = cxx
        if compiler is None:
            for cand in ("cl.exe", "cl", "clang++.exe", "clang++", "g++.exe", "g++"):
                found = shutil.which(cand)
                if found:
                    compiler = found
                    break
            if compiler is None:
                compiler = "cl.exe"
        stem = ntpath.splitext(ntpath.basename(compiler))[0].lower()
        if stem in ("cl", "clang-cl"):
            obj_path = resolved_out.with_suffix(".obj")
            cmd = [
                compiler,
                "/nologo",
                "/O2",
                "/W4",
                "/EHsc",
                "/std:c++17",
                str(src_path),
                f"/Fe:{resolved_out}",
                f"/Fo:{obj_path}",
            ]
        else:
            cmd = [compiler, "-O2", "-std=c++17", str(src_path), "-o", str(resolved_out)]
        return cmd, resolved_out
    compiler = cxx if cxx is not None else "g++"
    return [compiler, "-O2", "-std=c++17", str(src_path), "-ldl", "-o", str(out_bin)], out_bin


def compile_probe_binary(src_path: Path, out_bin: Path, cxx: str | None = None) -> Path:
    src_path = Path(src_path)
    out_bin = Path(out_bin)
    require(src_path.is_file(), f"Probe C++ source not found: {src_path}")
    cmd, resolved_out = build_probe_compile_cmd(src_path, out_bin, cxx=cxx)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    obj_paths = [Path(arg[4:]) for arg in cmd if arg.startswith("/Fo:")]
    try:
        res = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
        )
        require(res.returncode == 0, f"Failed compiling {src_path.name}: {res.stdout}\n{res.stderr}".strip())
        require(resolved_out.is_file() and os.access(resolved_out, os.X_OK), f"Built binary not executable: {resolved_out}")
        return resolved_out
    finally:
        for obj_path in obj_paths:
            try:
                obj_path.unlink(missing_ok=True)
            except OSError:
                pass


def _validate_timing_block(obj: Mapping[str, Any], name: str) -> tuple[float, float, float]:
    med = _strict_number(obj.get("median_us"), f"{name}.median_us")
    iqr = _strict_number(obj.get("iqr_us"), f"{name}.iqr_us")
    p95 = _strict_number(obj.get("p95_us"), f"{name}.p95_us")
    require(med > 0.0, f"{name}.median_us must be > 0, got {med}")
    require(iqr >= 0.0, f"{name}.iqr_us must be >= 0, got {iqr}")
    require(p95 + 1e-9 >= med, f"{name}.p95_us ({p95}) must be >= median_us ({med})")
    return med, iqr, p95


DEFAULT_MAX_RECEIPT_AGE_HOURS = 168


def validate_generated_at(obj, max_receipt_age_hours=DEFAULT_MAX_RECEIPT_AGE_HOURS):
    hours = _strict_number(max_receipt_age_hours, "max_receipt_age_hours")
    require(hours > 0, "receipt age limit must be positive")
    stamp = _strict_str(obj.get("generated_at"), "generated_at")
    require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", stamp),
            "generated_at must be ISO-8601 UTC")
    try:
        generated = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RuntimeError("invalid generated_at") from exc
    age = (datetime.now(timezone.utc) - generated).total_seconds()
    require(0 <= age / 3600 <= hours, "stale or future generated_at")
    return generated


def validate_silicon_roof_receipt(obj: Any, max_receipt_age_hours=DEFAULT_MAX_RECEIPT_AGE_HOURS) -> dict[str, Any]:
    root = _strict_dict(obj, "receipt")
    validate_generated_at(root, max_receipt_age_hours)
    _check_all_finite_json(root)
    schema = _strict_str(root.get("schema_version"), "receipt.schema_version")
    require(schema == SCHEMA_VERSION, f"Unexpected schema_version {schema!r}; expected {SCHEMA_VERSION!r}")
    _strict_str(root.get("units"), "receipt.units")

    dev = _strict_dict(root.get("device"), "receipt.device")
    idx = _strict_int(dev.get("index"), "device.index")
    require(idx >= 0, f"device.index must be >= 0, got {idx}")
    _strict_str(dev.get("name"), "device.name")
    vendor_id = _strict_int(dev.get("vendor_id"), "device.vendor_id")
    require(vendor_id >= 0, f"device.vendor_id must be >= 0, got {vendor_id}")
    _strict_str(dev.get("vendor"), "device.vendor")
    device_id = _strict_int(dev.get("device_id"), "device.device_id")
    require(device_id >= 0, f"device.device_id must be >= 0, got {device_id}")
    _strict_str(dev.get("device_type"), "device.device_type")
    _strict_str(dev.get("api_version"), "device.api_version")
    _strict_str(dev.get("driver_version"), "device.driver_version", allow_empty=True)
    _strict_str(dev.get("driver_name"), "device.driver_name", allow_empty=True)
    _strict_str(dev.get("driver_info"), "device.driver_info", allow_empty=True)
    dev_uuid = _strict_str(dev.get("device_uuid"), "device.device_uuid")
    require(
        re.fullmatch(r"\A[0-9a-fA-F]{32}\Z", dev_uuid) is not None,
        f"device.device_uuid must be exactly 32 hex chars, got {dev_uuid!r}",
    )
    ts_src = _strict_str(dev.get("timing_source"), "device.timing_source")
    require(ts_src in ALLOWED_TIMING_SOURCES, f"Invalid timing_source {ts_src!r}")
    ts_period = _strict_number(dev.get("timestamp_period_ns"), "device.timestamp_period_ns")
    require(ts_period >= 0.0, f"device.timestamp_period_ns must be >= 0, got {ts_period}")
    ts_valid_bits = _strict_int(dev.get("timestamp_valid_bits"), "device.timestamp_valid_bits")
    require(0 <= ts_valid_bits <= 64, f"device.timestamp_valid_bits must be in [0, 64], got {ts_valid_bits}")
    if ts_src == "gpu_timestamp":
        require(
            ts_valid_bits > 0 and ts_period > 0.0,
            f"gpu_timestamp timing_source requires timestamp_valid_bits > 0 and timestamp_period_ns > 0, "
            f"got bits={ts_valid_bits}, period={ts_period}",
        )
    dev_total = _strict_int(dev.get("device_local_total_bytes"), "device.device_local_total_bytes")
    require(dev_total > 0, f"device.device_local_total_bytes must be > 0, got {dev_total}")
    dev_avail = _strict_int(dev.get("device_local_available_bytes"), "device.device_local_available_bytes")
    require(dev_avail >= 0, f"device.device_local_available_bytes must be >= 0, got {dev_avail}")
    _strict_bool(dev.get("memory_budget_supported"), "device.memory_budget_supported")

    cfg = _strict_dict(root.get("config"), "receipt.config")
    size_mib = _strict_int(cfg.get("size_mib"), "config.size_mib")
    size_bytes = _strict_int(cfg.get("size_bytes"), "config.size_bytes")
    reps = _strict_int(cfg.get("reps"), "config.reps")
    warmup = _strict_int(cfg.get("warmup"), "config.warmup")
    iters = _strict_int(cfg.get("iters"), "config.iters")
    alloc_limit_bytes = _strict_int(cfg.get("alloc_limit_bytes"), "config.alloc_limit_bytes")
    requested_dev_bytes = _strict_int(cfg.get("requested_device_bytes"), "config.requested_device_bytes")
    require(4 <= size_mib <= 2048, f"config.size_mib out of range [4, 2048]: {size_mib}")
    require(size_bytes >= 16384, f"config.size_bytes must be >= 16384, got {size_bytes}")
    require(reps >= 3, f"config.reps must be >= 3, got {reps}")
    require(warmup >= 0, f"config.warmup must be >= 0, got {warmup}")
    require(iters >= 1, f"config.iters must be >= 1, got {iters}")
    require(alloc_limit_bytes > 0, f"config.alloc_limit_bytes must be > 0, got {alloc_limit_bytes}")
    require(requested_dev_bytes > 0, f"config.requested_device_bytes must be > 0, got {requested_dev_bytes}")
    require(
        requested_dev_bytes <= alloc_limit_bytes,
        f"config.requested_device_bytes ({requested_dev_bytes}) exceeds config.alloc_limit_bytes ({alloc_limit_bytes})",
    )

    ck = _strict_dict(root.get("checksums"), "receipt.checksums")
    for name in (SHADER_NAMES[:3] if root.get("backend") == "metal" else SHADER_NAMES):
        cval = _strict_int(ck.get(name), f"checksums.{name}")
        require(cval > 0, f"checksums.{name} must be > 0, got {cval}")

    s_read = _strict_dict(root.get("stream_read_uvec4"), "receipt.stream_read_uvec4")
    require(_strict_int(s_read.get("bytes"), "stream_read_uvec4.bytes") > 0, "stream_read_uvec4.bytes <= 0")
    _validate_timing_block(s_read, "stream_read_uvec4")
    sr_blk_gbs = _strict_number(s_read.get("gbs"), "stream_read_uvec4.gbs")
    require(sr_blk_gbs > 0.0, "stream_read_uvec4.gbs must be > 0")

    s_copy = _strict_dict(root.get("stream_copy_uvec4"), "receipt.stream_copy_uvec4")
    require(_strict_int(s_copy.get("bytes"), "stream_copy_uvec4.bytes") > 0, "stream_copy_uvec4.bytes <= 0")
    _validate_timing_block(s_copy, "stream_copy_uvec4")
    sc_blk_gbs = _strict_number(s_copy.get("gbs"), "stream_copy_uvec4.gbs")
    require(sc_blk_gbs > 0.0, "stream_copy_uvec4.gbs must be > 0")

    stream_read_gbs = _strict_number(root.get("stream_read_gbs"), "receipt.stream_read_gbs")
    stream_copy_gbs = _strict_number(root.get("stream_copy_gbs"), "receipt.stream_copy_gbs")
    require(stream_read_gbs > 0.0, "stream_read_gbs must be > 0")
    require(stream_copy_gbs > 0.0, "stream_copy_gbs must be > 0")
    require(abs(stream_read_gbs - sr_blk_gbs) <= 1e-4, "stream_read_gbs disagrees with stream_read_uvec4.gbs")
    require(abs(stream_copy_gbs - sc_blk_gbs) <= 1e-4, "stream_copy_gbs disagrees with stream_copy_uvec4.gbs")

    sru4_gbs = 0.0
    if "stream_read_unroll4" in root and root["stream_read_unroll4"] is not None:
        s_ru4 = _strict_dict(root.get("stream_read_unroll4"), "receipt.stream_read_unroll4")
        require(_strict_int(s_ru4.get("bytes"), "stream_read_unroll4.bytes") > 0, "stream_read_unroll4.bytes <= 0")
        _validate_timing_block(s_ru4, "stream_read_unroll4")
        sru4_gbs = _strict_number(s_ru4.get("gbs"), "stream_read_unroll4.gbs")
        require(sru4_gbs > 0.0, "stream_read_unroll4.gbs must be > 0")
    if "stream_read_unroll4_gbps" in root and root["stream_read_unroll4_gbps"] is not None:
        top_ru4 = _strict_number(root.get("stream_read_unroll4_gbps"), "receipt.stream_read_unroll4_gbps")
        require(top_ru4 > 0.0, "stream_read_unroll4_gbps must be > 0")
        if sru4_gbs > 0.0:
            require(
                abs(top_ru4 - sru4_gbs) <= 1e-4,
                "stream_read_unroll4_gbps disagrees with stream_read_unroll4.gbs",
            )
        sru4_gbs = top_ru4
    if "empirical_dram_roof_gbps" in root and root["empirical_dram_roof_gbps"] is not None:
        emp_roof = _strict_number(root.get("empirical_dram_roof_gbps"), "receipt.empirical_dram_roof_gbps")
        expected_floor = max(stream_read_gbs, sru4_gbs, stream_copy_gbs)
        require(
            emp_roof + 1e-4 >= expected_floor,
            f"empirical_dram_roof_gbps ({emp_roof}) < max(read, unroll4, copy) ({expected_floor})",
        )

    s_modes = _strict_dict(root.get("strided_modes"), "receipt.strided_modes")
    eff_map = _strict_dict(root.get("layout_efficiency_pct"), "receipt.layout_efficiency_pct")
    require(set(s_modes.keys()) == set(STRIDED_MODES), f"strided_modes keys mismatch: {sorted(s_modes.keys())}")
    require(set(eff_map.keys()) == set(STRIDED_MODES), f"layout_efficiency_pct keys mismatch: {sorted(eff_map.keys())}")
    for mode in STRIDED_MODES:
        md = _strict_dict(s_modes[mode], f"strided_modes.{mode}")
        require(_strict_int(md.get("block_bytes"), f"strided_modes.{mode}.block_bytes") > 0, f"{mode}.block_bytes <= 0")
        require(_strict_int(md.get("num_rows"), f"strided_modes.{mode}.num_rows") > 0, f"{mode}.num_rows <= 0")
        require(_strict_int(md.get("blocks_per_row"), f"strided_modes.{mode}.blocks_per_row") > 0, f"{mode}.blocks_per_row <= 0")
        require(_strict_int(md.get("logical_bytes"), f"strided_modes.{mode}.logical_bytes") > 0, f"{mode}.logical_bytes <= 0")
        _validate_timing_block(md, f"strided_modes.{mode}")
        eff_gbs = _strict_number(md.get("effective_gbs"), f"strided_modes.{mode}.effective_gbs")
        require(eff_gbs > 0.0, f"strided_modes.{mode}.effective_gbs must be > 0")
        eff_pct = _strict_number(md.get("layout_efficiency_pct"), f"strided_modes.{mode}.layout_efficiency_pct")
        require(eff_pct > 0.0, f"strided_modes.{mode}.layout_efficiency_pct must be > 0")
        map_pct = _strict_number(eff_map[mode], f"layout_efficiency_pct.{mode}")
        require(abs(eff_pct - map_pct) <= 1e-2, f"layout_efficiency_pct.{mode} mismatch")

    require(_strict_number(root.get("sb8_vs_aos18_ratio"), "sb8_vs_aos18_ratio") > 0.0, "sb8_vs_aos18_ratio <= 0")
    require(_strict_number(root.get("sb8_vs_aos34_ratio"), "sb8_vs_aos34_ratio") > 0.0, "sb8_vs_aos34_ratio <= 0")

    fma_list = root.get("fma_sweep")
    require(isinstance(fma_list, list), "receipt.fma_sweep must be a list")
    require(len(fma_list) == len(FMA_SWEEP_POINTS), f"Expected {len(FMA_SWEEP_POINTS)} fma_sweep entries")
    seen_fpb: list[int] = []
    for i, entry in enumerate(fma_list):
        ed = _strict_dict(entry, f"fma_sweep[{i}]")
        fpb = _strict_int(ed.get("flops_per_byte"), f"fma_sweep[{i}].flops_per_byte")
        seen_fpb.append(fpb)
        require(_strict_int(ed.get("bytes"), f"fma_sweep[{i}].bytes") > 0, f"fma_sweep[{i}].bytes <= 0")
        require(_strict_int(ed.get("flops"), f"fma_sweep[{i}].flops") > 0, f"fma_sweep[{i}].flops <= 0")
        _validate_timing_block(ed, f"fma_sweep[{i}]")
        require(_strict_number(ed.get("achieved_gbs"), f"fma_sweep[{i}].achieved_gbs") > 0.0, "achieved_gbs <= 0")
        require(_strict_number(ed.get("achieved_gflops"), f"fma_sweep[{i}].achieved_gflops") > 0.0, "achieved_gflops <= 0")
    require(tuple(seen_fpb) == FMA_SWEEP_POINTS, f"fma_sweep points {seen_fpb!r} != {FMA_SWEEP_POINTS!r}")

    peak_gflops = _strict_number(root.get("peak_fp32_gflops"), "receipt.peak_fp32_gflops")
    ridge = _strict_number(root.get("ridge_flop_per_byte"), "receipt.ridge_flop_per_byte")
    require(peak_gflops > 0.0, "peak_fp32_gflops must be > 0")
    require(ridge > 0.0, "ridge_flop_per_byte must be > 0")
    return dict(root)


ROOF_FLOOR_PCT = 99.0
ROOF_GOAL_PCT = 99.9
ROOF_ANOMALY_PCT = 100.5
class BackendUnavailable(RuntimeError):
    """The native toolchain or hardware backend is unavailable."""


COLD_DRAM_THRESHOLD_BYTES = 256 << 20
UNKNOWN_GPU_COLD_POOL_MIB = 256


def has_small_vulkan_cold_evidence(data: Mapping[str, Any]) -> bool:
    return (
        data.get("backend") == "vulkan"
        and data.get("empirical_cold_verified") is True
        and data["device"]["device_type"] == "integrated_gpu"
        and data["config"]["size_bytes"] >= 64 << 20
    )


def independent_rates(data: Mapping[str, Any], *, fp16: bool, cold_threshold_bytes: int = COLD_DRAM_THRESHOLD_BYTES) -> tuple[float, float, float, float]:
    """Conservative median confidence bounds from independent dispatch batches.

    With >=7 repetitions the chance all samples lie on one side of the true
    median is <=1/128 per tail. Use the fastest sample for each roof upper
    bound and the slowest candidate sample for the attainment lower bound.
    """
    cfg = data["config"]
    size = cfg["size_bytes"]
    require(data.get("validation_ok") is True, "missing single-dispatch validation")
    require(data["device"]["timing_source"] == "gpu_timestamp", "GPU timestamps required")
    require(data["device"]["device_type"] in ("integrated_gpu", "discrete_gpu"), "physical GPU required")
    require(data.get("cache_assisted") is False, "cache-assisted probe")
    require(data.get("calibration_status") in (None, "valid_dram_bound"), "untrusted calibration")
    require(cfg["requested_device_bytes"] >= 2 * size, "pool allocation mismatch")
    if data.get("backend") == "vulkan" and "empirical_cold_verified" in data:
        small = _strict_number(data.get("cache_knee_small_us"), "cache knee half-size time")
        large = _strict_number(data.get("cache_knee_large_us"), "cache knee full-size time")
        require(min(small, large) > 0, "invalid cache knee timing")
        crossed = large > 2 * small / 0.97
        require(_strict_int(data.get("cache_knee_bytes"), "cache knee bytes") == (size if crossed else 0),
                "inconsistent cache knee")
        empirical = _strict_bool(data["empirical_cold_verified"], "empirical cold evidence")
        require(empirical == (not crossed and data["device"]["timing_source"] == "gpu_timestamp"),
                "inconsistent cache knee evidence")
        if has_small_vulkan_cold_evidence(data):
            cold_threshold_bytes = min(cold_threshold_bytes, size)
    require(size == cfg["size_mib"] * 2**20 and size >= cold_threshold_bytes, "invalid cold pool")
    require(cfg["reps"] >= 7, "need at least seven roof samples")
    require(int(data["device"]["device_uuid"], 16) != 0, "missing device identity")

    def bounds(block, work, scale, rate):
        samples = block.get("samples_us")
        require(isinstance(samples, list) and len(samples) == cfg["reps"], "missing timing samples")
        times = [_strict_number(t, "sample_us") for t in samples]
        require(min(times) > 0 and len(set(times)) > 1, "invalid or invariant GPU timings")
        med = statistics.median(times)
        require(math.isclose(med, _strict_number(block.get("median_us"), "median_us"), abs_tol=0.0001), "median mismatch")
        require(math.isclose(rate, work / med / scale, rel_tol=1e-5, abs_tol=1e-6), "inconsistent throughput")
        return work / max(times) / scale, work / min(times) / scale

    streams = ["stream_read_uvec4", "stream_copy_uvec4"]
    if data.get("backend") == "metal":
        streams.append("stream_read_contig")
    if "stream_read_unroll4" in data:
        streams.append("stream_read_unroll4")
    elif "stream_read_unroll4_gbps" in data:
        raise RuntimeError("unvalidated unroll4 rate")
    rates = []
    for key in streams:
        block = data[key]
        work = size * (2 if key == "stream_copy_uvec4" else 1)
        require(block["bytes"] == work, "STREAM byte count mismatch")
        rates.append(bounds(block, work, 1e3, block["gbs"]))
    require(math.isclose(get_empirical_dram_roof_gbps(data), max(data[k]["gbs"] for k in streams)), "unmeasured DRAM peak")
    if fp16:
        block = data["fp16_fma"]
        work = _strict_int(block.get("flops"), "fp16_fma.flops")
        require(work == 65536 * 1024 * 32, "incorrect FP16 work count")
        compute = [bounds(block, work, 1e6, _strict_number(data.get("measured_peak_tflops"), "measured_peak_tflops"))]
    else:
        compute = []
        for block in data["fma_sweep"]:
            require(block["flops"] == block["bytes"] * block["flops_per_byte"], "incorrect FP32 work count")
            compute.append(bounds(block, block["flops"], 1e6, block["achieved_gflops"] / 1000))
        require(math.isclose(data["peak_fp32_gflops"], max(b["achieved_gflops"] for b in data["fma_sweep"])), "inconsistent FP32 peak")
    return tuple(max(x[i] for x in axis) for axis in (rates, compute) for i in (0, 1))


def validate_independent_roof(obj: Any, backend: str, max_receipt_age_hours=DEFAULT_MAX_RECEIPT_AGE_HOURS) -> dict[str, Any]:
    if backend == "cuda":
        if __package__:
            from .bench_cuda_roof import validate_cuda_roof_receipt
        else:
            from bench_cuda_roof import validate_cuda_roof_receipt
        data = validate_cuda_roof_receipt(obj)
        validate_generated_at(data, max_receipt_age_hours)
        return data
    if backend == "metal":
        if __package__:
            from .bench_metal_roof import validate_metal_roof_receipt
        else:
            from bench_metal_roof import validate_metal_roof_receipt
        return validate_metal_roof_receipt(obj, max_receipt_age_hours)
    data = validate_silicon_roof_receipt(obj, max_receipt_age_hours)
    require(backend == data.get("backend") == "vulkan" and data["device"]["driver_name"] != "apple_metal", "backend mismatch")
    independent_rates(data, fp16=False)
    return data


def load_independent_roof(path: Path, backend: str, max_receipt_age_hours=DEFAULT_MAX_RECEIPT_AGE_HOURS) -> dict[str, Any]:
    return validate_independent_roof(json.loads(path.read_text(), parse_constant=_reject_json_constant), backend, max_receipt_age_hours)


def get_empirical_dram_roof_gbps(receipt: Mapping[str, Any]) -> float:
    """Return max(stream_read_gbs, stream_read_unroll4_gbps, stream_copy_gbs, empirical_dram_roof_gbps)."""
    require(not (receipt.get("backend") == "cuda" and receipt.get("cache_assisted") is True),
            "CUDA budget did not admit a cold DRAM roof")
    vals = [
        _strict_number(receipt.get("stream_read_gbs"), "receipt.stream_read_gbs"),
        _strict_number(receipt.get("stream_copy_gbs"), "receipt.stream_copy_gbs"),
    ]
    if "stream_read_unroll4_gbps" in receipt and receipt["stream_read_unroll4_gbps"] is not None:
        vals.append(_strict_number(receipt["stream_read_unroll4_gbps"], "receipt.stream_read_unroll4_gbps"))
    if "empirical_dram_roof_gbps" in receipt and receipt["empirical_dram_roof_gbps"] is not None:
        vals.append(_strict_number(receipt["empirical_dram_roof_gbps"], "receipt.empirical_dram_roof_gbps"))
    roof = max(vals)
    require(roof > 0.0, f"empirical_dram_roof_gbps must be > 0, got {roof}")
    return roof


def classify_calibration_status(
    pct_empirical_roof: float | None,
    cold_pool_bytes: int | None = None,
    *,
    cold_threshold_bytes: int = COLD_DRAM_THRESHOLD_BYTES,
) -> str:
    """Classify physical DRAM roof calibration honesty relative to working-set residency."""
    if pct_empirical_roof is None:
        return "uncalibrated"
    pct = _strict_number(pct_empirical_roof, "pct_empirical_roof")
    if cold_pool_bytes is not None:
        cpb = _strict_int(cold_pool_bytes, "cold_pool_bytes")
        require(cpb >= 0, f"cold_pool_bytes must be >= 0, got {cpb}")
        if cpb >= cold_threshold_bytes and pct > ROOF_ANOMALY_PCT:
            return "roof_under_calibrated"
        if cpb < cold_threshold_bytes and pct > 100.0:
            return "cache_assisted_over_100"
        return "valid_dram_bound"
    if pct > 100.0:
        return "cache_assisted_over_100"
    return "valid_dram_bound"


def compute_physics_saturation(
    measured_gbs: float,
    stream_read_gbs: float,
    spec_gbs: float | None = None,
    ci95_low_gbs: float | None = None,
    *,
    cold_pool_bytes: int | None = None,
) -> dict[str, Any]:
    """
    Compute saturation relative to TRUE empirical DRAM read roof vs datasheet spec.

    Always reports pct_of_empirical_roof separately from pct_of_spec_bw so
    loose nominal spec numbers never masquerade as true silicon saturation.

    Roof verdict taxonomy:
      - > 100.5%              : anomaly_over_100 (investigate cache residency / accounting)
      - 99.9% <= x <= 100.5%  : goal_met (or floor_met if 99.0% <= ci95_low_pct < 99.9%,
                                or unresolved if ci95_low_pct < 99.0%)
      - 99.0% <= x < 99.9%    : floor_met (or unresolved if ci95_low_pct < 99.0%)
      - < 99.0%               : below_floor
    """
    m = _strict_number(measured_gbs, "measured_gbs")
    sr = _strict_number(stream_read_gbs, "stream_read_gbs")
    require(m > 0.0, f"measured_gbs must be > 0, got {m}")
    require(sr > 0.0, f"stream_read_gbs must be > 0, got {sr}")

    pct_empirical = 100.0 * (m / sr)
    require(math.isfinite(pct_empirical), f"Non-finite pct_of_empirical_roof computed from {m} / {sr}")
    headroom = sr - m
    require(math.isfinite(headroom), f"Non-finite headroom_to_empirical_gbs computed from {sr} - {m}")
    exceeds_empirical = m > sr

    ci95_low_pct: float | None = None
    if ci95_low_gbs is not None:
        lo_gbs = _strict_number(ci95_low_gbs, "ci95_low_gbs")
        require(lo_gbs > 0.0, f"ci95_low_gbs must be > 0, got {lo_gbs}")
        ci95_low_pct = 100.0 * (lo_gbs / sr)
        require(math.isfinite(ci95_low_pct), f"Non-finite ci95_low_pct computed from {lo_gbs} / {sr}")

    if pct_empirical > ROOF_ANOMALY_PCT:
        band = "anomaly_over_100"
    elif ci95_low_pct is not None:
        if ci95_low_pct >= ROOF_GOAL_PCT:
            band = "goal_met"
        elif ci95_low_pct >= ROOF_FLOOR_PCT:
            band = "floor_met"
        elif pct_empirical >= ROOF_FLOOR_PCT:
            band = "unresolved"
        else:
            band = "below_floor"
    elif pct_empirical >= ROOF_FLOOR_PCT:
        band = "unresolved"
    else:
        band = "below_floor"

    cal_status = classify_calibration_status(pct_empirical, cold_pool_bytes=cold_pool_bytes)
    if cal_status != "valid_dram_bound":
        band = "anomaly_over_100"

    out: dict[str, Any] = {
        "measured_gbs": m,
        "stream_read_gbs": sr,
        "empirical_dram_roof_gbps": sr,
        "pct_of_empirical_roof": pct_empirical,
        "pct_empirical_roof": pct_empirical,
        "ci95_low_pct": ci95_low_pct,
        "headroom_to_empirical_gbs": headroom,
        "exceeds_empirical_roof": exceeds_empirical,
        "saturation_band": band,
        "roof_verdict": band,
        "calibration_status": cal_status,
        "cold_pool_bytes": cold_pool_bytes,
        "floor_pct": ROOF_FLOOR_PCT,
        "goal_pct": ROOF_GOAL_PCT,
        "spec_gbs": None,
        "pct_of_spec_bw": None,
        "pct_spec_bw": None,
        "roof_to_spec_ratio_pct": None,
        "spec_vs_empirical_gap_pct": None,
    }
    if spec_gbs is not None:
        sp = _strict_number(spec_gbs, "spec_gbs")
        require(sp > 0.0, f"spec_gbs must be > 0, got {sp}")
        pct_spec = (100.0 * m) / sp
        roof_to_spec = (100.0 * sr) / sp
        spec_gap = pct_empirical - pct_spec
        require(math.isfinite(pct_spec), f"Non-finite pct_of_spec_bw computed from {m} / {sp}")
        require(math.isfinite(roof_to_spec), f"Non-finite roof_to_spec_ratio_pct computed from {sr} / {sp}")
        require(math.isfinite(spec_gap), f"Non-finite spec_vs_empirical_gap_pct computed from {pct_empirical} - {pct_spec}")
        out.update({
            "spec_gbs": sp,
            "pct_of_spec_bw": pct_spec,
            "pct_spec_bw": pct_spec,
            "roof_to_spec_ratio_pct": roof_to_spec,
            "spec_vs_empirical_gap_pct": spec_gap,
        })
    return out


def load_receipt_json(path: Path, max_receipt_age_hours=DEFAULT_MAX_RECEIPT_AGE_HOURS) -> dict[str, Any]:
    raw = Path(path).read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_constant=_reject_json_constant)
    if isinstance(parsed, dict) and parsed.get("backend") == "cuda":
        if __package__:
            from .bench_cuda_roof import validate_cuda_roof_receipt
        else:
            from bench_cuda_roof import validate_cuda_roof_receipt
        data = validate_cuda_roof_receipt(parsed)
        validate_generated_at(data, max_receipt_age_hours)
        return data
    return validate_silicon_roof_receipt(parsed, max_receipt_age_hours)


def is_adb_target(target: str | None) -> bool:
    return isinstance(target, str) and target.startswith("adb:")


def parse_adb_target(target: str) -> str | None:
    """Validate 'adb:<serial>' or 'adb:default' and return serial (None for default)."""
    require(isinstance(target, str) and target.startswith("adb:"), f"Expected adb:<serial> or adb:default, got {target!r}")
    require(
        not any(ord(ch) < 32 or ord(ch) == 127 for ch in target),
        f"ADB target contains disallowed control characters: {target!r}",
    )
    spec = target[4:]
    require(
        bool(spec) and not spec.startswith("-") and ".." not in spec and _ADB_SERIAL_RE.fullmatch(spec) is not None,
        f"Invalid ADB target serial {spec!r}; rejecting potential shell or option injection",
    )
    return None if spec == "default" else spec


def _adb_base_cmd(target: str) -> list[str]:
    serial = parse_adb_target(target)
    return ["adb"] if serial is None else ["adb", "-s", serial]


def _validate_adb_remote_dir(remote_dir: str) -> str:
    require(isinstance(remote_dir, str) and bool(remote_dir), "remote_dir must be a non-empty string")
    require(
        not any(ord(ch) < 32 or ord(ch) == 127 for ch in remote_dir),
        f"remote_dir contains disallowed control characters: {remote_dir!r}",
    )
    cleaned = remote_dir.rstrip("/")
    require(
        ".." not in cleaned
        and _ADB_SAFE_PATH_RE.fullmatch(cleaned) is not None
        and (cleaned == ADB_REMOTE_ROOT or cleaned.startswith(ADB_REMOTE_ROOT + "/")),
        f"remote_dir must reside under {ADB_REMOTE_ROOT}, got {remote_dir!r}",
    )
    return cleaned


def _resolve_android_probe_bin(probe_bin: Path | None) -> Path:
    if probe_bin is not None:
        cand = Path(probe_bin).resolve()
    else:
        env_bin = os.environ.get(ADB_LOCAL_PROBE_ENV, "").strip()
        if env_bin:
            require(
                not any(ord(ch) < 32 or ord(ch) == 127 for ch in env_bin),
                f"{ADB_LOCAL_PROBE_ENV} contains disallowed control characters",
            )
            cand = Path(env_bin).resolve()
        else:
            repo_root = Path(__file__).resolve().parents[2]
            cand = (repo_root / "mobile/android/build-arm64-v8a/bin/vk_roof_probe").resolve()
    require(
        cand.is_file(),
        f"Android arm64-v8a vk_roof_probe binary not found at {cand}; "
        f"build with mobile/android/build_android.sh or pass --probe-bin / set {ADB_LOCAL_PROBE_ENV}",
    )
    return cand


def _parse_adb_shell_rc(proc_rc: int, stdout: str) -> tuple[int, str, bool]:
    """Parse fail-closed __SANDRUNE_RC__=<int> sentinel from adb shell stdout."""
    matches = list(_ADB_RC_RE.finditer(stdout))
    clean_out = _ADB_RC_RE.sub("", stdout)
    if not matches:
        return (proc_rc if proc_rc != 0 else 1), clean_out, False
    remote_rc = int(matches[-1].group(1))
    if proc_rc == 0:
        return remote_rc, clean_out, True
    return (remote_rc if remote_rc != 0 else proc_rc), clean_out, True


def _adb_health_probe_cmd() -> str:
    return (
        "mt=0; ma=0; mf=0; ha=0; "
        "while IFS=' ' read -r k v _; do "
        "case \"$k\" in "
        "MemTotal:) case \"$v\" in ''|*[!0-9]*) ;; *) mt=$((v / 1024));; esac;; "
        "MemAvailable:) case \"$v\" in ''|*[!0-9]*) ;; *) ma=$((v / 1024)); ha=1;; esac;; "
        "MemFree:) case \"$v\" in ''|*[!0-9]*) ;; *) mf=$((v / 1024));; esac;; "
        "esac; "
        "done < /proc/meminfo; "
        "if [ \"$ha\" -eq 0 ]; then ma=$mf; fi; "
        "MAX_MC=-1; "
        "for tf in /sys/class/thermal/thermal_zone*/temp; do "
        "[ -r \"$tf\" ] || continue; "
        "v=$(head -n 1 \"$tf\" 2>/dev/null | tr -d ' \\t\\r\\n'); "
        "case \"$v\" in ''|'-'|*[!0-9-]*|?*-*) continue;; esac; "
        "if [ \"$v\" -gt 0 ] && [ \"$v\" -lt 150 ]; then v=$((v * 1000)); fi; "
        "if [ \"$v\" -ge 1000 ] && [ \"$v\" -le 150000 ] && [ \"$v\" -gt \"$MAX_MC\" ]; then MAX_MC=$v; fi; "
        "done; "
        "printf '%d,%d\\nTEMP_MC=%s\\n' \"$mt\" \"$ma\" \"$MAX_MC\""
    )


def check_adb_device_health(
    adb_target: str,
    *,
    min_avail_mib: int = 512,
    max_temp_c: float = 55.0,
) -> dict[str, Any]:
    """Check Android device /proc/meminfo MemAvailable and thermal_zone*/temp before benchmarking."""
    require(type(min_avail_mib) is int and min_avail_mib >= 128, f"min_avail_mib must be int >= 128, got {min_avail_mib!r}")
    max_tc = _strict_number(max_temp_c, "max_temp_c")
    require(30.0 <= max_tc <= 90.0, f"max_temp_c must be in [30.0, 90.0], got {max_tc}")

    adb = _adb_base_cmd(adb_target)
    res = subprocess.run([*adb, "shell", _adb_health_probe_cmd()], text=True, capture_output=True)
    require(res.returncode == 0, f"ADB health probe failed on {adb_target}: {res.stderr.strip() or res.stdout.strip()}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    require(len(lines) >= 2, f"Unexpected ADB health output on {adb_target}: {res.stdout!r}")

    m_mem = re.match(r"^(\d+),\s*(\d+)$", lines[0])
    require(m_mem is not None, f"Cannot parse Android /proc/meminfo output: {lines[0]!r}")
    mem_total_mib = int(m_mem.group(1))
    mem_avail_mib = int(m_mem.group(2))

    m_temp = re.match(r"^TEMP_MC=(-?\d+)$", lines[1])
    require(m_temp is not None, f"Cannot parse Android thermal telemetry output: {lines[1]!r}")
    raw_mc = int(m_temp.group(1))
    measured_temp_c: float | None = (raw_mc / 1000.0) if raw_mc >= 0 else None

    require(
        mem_avail_mib >= min_avail_mib,
        f"Android MemAvailable {mem_avail_mib} MiB < {min_avail_mib} MiB floor (total={mem_total_mib} MiB)",
    )
    if measured_temp_c is not None:
        require(
            measured_temp_c <= max_tc,
            f"Android thermal guard triggered on {adb_target}: {measured_temp_c:.1f} C > {max_tc:.1f} C ceiling",
        )
    return {
        "adb_target": adb_target,
        "mem_total_mib": mem_total_mib,
        "mem_available_mib": mem_avail_mib,
        "max_temp_c": measured_temp_c,
    }


def run_probe_adb(
    adb_target: str,
    *,
    device: int = 0,
    size_mib: int = UNKNOWN_GPU_COLD_POOL_MIB,
    reps: int = 11,
    warmup: int = 3,
    iters: int = 3,
    probe_bin: Path | None = None,
    spv_dir: Path | None = None,
    spec_gbs: float | None = None,
    measured_gbs: float | None = None,
    validate_spirv: bool = False,
    min_avail_mib: int = 512,
    max_temp_c: float = 55.0,
    remote_dir: str = ADB_ROOF_DIR,
    cold_pool_bytes: int | None = None,
) -> dict[str, Any]:
    """Push Android vk_roof_probe + SPIR-V shaders via adb, execute with thermal/mem guards, and pull JSON receipt."""
    require(type(device) is int and device >= 0, f"device must be non-negative int, got {device!r}")
    require(type(size_mib) is int and 4 <= size_mib <= 2048, f"size_mib must be int in [4, 2048], got {size_mib!r}")
    require(type(reps) is int and 3 <= reps <= 200, f"reps must be int in [3, 200], got {reps!r}")
    require(type(warmup) is int and 0 <= warmup <= 50, f"warmup must be int in [0, 50], got {warmup!r}")
    require(type(iters) is int and 1 <= iters <= 64, f"iters must be int in [1, 64], got {iters!r}")
    if spec_gbs is not None:
        require(_strict_number(spec_gbs, "spec_gbs") > 0.0, f"spec_gbs must be > 0, got {spec_gbs!r}")
    if measured_gbs is not None:
        require(_strict_number(measured_gbs, "measured_gbs") > 0.0, f"measured_gbs must be > 0, got {measured_gbs!r}")

    adb = _adb_base_cmd(adb_target)
    rem_base = _validate_adb_remote_dir(remote_dir)
    rem_spv_dir = _validate_adb_remote_dir(f"{rem_base}/spv")
    rem_bin = f"{rem_base}/vk_roof_probe"
    run_id = uuid.uuid4().hex[:12]
    rem_json = f"{rem_base}/receipt_{run_id}.json"

    resolved_bin = _resolve_android_probe_bin(probe_bin)
    check_adb_device_health(adb_target, min_avail_mib=min_avail_mib, max_temp_c=max_temp_c)

    with tempfile.TemporaryDirectory(prefix="sandrune_roof_adb_") as tmp:
        tmp_path = Path(tmp)
        if spv_dir is not None:
            resolved_spv = Path(spv_dir).resolve()
            for name in SHADER_NAMES:
                require((resolved_spv / f"{name}.spv").is_file(), f"Missing SPV {name}.spv in {resolved_spv}")
        else:
            resolved_spv = tmp_path / "spv"
            compile_shaders(resolved_spv, validate_spirv=validate_spirv)

        mkdir_res = subprocess.run(
            [*adb, "shell", f"mkdir -p {shlex.quote(rem_base)} {shlex.quote(rem_spv_dir)}"],
            text=True,
            capture_output=True,
        )
        require(mkdir_res.returncode == 0, f"adb mkdir failed: {mkdir_res.stderr.strip() or mkdir_res.stdout.strip()}")

        push_bin = subprocess.run([*adb, "push", str(resolved_bin), rem_bin], text=True, capture_output=True)
        require(push_bin.returncode == 0, f"adb push vk_roof_probe failed: {push_bin.stderr.strip() or push_bin.stdout.strip()}")

        chmod_res = subprocess.run(
            [*adb, "shell", f"chmod 755 {shlex.quote(rem_bin)}"],
            text=True,
            capture_output=True,
        )
        require(chmod_res.returncode == 0, f"adb chmod failed: {chmod_res.stderr.strip() or chmod_res.stdout.strip()}")

        for name in SHADER_NAMES:
            local_spv = resolved_spv / f"{name}.spv"
            rem_spv = f"{rem_spv_dir}/{name}.spv"
            push_spv = subprocess.run([*adb, "push", str(local_spv), rem_spv], text=True, capture_output=True)
            require(push_spv.returncode == 0, f"adb push {name}.spv failed: {push_spv.stderr.strip() or push_spv.stdout.strip()}")

        probe_argv = [
            rem_bin,
            "--device", str(device),
            "--spv-dir", rem_spv_dir,
            "--size-mib", str(size_mib),
            "--reps", str(reps),
            "--warmup", str(warmup),
            "--iters", str(iters),
        ]
        q_json = shlex.quote(rem_json)
        shell_cmd = (
            "( "
            + " ".join(shlex.quote(a) for a in probe_argv)
            + f" > {q_json}"
            + " ); __sr_rc=$?; printf '\\n__SANDRUNE_RC__=%d\\n' \"$__sr_rc\"; exit \"$__sr_rc\""
        )
        try:
            run_res = subprocess.run([*adb, "shell", shell_cmd], text=True, capture_output=True)
            eff_rc, clean_out, sentinel_ok = _parse_adb_shell_rc(run_res.returncode, run_res.stdout)
            require(
                sentinel_ok or run_res.returncode != 0,
                f"Missing __SANDRUNE_RC__ sentinel in Android vk_roof_probe output: "
                f"{run_res.stderr.strip() or clean_out.strip()}",
            )
            require(
                eff_rc == 0,
                f"Android vk_roof_probe failed (rc={eff_rc}): {run_res.stderr.strip() or clean_out.strip()}",
            )

            local_json = tmp_path / f"receipt_{run_id}.json"
            pull_res = subprocess.run([*adb, "pull", rem_json, str(local_json)], text=True, capture_output=True)
            require(
                pull_res.returncode == 0 and local_json.is_file(),
                f"adb pull receipt failed: {pull_res.stderr.strip() or pull_res.stdout.strip()}",
            )
            parsed = json.loads(local_json.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            receipt = validate_silicon_roof_receipt(parsed)
        finally:
            try:
                subprocess.run([*adb, "shell", f"rm -f {q_json}"], text=True, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                pass

    if spec_gbs is not None or measured_gbs is not None:
        emp_roof = get_empirical_dram_roof_gbps(receipt)
        target_gbs = (
            measured_gbs
            if measured_gbs is not None
            else receipt["strided_modes"]["sb8_144b"]["effective_gbs"]
        )
        eff_cold_bytes = (
            cold_pool_bytes
            if cold_pool_bytes is not None
            else (None if measured_gbs is not None else int(receipt["config"]["size_bytes"]))
        )
        receipt["calibration"] = {
            "empirical_roof_vs_spec": compute_physics_saturation(
                emp_roof, emp_roof, spec_gbs, cold_pool_bytes=int(receipt["config"]["size_bytes"])
            ),
            "target_workload": compute_physics_saturation(
                target_gbs, emp_roof, spec_gbs, cold_pool_bytes=eff_cold_bytes
            ),
            "target_label": "measured_gbs" if measured_gbs is not None else "strided_sb8_144b",
        }
    return receipt


def run_probe(
    *,
    device: int = 0,
    size_mib: int = UNKNOWN_GPU_COLD_POOL_MIB,
    reps: int = 11,
    warmup: int = 3,
    iters: int = 3,
    probe_bin: Path | None = None,
    probe_src: Path | None = None,
    spv_dir: Path | None = None,
    spec_gbs: float | None = None,
    measured_gbs: float | None = None,
    validate_spirv: bool = False,
    adb_target: str | None = None,
    min_avail_mib: int = 512,
    max_temp_c: float = 55.0,
    cold_pool_bytes: int | None = None,
) -> dict[str, Any]:
    if adb_target is not None:
        return run_probe_adb(
            adb_target,
            device=device,
            size_mib=size_mib,
            reps=reps,
            warmup=warmup,
            iters=iters,
            probe_bin=probe_bin,
            spv_dir=spv_dir,
            spec_gbs=spec_gbs,
            measured_gbs=measured_gbs,
            validate_spirv=validate_spirv,
            min_avail_mib=min_avail_mib,
            max_temp_c=max_temp_c,
            cold_pool_bytes=cold_pool_bytes,
        )
    require(type(device) is int and device >= 0, f"device must be non-negative int, got {device!r}")
    require(type(size_mib) is int and 4 <= size_mib <= 2048, f"size_mib must be int in [4, 2048], got {size_mib!r}")
    require(type(reps) is int and 3 <= reps <= 200, f"reps must be int in [3, 200], got {reps!r}")
    require(type(warmup) is int and 0 <= warmup <= 50, f"warmup must be int in [0, 50], got {warmup!r}")
    require(type(iters) is int and 1 <= iters <= 64, f"iters must be int in [1, 64], got {iters!r}")
    if spec_gbs is not None:
        require(_strict_number(spec_gbs, "spec_gbs") > 0.0, f"spec_gbs must be > 0, got {spec_gbs!r}")
    if measured_gbs is not None:
        require(_strict_number(measured_gbs, "measured_gbs") > 0.0, f"measured_gbs must be > 0, got {measured_gbs!r}")
    default_src = Path(__file__).resolve().parent / "vk_roof_probe.cpp"
    src_path = Path(probe_src).resolve() if probe_src is not None else default_src

    with tempfile.TemporaryDirectory(prefix="sandrune_roof_") as tmp:
        tmp_path = Path(tmp)
        if spv_dir is not None:
            resolved_spv = Path(spv_dir).resolve()
            for name in SHADER_NAMES:
                require((resolved_spv / f"{name}.spv").is_file(), f"Missing SPV {name}.spv in {resolved_spv}")
        else:
            resolved_spv = tmp_path / "spv"
            compile_shaders(resolved_spv, validate_spirv=validate_spirv)

        if probe_bin is not None:
            resolved_bin = Path(probe_bin).resolve()
            require(resolved_bin.is_file(), f"Probe binary not found: {resolved_bin}")
        else:
            resolved_bin = compile_probe_binary(src_path, tmp_path / "vk_roof_probe")

        cmd = [
            str(resolved_bin),
            "--device", str(device),
            "--spv-dir", str(resolved_spv),
            "--size-mib", str(size_mib),
            "--reps", str(reps),
            "--warmup", str(warmup),
            "--iters", str(iters),
        ]
        res = subprocess.run(cmd, text=True, capture_output=True)
        require(
            res.returncode == 0,
            f"vk_roof_probe failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}",
        )
        parsed = json.loads(res.stdout, parse_constant=_reject_json_constant)
        receipt = validate_silicon_roof_receipt(parsed)

    if spec_gbs is not None or measured_gbs is not None:
        emp_roof = get_empirical_dram_roof_gbps(receipt)
        target_gbs = (
            measured_gbs
            if measured_gbs is not None
            else receipt["strided_modes"]["sb8_144b"]["effective_gbs"]
        )
        eff_cold_bytes = (
            cold_pool_bytes
            if cold_pool_bytes is not None
            else (None if measured_gbs is not None else int(receipt["config"]["size_bytes"]))
        )
        receipt["calibration"] = {
            "empirical_roof_vs_spec": compute_physics_saturation(
                emp_roof, emp_roof, spec_gbs, cold_pool_bytes=int(receipt["config"]["size_bytes"])
            ),
            "target_workload": compute_physics_saturation(
                target_gbs, emp_roof, spec_gbs, cold_pool_bytes=eff_cold_bytes
            ),
            "target_label": "measured_gbs" if measured_gbs is not None else "strided_sb8_144b",
        }
    return receipt


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Portable Vulkan true-silicon memory roof probe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    spv_p = sub.add_parser("emit-spv", help="Compile standalone GLSL probe shaders to SPIR-V")
    spv_p.add_argument("--out-dir", type=Path, required=True)
    spv_p.add_argument("--validate", action="store_true", help="Run spirv-val --target-env vulkan1.1")

    run_p = sub.add_parser("run", help="Run Vulkan silicon memory roof probe and emit JSON receipt")
    run_p.add_argument("--device", type=int, default=0)
    run_p.add_argument("--backend", choices=("vulkan", "metal", "cuda", "cpu"), default="vulkan")
    run_p.add_argument("--size-mib", "--cold-pool-mib", type=int, default=None)
    run_p.add_argument("--max-vram-mib", type=int, default=128, help="CUDA allocation cap")
    run_p.add_argument("--reps", type=int, default=11)
    run_p.add_argument("--warmup", type=int, default=3)
    run_p.add_argument("--iters", type=int, default=3)
    run_p.add_argument("--probe-bin", type=Path, default=None)
    run_p.add_argument("--probe-src", type=Path, default=None)
    run_p.add_argument("--spv-dir", type=Path, default=None)
    run_p.add_argument("--spec-gbs", type=float, default=None)
    run_p.add_argument("--measured-gbs", type=float, default=None)
    run_p.add_argument("--cold-pool-bytes", type=int, default=None)
    run_p.add_argument("--validate-spirv", action="store_true")
    run_p.add_argument("--adb-target", type=str, default=None, help="Android adb target (adb:default or adb:<serial>)")
    run_p.add_argument("--min-avail-mib", type=int, default=512, help="Android /proc/meminfo MemAvailable floor (MiB)")
    run_p.add_argument("--max-temp-c", type=float, default=55.0, help="Android thermal_zone max temperature ceiling (C)")
    run_p.add_argument("--out", "--json-out", type=Path, default=None)

    cal_p = sub.add_parser("calibrate", help="Calibrate measured GB/s against a silicon roof receipt")
    cal_p.add_argument("--max-receipt-age-hours", type=float, default=DEFAULT_MAX_RECEIPT_AGE_HOURS)
    cal_p.add_argument("--backend", choices=("vulkan", "metal", "cuda"))
    source = cal_p.add_mutually_exclusive_group(required=True)
    source.add_argument("--receipt", type=Path)
    source.add_argument("--roof-receipt", type=Path)
    cal_p.add_argument("--measured-gbs", type=float, required=True)
    cal_p.add_argument("--spec-gbs", type=float, default=None)
    cal_p.add_argument("--cold-pool-bytes", type=int, default=None)

    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "emit-spv":
        paths = compile_shaders(args.out_dir, validate_spirv=args.validate)
        manifest = {k: {"path": str(v), "sha256": _sha256_file(v)} for k, v in paths.items()}
        print(canonical_json_dumps({"out_dir": str(args.out_dir), "shaders": manifest}, indent=2))
        return 0
    if args.cmd == "run":
        if args.backend == "cuda":
            require(not args.adb_target and not args.spv_dir and not args.probe_src, "incompatible Vulkan flags")
            if __package__:
                from .bench_cuda_roof import run_probe as run_cuda
            else:
                from bench_cuda_roof import run_probe as run_cuda
            receipt = run_cuda(device=args.device, size_mib=args.size_mib, max_vram_mib=args.max_vram_mib,
                               iters=args.iters, reps=args.reps, probe_bin=args.probe_bin)
        elif args.backend == "cpu":
            require(not args.adb_target and not args.spv_dir and not args.probe_src and not args.probe_bin,
                    "incompatible GPU flags")
            if not __package__:
                sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from tools.sandrune.evolve.baremetal_cpu_eval import measure_cpu_stream_roof
            receipt = measure_cpu_stream_roof(size_mib=64 if args.size_mib is None else args.size_mib, rounds=args.reps)
        elif args.backend == "metal":
            require(not args.adb_target and not args.spv_dir and not args.probe_src, "incompatible Vulkan flags")
            if __package__:
                from .bench_metal_roof import run_probe as run_metal
            else:
                from bench_metal_roof import run_probe as run_metal
            receipt = run_metal(device=args.device, cold_pool_mib=128 if args.size_mib is None else args.size_mib,
                                iters=args.iters, reps=args.reps, probe_bin=args.probe_bin)
        else:
            receipt = run_probe(
                device=args.device,
                size_mib=UNKNOWN_GPU_COLD_POOL_MIB if args.size_mib is None else args.size_mib,
                reps=args.reps,
                warmup=args.warmup,
                iters=args.iters,
                probe_bin=args.probe_bin,
                probe_src=args.probe_src,
                spv_dir=args.spv_dir,
                spec_gbs=args.spec_gbs,
                measured_gbs=args.measured_gbs,
                validate_spirv=args.validate_spirv,
                adb_target=args.adb_target,
                min_avail_mib=args.min_avail_mib,
                max_temp_c=args.max_temp_c,
                cold_pool_bytes=args.cold_pool_bytes,
            )
        text = canonical_json_dumps(receipt, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="ascii")
        print(text)
        return 0
    if args.cmd == "calibrate":
        if args.backend or args.roof_receipt:
            receipt = load_independent_roof(args.roof_receipt or args.receipt, args.backend or "vulkan", args.max_receipt_age_hours)
        else:
            receipt = load_receipt_json(args.receipt, args.max_receipt_age_hours)
        emp_roof = get_empirical_dram_roof_gbps(receipt)
        cal = compute_physics_saturation(
            args.measured_gbs,
            emp_roof,
            args.spec_gbs,
            cold_pool_bytes=args.cold_pool_bytes,
        )
        cal["ceiling_proven"] = False
        if cal["roof_verdict"] == "unresolved":
            cal["calibration_status"] = "uncalibrated_insufficient_samples"
        cal["saturation_band"] = cal["roof_verdict"]
        print(canonical_json_dumps(cal, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
