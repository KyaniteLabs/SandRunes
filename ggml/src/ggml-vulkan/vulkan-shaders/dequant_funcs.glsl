#if !defined(DATA_A_F32) && !defined(DATA_A_F16)
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#endif

#include "types.glsl"

#if defined(DATA_A_F32)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return data_a[a_offset + ib];
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(data_a[a_offset + ib], data_a[a_offset + ib + 1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a[a_offset + ib    ], data_a[a_offset + ib + 1],
                data_a[a_offset + ib + 2], data_a[a_offset + ib + 3]);
}
vec4 dequantize4_2aligned(uint ib, uint iqs, uint a_offset) {
    const vec2 a = data_a_packed64[(a_offset + ib)/2];
    const vec2 b = data_a_packed64[(a_offset + ib)/2 + 1];
    return vec4(a, b);
}

#endif

#if defined(DATA_A_F16)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return data_a[a_offset + ib];
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(data_a[a_offset + ib], data_a[a_offset + ib + 1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a[a_offset + ib    ], data_a[a_offset + ib + 1],
                data_a[a_offset + ib + 2], data_a[a_offset + ib + 3]);
}
vec4 dequantize4_2aligned(uint ib, uint iqs, uint a_offset) {
    const vec2 a = data_a_packed32[(a_offset + ib)/2];
    const vec2 b = data_a_packed32[(a_offset + ib)/2 + 1];
    return vec4(a, b);
}
#endif

#if defined(DATA_A_BF16)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return bf16_to_fp32(data_a[a_offset + ib]);
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(bf16_to_fp32(data_a[a_offset + ib]), bf16_to_fp32(data_a[a_offset + ib + 1]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(bf16_to_fp32(data_a[a_offset + ib    ]), bf16_to_fp32(data_a[a_offset + ib + 1]),
                bf16_to_fp32(data_a[a_offset + ib + 2]), bf16_to_fp32(data_a[a_offset + ib + 3]));
}
vec4 dequantize4_2aligned(uint ib, uint iqs, uint a_offset) {
    const uint a = data_a_packed32[(a_offset + ib)/2];
    const uint b = data_a_packed32[(a_offset + ib)/2 + 1];
    return vec4(uintBitsToFloat((a & 0x0000ffff) << 16),
                uintBitsToFloat( a & 0xffff0000),
                uintBitsToFloat((b & 0x0000ffff) << 16),
                uintBitsToFloat( b & 0xffff0000));
}
#endif

#if defined(DATA_A_Q4_0)
#if defined(Q4_0_SB8)
struct block_q4_0_sb8_bytes {
    uint8_t   qs[128];
    float16_t d[8];
};
layout (binding = 0) readonly buffer ASb8Q4Bytes { block_q4_0_sb8_bytes data_a_q4_sb8_b[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 3u;
    const uint bi  = idx & 7u;
    const uint vui = uint(data_a_q4_sb8_b[sb].qs[bi * 16u + iqs]);
    return (vec2(vui & 0xFu, vui >> 4u) - 8.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 3u;
    const uint bi  = idx & 7u;
    const uint off = bi * 16u + iqs;
    const uint vui = uint(data_a_q4_sb8_b[sb].qs[off]) | (uint(data_a_q4_sb8_b[sb].qs[off + 1u]) << 8u);
    return (vec4(vui & 0xFu, (vui >> 4u) & 0xFu, (vui >> 8u) & 0xFu, vui >> 12u) - 8.0f);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return (vec2(vui & 0xF, vui >> 4) - 8.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return (vec4(vui & 0xF, (vui >> 4) & 0xF, (vui >> 8) & 0xF, vui >> 12) - 8.0f);
}
#endif
#endif

#if defined(DATA_A_Q4_1)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return vec2(vui & 0xF, vui >> 4);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return vec4(vui & 0xF, (vui >> 4) & 0xF, (vui >> 8) & 0xF, vui >> 12);
}
#endif

#if defined(DATA_A_Q5_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = uint(data_a[a_offset + ib].qh[1]) << 16 | data_a[a_offset + ib].qh[0];
    const ivec2 qh = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return (vec2((vui & 0xF) | qh.x, (vui >> 4) | qh.y) - 16.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = uint(data_a_packed16[a_offset + ib].qh[1]) << 16 | data_a_packed16[a_offset + ib].qh[0];
    const ivec2 qh0 = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const ivec2 qh1 = ivec2(((uint_qh >> (iqs + 1)) << 4) & 0x10, (uint_qh >> (iqs + 13)) & 0x10);
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return (vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y) - 16.0f);
}
#endif

#if defined(DATA_A_Q5_1)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = data_a[a_offset + ib].qh;
    const ivec2 qh = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return vec2((vui & 0xF) | qh.x, (vui >> 4) | qh.y);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = data_a_packed16[a_offset + ib].qh;
    const ivec2 qh0 = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const ivec2 qh1 = ivec2(((uint_qh >> (iqs + 1)) << 4) & 0x10, (uint_qh >> (iqs + 13)) & 0x10);
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y);
}
#endif

#if defined(DATA_A_Q8_0)
#if defined(Q8_0_SB8)
struct block_q8_0_sb8_bytes {
    int8_t    qs[256];
    float16_t d[8];
};
layout (binding = 0) readonly buffer ASb8Q8Bytes { block_q8_0_sb8_bytes data_a_q8_sb8_b[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 3u;
    const uint bi  = idx & 7u;
    const uint off = bi * 32u + iqs;
    return vec2(int(data_a_q8_sb8_b[sb].qs[off]), int(data_a_q8_sb8_b[sb].qs[off + 1u]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 3u;
    const uint bi  = idx & 7u;
    const uint off = bi * 32u + iqs;
    return vec4(
        int(data_a_q8_sb8_b[sb].qs[off     ]),
        int(data_a_q8_sb8_b[sb].qs[off + 1u]),
        int(data_a_q8_sb8_b[sb].qs[off + 2u]),
        int(data_a_q8_sb8_b[sb].qs[off + 3u]));
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(int(data_a[a_offset + ib].qs[iqs]), int(data_a[a_offset + ib].qs[iqs + 1]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const i8vec2 v0 = unpack8(int32_t(data_a_packed16[a_offset + ib].qs[iqs/2])).xy; // vec4 used due to #12147
    const i8vec2 v1 = unpack8(int32_t(data_a_packed16[a_offset + ib].qs[iqs/2 + 1])).xy;
    return vec4(v0.x, v0.y, v1.x, v1.y);
}
#endif
#endif

#if defined(DATA_A_Q1_0)
#if defined(Q1_0_SB8)
struct block_q1_0_sb8_bytes {
    uint8_t   qs[128];
    float16_t d[8];
};
layout (binding = 0) readonly buffer ASb8Bytes { block_q1_0_sb8_bytes data_a_sb8_b[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx  = a_offset + ib;
    const uint sb   = idx >> 3u;
    const uint bi   = idx & 7u;
    const uint bits = uint(data_a_sb8_b[sb].qs[bi * 16u + (iqs / 8u)]) >> (iqs % 8u);
    return vec2(
        (bits & 1u) != 0u ? 1.0f : -1.0f,
        (bits & 2u) != 0u ? 1.0f : -1.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx  = a_offset + ib;
    const uint sb   = idx >> 3u;
    const uint bi   = idx & 7u;
    const uint bits = uint(data_a_sb8_b[sb].qs[bi * 16u + (iqs / 8u)]) >> (iqs % 8u);
    return vec4(
        (bits & 1u) != 0u ? 1.0f : -1.0f,
        (bits & 2u) != 0u ? 1.0f : -1.0f,
        (bits & 4u) != 0u ? 1.0f : -1.0f,
        (bits & 8u) != 0u ? 1.0f : -1.0f);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a_packed16[a_offset + ib].qs[iqs / 16u]) >> (iqs % 16u);
    return vec2(
        (bits & 1u) != 0u ? 1.0f : -1.0f,
        (bits & 2u) != 0u ? 1.0f : -1.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a_packed16[a_offset + ib].qs[iqs / 16u]) >> (iqs % 16u);
    return vec4(
        (bits & 1u) != 0u ? 1.0f : -1.0f,
        (bits & 2u) != 0u ? 1.0f : -1.0f,
        (bits & 4u) != 0u ? 1.0f : -1.0f,
        (bits & 8u) != 0u ? 1.0f : -1.0f);
}
#endif
#endif

#if defined(DATA_A_Q2_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs / 4u]) >> (2u * (iqs % 4u));
    return vec2(bits & 3u, (bits >> 2u) & 3u) - 1.0f;
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs / 4u]);
    return vec4(bits & 3u, (bits >> 2u) & 3u, (bits >> 4u) & 3u, bits >> 6u) - 1.0f;
}
#endif

#if defined(DATA_A_SPH3_KV)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint bits_lo = uint(data_a[a_offset + ib].qs[iqs >> 2u]) >> (2u * (iqs & 3u));
    const uint bits_hi = uint(data_a[a_offset + ib].qh[iqs >> 3u]) >> (iqs & 7u);
    const uint q0 = (bits_lo & 3u) | ((bits_hi & 1u) << 2u);
    const uint q1 = ((bits_lo >> 2u) & 3u) | ((bits_hi & 2u) << 1u);
    return vec2(kvalues_sph3[q0], kvalues_sph3[q1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint bits_lo = uint(data_a[a_offset + ib].qs[iqs >> 2u]);
    const uint bits_hi = uint(data_a[a_offset + ib].qh[iqs >> 3u]) >> (iqs & 4u);
    const uint q0 = (bits_lo & 3u) | ((bits_hi & 1u) << 2u);
    const uint q1 = ((bits_lo >> 2u) & 3u) | ((bits_hi & 2u) << 1u);
    const uint q2 = ((bits_lo >> 4u) & 3u) | (bits_hi & 4u);
    const uint q3 = ((bits_lo >> 6u) & 3u) | ((bits_hi & 8u) >> 1u);
    return vec4(kvalues_sph3[q0], kvalues_sph3[q1], kvalues_sph3[q2], kvalues_sph3[q3]);
}
#endif

#if defined(DATA_A_SPH2_KV)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs >> 2u]) >> (2u * (iqs & 3u));
    return vec2(kvalues_sph2[bits & 3u], kvalues_sph2[(bits >> 2u) & 3u]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs >> 2u]);
    return vec4(
        kvalues_sph2[bits & 3u],
        kvalues_sph2[(bits >> 2u) & 3u],
        kvalues_sph2[(bits >> 4u) & 3u],
        kvalues_sph2[bits >> 6u]);
}
#endif

#if defined(DATA_A_SPH3_PAIR64)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint p = iqs >> 1u;
    const uint lo = (uint(data_a[a_offset + ib].qs[p >> 1u]) >> (4u * (p & 1u))) & 15u;
    const uint hi = (uint(data_a[a_offset + ib].qh[p >> 2u]) >> (2u * (p & 3u))) & 3u;
    return unpackHalf2x16(KVALUES_SPH3_PAIR64_PACKED[lo | (hi << 4u)]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint lo = uint(data_a[a_offset + ib].qs[iqs >> 2u]);
    const uint hi = (uint(data_a[a_offset + ib].qh[iqs >> 3u]) >> (iqs & 4u)) & 15u;
    const uint i0 = (lo & 15u) | ((hi & 3u) << 4u);
    const uint i1 = (lo >> 4u) | ((hi >> 2u) << 4u);
    return vec4(unpackHalf2x16(KVALUES_SPH3_PAIR64_PACKED[i0]),
                unpackHalf2x16(KVALUES_SPH3_PAIR64_PACKED[i1]));
}
#endif

#if defined(DATA_A_SPH2_PAIR16)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint p = iqs >> 1u;
    const uint q = (uint(data_a[a_offset + ib].qs[p >> 1u]) >> (4u * (p & 1u))) & 15u;
    return unpackHalf2x16(KVALUES_SPH2_PAIR16_PACKED[q]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint lo = uint(data_a[a_offset + ib].qs[iqs >> 2u]);
    return vec4(unpackHalf2x16(KVALUES_SPH2_PAIR16_PACKED[lo & 15u]),
                unpackHalf2x16(KVALUES_SPH2_PAIR16_PACKED[lo >> 4u]));
}
#endif

#if defined(DATA_A_IQ1_S)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint ib8 = iqs / 8u;
    const int i8 = int(iqs % 8u);
    const uint qh = uint(data_a_packed16[a_offset + ib].qh[ib32]);
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu;
    const float dl = float(2u * bitfieldExtract(qh, 12, 3) + 1u);
    const float delta = ((qh & 0x8000u) != 0u) ? -IQ1S_DELTA : IQ1S_DELTA;
    const uint idxhi = bitfieldExtract(qh, 3 * int(ib8 & 3u), 3);
    const int16_t grid = int16_t(iq1s_grid[qs | (idxhi << 8u)]);
    // Signed bitfield extract.
    const ivec2 gvec = ivec2(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2)
    );
    return dl * (vec2(gvec) + delta);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint ib8 = iqs / 8u;
    const int i8 = int(iqs % 8u);
    const uint qh = uint(data_a_packed16[a_offset + ib].qh[ib32]);
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu;
    const float dl = float(2u * bitfieldExtract(qh, 12, 3) + 1u);
    const float delta = ((qh & 0x8000u) != 0u) ? -IQ1S_DELTA : IQ1S_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | (bitfieldExtract(qh, 3 * int(ib8 & 3u), 3) << 8u)]);
    // Signed bitfield extract.
    const ivec4 gvec = ivec4(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2),
      bitfieldExtract(grid, 2 * (i8 + 2), 2),
      bitfieldExtract(grid, 2 * (i8 + 3), 2)
    );
    return dl * (vec4(gvec) + delta);
}
#endif

#if defined(DATA_A_IQ1_M)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib8 = iqs / 8u;
    const uint ib16 = iqs / 16u;
    const int i8 = int(iqs % 8u);
    const uint sc_idx = iqs / 64u;
    const uint sc_w = data_a_packed32[a_offset + ib].scales[sc_idx >> 1u];
    const uint sc = ((sc_idx & 1u) != 0u) ? (sc_w >> 16u) : (sc_w & 0xFFFFu);
    const uint qs = (data_a_packed32[a_offset + ib].qs[ib8 >> 2u] >> (8u * (ib8 & 3u))) & 0xFFu;
    const uint qh = (data_a_packed32[a_offset + ib].qh[ib8 >> 3u] >> (4u * (ib8 & 7u))) & 0xFu;
    const float dl = float(2u * bitfieldExtract(sc, 3 * int(ib16 & 3u), 3) + 1u);
    const float delta = ((qh & 8u) != 0u) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7u) << 8u)]);
    // Signed bitfield extract.
    const ivec2 gvec = ivec2(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2)
    );
    return dl * (vec2(gvec) + delta);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib8 = iqs / 8u;
    const uint ib16 = iqs / 16u;
    const int i8 = int(iqs % 8u);
    const uint sc_idx = iqs / 64u;
    const uint sc_w = data_a_packed32[a_offset + ib].scales[sc_idx >> 1u];
    const uint sc = ((sc_idx & 1u) != 0u) ? (sc_w >> 16u) : (sc_w & 0xFFFFu);
    const uint qs = (data_a_packed32[a_offset + ib].qs[ib8 >> 2u] >> (8u * (ib8 & 3u))) & 0xFFu;
    const uint qh = (data_a_packed32[a_offset + ib].qh[ib8 >> 3u] >> (4u * (ib8 & 7u))) & 0xFu;
    const float dl = float(2u * bitfieldExtract(sc, 3 * int(ib16 & 3u), 3) + 1u);
    const float delta = ((qh & 8u) != 0u) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7u) << 8u)]);
    // Signed bitfield extract.
    const ivec4 gvec = ivec4(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2),
      bitfieldExtract(grid, 2 * (i8 + 2), 2),
      bitfieldExtract(grid, 2 * (i8 + 3), 2)
    );
    return dl * (vec4(gvec) + delta);
}
#endif

#if defined(DATA_A_IQ2_XXS)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint ib8 = (iqs / 8u) % 4u;
    const uint q_idx = 8u * ib32 + ib8;
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[q_idx >> 1u]) >> (8u * (q_idx & 1u))) & 0xFFu;
    // Scales are stored as packed 7+7+7+7+4 bits (4 sign tuples and 1 int4 scale)
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[4 * ib32 + 2],
        data_a_packed16[a_offset + ib].qs[4 * ib32 + 3]));
    const float db = 0.25 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xxs_grid[qs][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint ib8 = (iqs / 8u) % 4u;
    const uint q_idx = 8u * ib32 + ib8;
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[q_idx >> 1u]) >> (8u * (q_idx & 1u))) & 0xFFu;
    // Scales are stored as packed 7+7+7+7+4 bits (4 sign tuples and 1 int4 scale)
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[4 * ib32 + 2],
        data_a_packed16[a_offset + ib].qs[4 * ib32 + 3]));
    const float db = 0.25 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xxs_grid[qs][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ2_XS)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint scale = (uint(data_a_packed16[a_offset + ib].scales[ib32 >> 1u]) >> (8u * (ib32 & 1u) + 4u * ((iqs / 16u) & 1u))) & 0xFu;
    const uint qs = uint(data_a_packed16[a_offset + ib].qs[iqs / 8u]);
    const float db = 0.25 * (0.5 + scale);
    const uint sign7 = qs >> 9;
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xs_grid[qs & 511][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint scale = (uint(data_a_packed16[a_offset + ib].scales[ib32 >> 1u]) >> (8u * (ib32 & 1u) + 4u * ((iqs / 16u) & 1u))) & 0xFu;
    const uint qs = uint(data_a_packed16[a_offset + ib].qs[iqs / 8u]);
    const float db = 0.25 * (0.5 + scale);
    const uint sign7 = qs >> 9;
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xs_grid[qs & 511][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ2_S)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint ib8 = iqs / 8u;

    const uint scale = (uint(data_a_packed16[a_offset + ib].scales[ib32 >> 1u]) >> (8u * (ib32 & 1u) + 4u * ((iqs / 16u) & 1u))) & 0xFu;
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu;
    const uint qh = (uint(data_a_packed16[a_offset + ib].qh[ib32 >> 1u]) >> (8u * (ib32 & 1u))) & 0xFFu;
    const uint qhshift = 2u * (ib8 % 4u);
    const uint sign = ((uint(data_a_packed16[a_offset + ib].qs[16u + (ib8 >> 1u)]) >> (8u * (ib8 & 1u))) & 0xFFu) >> (iqs % 8u);

    const float db = 0.25 * (0.5 + scale);
    const u8vec4 grid = unpack8(iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)][(iqs % 8) / 4]);
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid[iqs % 4] * (sign0 ? -1.0 : 1.0),
        grid[(iqs % 4) + 1] * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint ib8 = iqs / 8u;

    const uint scale = (uint(data_a_packed16[a_offset + ib].scales[ib32 >> 1u]) >> (8u * (ib32 & 1u) + 4u * ((iqs / 16u) & 1u))) & 0xFu;
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu;
    const uint qh = (uint(data_a_packed16[a_offset + ib].qh[ib32 >> 1u]) >> (8u * (ib32 & 1u))) & 0xFFu;
    const uint qhshift = 2u * (ib8 % 4u);
    const uint sign = ((uint(data_a_packed16[a_offset + ib].qs[16u + (ib8 >> 1u)]) >> (8u * (ib8 & 1u))) & 0xFFu) >> (iqs % 8u);

    const float db = 0.25 * (0.5 + scale);
    const u8vec4 grid = unpack8(iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)][(iqs % 8) / 4]);
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ3_XXS)
#ifdef IQ3_XXS_SB8
layout (binding = 0) readonly buffer ASb8Iq3XxsU32 { uint32_t  data_a_iq3xxs_sb8_u32[]; };
layout (binding = 0) readonly buffer ASb8Iq3XxsF16 { float16_t data_a_iq3xxs_sb8_f16[]; };
#endif
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4u;
    const uint ib32 = iqs / 32u;
#ifdef IQ3_XXS_SB8
    const uint idx = a_offset + ib;
    const uint sb = idx >> 3u;
    const uint bi = idx & 7u;
    const uint body_u32 = sb * 196u + bi * 24u;
    const uint qs = (data_a_iq3xxs_sb8_u32[body_u32 + (ib4 >> 2u)] >> (8u * (ib4 & 3u))) & 0xFFu;
    const uint signs = data_a_iq3xxs_sb8_u32[body_u32 + 16u + ib32];
#else
    const uint is = QUANT_K / 4 + 4 * ib32;
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib4 >> 1u]) >> (8u * (ib4 & 1u))) & 0xFFu;
    // Scales are stored as packed 7+7+7+7+4 bits (4 sign tuples and 1 int4 scale)
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[is / 2],
        data_a_packed16[a_offset + ib].qs[is / 2 + 1]));
#endif
    const float db = 0.5 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * (int(ib4 / 2) % 4), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq3xxs_grid[qs] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4u;
    const uint ib32 = iqs / 32u;
#ifdef IQ3_XXS_SB8
    const uint idx = a_offset + ib;
    const uint sb = idx >> 3u;
    const uint bi = idx & 7u;
    const uint body_u32 = sb * 196u + bi * 24u;
    const uint qs = (data_a_iq3xxs_sb8_u32[body_u32 + (ib4 >> 2u)] >> (8u * (ib4 & 3u))) & 0xFFu;
    const uint signs = data_a_iq3xxs_sb8_u32[body_u32 + 16u + ib32];
#else
    const uint is = QUANT_K / 4 + 4 * ib32;
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib4 >> 1u]) >> (8u * (ib4 & 1u))) & 0xFFu;
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[is / 2],
        data_a_packed16[a_offset + ib].qs[is / 2 + 1]));
#endif
    const float db = 0.5 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * (int(ib4 / 2) % 4), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq3xxs_grid[qs]);
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ3_S)
#ifdef IQ3_S_SB8
layout (binding = 0) readonly buffer ASb8Iq3SU32 { uint32_t  data_a_iq3s_sb8_u32[]; };
layout (binding = 0) readonly buffer ASb8Iq3SF16 { float16_t data_a_iq3s_sb8_f16[]; };
#endif
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4u;
    const uint ib8 = iqs / 8u;
    const uint ib32 = iqs / 32u;
#ifdef IQ3_S_SB8
    const uint idx = a_offset + ib;
    const uint sb = idx >> 3u;
    const uint bi = idx & 7u;
    const uint sb_u32 = sb * 220u;
    const uint body_u32 = sb_u32 + bi * 26u;
    const uint qs = (data_a_iq3s_sb8_u32[body_u32 + (ib4 >> 2u)] >> (8u * (ib4 & 3u))) & 0xFFu;
    const uint qh = (data_a_iq3s_sb8_u32[body_u32 + 24u + (ib32 >> 2u)] >> (8u * (ib32 & 3u))) & 0xFFu;
    const uint sign = ((data_a_iq3s_sb8_u32[body_u32 + 16u + (ib8 >> 2u)] >> (8u * (ib8 & 3u))) & 0xFFu) >> (iqs % 8u);
    const uint scale_nib = (data_a_iq3s_sb8_u32[sb_u32 + 208u + bi] >> (4u * ib32)) & 0xFu;
#else
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib4 >> 1u]) >> (8u * (ib4 & 1u))) & 0xFFu;
    const uint qh = (uint(data_a_packed16[a_offset + ib].qh[ib32 >> 1u]) >> (8u * (ib32 & 1u))) & 0xFFu;
    const uint sign = ((uint(data_a_packed16[a_offset + ib].signs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu) >> (iqs % 8u);
    const uint scale_nib = (uint(data_a_packed16[a_offset + ib].scales[ib32 >> 2u]) >> (4u * (ib32 & 3u))) & 0xFu;
#endif
    bool sign0 = (sign & 1u) != 0u;
    bool sign1 = (sign & 2u) != 0u;
    const float db = float(1u + 2u * scale_nib);
    const uint32_t grid = iq3s_grid[qs | ((qh << (8u - (ib4 % 8u))) & 256u)] >> (8u * (iqs % 4u));
    return db * vec2(
        int(grid & 0xFFu) * (sign0 ? -1.0 : 1.0),
        int((grid >> 8u) & 0xFFu) * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4u;
    const uint ib8 = iqs / 8u;
    const uint ib32 = iqs / 32u;
#ifdef IQ3_S_SB8
    const uint idx = a_offset + ib;
    const uint sb = idx >> 3u;
    const uint bi = idx & 7u;
    const uint sb_u32 = sb * 220u;
    const uint body_u32 = sb_u32 + bi * 26u;
    const uint qs = (data_a_iq3s_sb8_u32[body_u32 + (ib4 >> 2u)] >> (8u * (ib4 & 3u))) & 0xFFu;
    const uint qh = (data_a_iq3s_sb8_u32[body_u32 + 24u + (ib32 >> 2u)] >> (8u * (ib32 & 3u))) & 0xFFu;
    const uint sign = ((data_a_iq3s_sb8_u32[body_u32 + 16u + (ib8 >> 2u)] >> (8u * (ib8 & 3u))) & 0xFFu) >> (iqs % 8u);
    const uint scale_nib = (data_a_iq3s_sb8_u32[sb_u32 + 208u + bi] >> (4u * ib32)) & 0xFu;
#else
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib4 >> 1u]) >> (8u * (ib4 & 1u))) & 0xFFu;
    const uint qh = (uint(data_a_packed16[a_offset + ib].qh[ib32 >> 1u]) >> (8u * (ib32 & 1u))) & 0xFFu;
    const uint sign = ((uint(data_a_packed16[a_offset + ib].signs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu) >> (iqs % 8u);
    const uint scale_nib = (uint(data_a_packed16[a_offset + ib].scales[ib32 >> 2u]) >> (4u * (ib32 & 3u))) & 0xFu;
#endif
    bool sign0 = (sign & 1u) != 0u;
    bool sign1 = (sign & 2u) != 0u;
    bool sign2 = (sign & 4u) != 0u;
    bool sign3 = (sign & 8u) != 0u;
    const float db = float(1u + 2u * scale_nib);
    const uint32_t grid = iq3s_grid[qs | ((qh << (8u - (ib4 % 8u))) & 256u)] >> (8u * (iqs % 4u));
    return db * vec4(
        int(grid & 0xFFu) * (sign0 ? -1.0 : 1.0),
        int((grid >> 8u) & 0xFFu) * (sign1 ? -1.0 : 1.0),
        int((grid >> 16u) & 0xFFu) * (sign2 ? -1.0 : 1.0),
        int((grid >> 24u) & 0xFFu) * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ4_XS)
#ifdef IQ4_XS_SB2
struct block_iq4_xs_sb2_bytes {
    uint8_t qs[256];
    uvec2   meta[2];
};
struct block_iq4_xs_sb2_v1 {
    uint32_t qs[64];
    uvec2    meta[2];
};
layout (binding = 0) readonly buffer ASb2Iq4Bytes { block_iq4_xs_sb2_bytes data_a_iq4_sb2_b[]; };
layout (binding = 0) readonly buffer ASb2Iq4V1    { block_iq4_xs_sb2_v1    data_a_iq4_sb2_v1[]; };

vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb = idx >> 1u;
    const uint bi = idx & 1u;
    const uint ib32 = iqs / 32u;
    const uint qoff = (bi << 7u) + 16u * ib32 + (iqs % 16u);

    const uvec2 m = data_a_iq4_sb2_b[sb].meta[bi];
    const uint sl = (m.y >> (4u * ib32)) & 0xFu;
    const uint sh = (m.x >> (16u + 2u * ib32)) & 3u;
    const uint qshift = (iqs & 16u) >> 2u;
    u8vec2 qs = u8vec2(data_a_iq4_sb2_b[sb].qs[qoff], data_a_iq4_sb2_b[sb].qs[qoff + 1u]);
    qs = (qs >> qshift) & uint8_t(0xF);

    const float dl = float(int(sl | (sh << 4u)) - 32);
    return dl * vec2(kvalues_iq4nl[qs.x], kvalues_iq4nl[qs.y]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb = idx >> 1u;
    const uint bi = idx & 1u;
    const uint ib32 = iqs / 32u;
    const uint iq = 16u * ib32 + (iqs % 16u);

    const uvec2 m = data_a_iq4_sb2_v1[sb].meta[bi];
    const uint sl = (m.y >> (4u * ib32)) & 0xFu;
    const uint sh = (m.x >> (16u + 2u * ib32)) & 3u;
    const uint qshift = (iqs & 16u) >> 2u;
    const u8vec4 qs = unpack8((data_a_iq4_sb2_v1[sb].qs[(bi << 5u) | (iq >> 2u)] >> qshift) & 0x0F0F0F0Fu);

    const float dl = float(int(sl | (sh << 4u)) - 32);
    return dl * vec4(
        kvalues_iq4nl[qs.x], kvalues_iq4nl[qs.y],
        kvalues_iq4nl[qs.z], kvalues_iq4nl[qs.w]);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint iq = 16u * ib32 + (iqs % 16u);

    const uint sl = (uint(data_a_packed16[a_offset + ib].scales_l[ib32 >> 2u]) >> (4u * (ib32 & 3u))) & 0xFu;
    const uint sh = (uint(data_a_packed16[a_offset + ib].scales_h) >> (2u * ib32)) & 3u;
    const uint qshift = (iqs & 16u) >> 2u;
    const uint qs0 = (uint(data_a_packed16[a_offset + ib].qs[iq >> 1u]) >> (8u * (iq & 1u))) & 0xFFu;
    const uint qs1 = (uint(data_a_packed16[a_offset + ib].qs[(iq + 1u) >> 1u]) >> (8u * ((iq + 1u) & 1u))) & 0xFFu;
    const uint q0 = (qs0 >> qshift) & 0xFu;
    const uint q1 = (qs1 >> qshift) & 0xFu;

    const float dl = float(int(sl | (sh << 4u)) - 32);
    return dl * vec2(kvalues_iq4nl[q0], kvalues_iq4nl[q1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32u;
    const uint iq = 16u * ib32 + (iqs % 16u);

    const uint sl = (uint(data_a_packed16[a_offset + ib].scales_l[ib32 >> 2u]) >> (4u * (ib32 & 3u))) & 0xFu;
    const uint sh = (uint(data_a_packed16[a_offset + ib].scales_h) >> (2u * ib32)) & 3u;
    const uint qshift = (iqs & 16u) >> 2u;
    const uint q32 = pack32(u16vec2(
        data_a_packed16[a_offset + ib].qs[iq >> 1u],
        data_a_packed16[a_offset + ib].qs[(iq >> 1u) + 1u]
    ));
    const u8vec4 qs = unpack8((q32 >> qshift) & 0x0F0F0F0Fu);

    const float dl = float(int(sl | (sh << 4u)) - 32);
    return dl * vec4(
        kvalues_iq4nl[qs.x], kvalues_iq4nl[qs.y],
        kvalues_iq4nl[qs.z], kvalues_iq4nl[qs.w]);
}
#endif
#endif

#if defined(DATA_A_IQ4_NL)
#if defined(IQ4_NL_SB8)
struct block_iq4_nl_sb8_bytes {
    uint8_t   qs[128];
    float16_t d[8];
};
layout (binding = 0) readonly buffer ASb8Iq4NlBytes { block_iq4_nl_sb8_bytes data_a_iq4_nl_sb8_b[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 3u;
    const uint bi  = idx & 7u;
    const uint vui = uint(data_a_iq4_nl_sb8_b[sb].qs[bi * 16u + iqs]);
    return vec2(kvalues_iq4nl[vui & 0xFu], kvalues_iq4nl[vui >> 4u]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 3u;
    const uint bi  = idx & 7u;
    const uint off = bi * 16u + iqs;
    const uint vui = uint(data_a_iq4_nl_sb8_b[sb].qs[off]) | (uint(data_a_iq4_nl_sb8_b[sb].qs[off + 1u]) << 8u);
    return vec4(kvalues_iq4nl[vui & 0xFu], kvalues_iq4nl[(vui >> 4u) & 0xFu], kvalues_iq4nl[(vui >> 8u) & 0xFu], kvalues_iq4nl[vui >> 12u]);
}
#elif defined(IQ4_NL_SB4)
struct block_iq4_nl_sb4_bytes {
    uint8_t   qs[64];
    float16_t d[4];
};
layout (binding = 0) readonly buffer ASb4Iq4NlBytes { block_iq4_nl_sb4_bytes data_a_iq4_nl_sb4_b[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 2u;
    const uint bi  = idx & 3u;
    const uint vui = uint(data_a_iq4_nl_sb4_b[sb].qs[bi * 16u + iqs]);
    return vec2(kvalues_iq4nl[vui & 0xFu], kvalues_iq4nl[vui >> 4u]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 2u;
    const uint bi  = idx & 3u;
    const uint off = bi * 16u + iqs;
    const uint vui = uint(data_a_iq4_nl_sb4_b[sb].qs[off]) | (uint(data_a_iq4_nl_sb4_b[sb].qs[off + 1u]) << 8u);
    return vec4(kvalues_iq4nl[vui & 0xFu], kvalues_iq4nl[(vui >> 4u) & 0xFu], kvalues_iq4nl[(vui >> 8u) & 0xFu], kvalues_iq4nl[vui >> 12u]);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return vec2(kvalues_iq4nl[vui & 0xF], kvalues_iq4nl[vui >> 4]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return vec4(kvalues_iq4nl[vui & 0xF], kvalues_iq4nl[(vui >> 4) & 0xF], kvalues_iq4nl[(vui >> 8) & 0xF], kvalues_iq4nl[vui >> 12]);
}
#endif
#endif

#if defined(DATA_A_MXFP4)
#if defined(MXFP4_SB16)
struct block_mxfp4_sb16_bytes {
    uint8_t qs[256];
    uint8_t e[16];
};
layout (binding = 0) readonly buffer ASb16Mxfp4Bytes { block_mxfp4_sb16_bytes data_a_mxfp4_sb16_b[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib;
    const uint sb  = idx >> 4u;
    const uint bi  = idx & 15u;
    const uint vui = uint(data_a_mxfp4_sb16_b[sb].qs[(bi << 4u) + iqs]);
    return vec2(kvalues_mxfp4[vui & 0xFu], kvalues_mxfp4[vui >> 4u]) * 0.5;
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    vec2 v0 = dequantize(ib, iqs, a_offset);
    vec2 v1 = dequantize(ib, iqs + 1u, a_offset);
    return vec4(v0.x, v0.y, v1.x, v1.y);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
#ifdef USE_OCP_FP4
    return vec2(unpackFloat2xfe2m1EXT(uint8_t(vui)));
#else
    return vec2(kvalues_mxfp4[vui & 0xF], kvalues_mxfp4[vui >> 4]) * 0.5;
#endif
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
#ifdef USE_OCP_FP4
    const uint16_t vui = uint16_t(uint(data_a[a_offset + ib].qs[iqs]) |
                                  uint(data_a[a_offset + ib].qs[iqs + 1]) << 8);
    return vec4(unpackFloat4xfe2m1EXT(vui));
#else
    vec2 v0 = dequantize(ib, iqs, a_offset);
    vec2 v1 = dequantize(ib, iqs + 1, a_offset);
    return vec4(v0.x, v0.y, v1.x, v1.y);
#endif
}
#endif
#endif

#if defined(DATA_A_NVFP4)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint sub = iqs >> 4;
    const float d = ue4m3_to_fp32(data_a[a_offset + ib].d[sub]);
    const uint j = iqs & 7;
    const uint shift = (iqs & 8) >> 1; // 0 or 4
#ifdef USE_OCP_FP4
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[(sub * 8u + j) / 2u]);
    return vec2(bitcastExtractfe2m1EXT(unpack8(vui).xy, shift)) * d;
#else
    const uint vui0 = uint(data_a[a_offset + ib].qs[sub * 8u + j]);
    const uint vui1 = uint(data_a[a_offset + ib].qs[sub * 8u + j + 1]);
    const uint qs0 = (vui0 >> shift) & 0xF;
    const uint qs1 = (vui1 >> shift) & 0xF;
    return vec2(float(kvalues_mxfp4[qs0]), float(kvalues_mxfp4[qs1])) * d * 0.5;
#endif
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
#ifdef USE_OCP_FP4
    const uint sub = iqs >> 4;
    const float d = ue4m3_to_fp32(data_a[a_offset + ib].d[sub]);
    const uint j = iqs & 7;
    const uint shift = (iqs & 8) >> 1; // 0 or 4
    const uint vui = data_a_packed32[a_offset + ib].qs[(sub * 8u + j) / 4u];
    return vec4(bitcastExtractfe2m1EXT(unpack8(vui), shift)) * d;
#else
    const vec2 v0 = dequantize(ib, iqs, a_offset);
    const vec2 v1 = dequantize(ib, iqs + 2u, a_offset);
    return vec4(v0.x, v0.y, v1.x, v1.y);
#endif
}
#endif

#if defined(DATA_A_F8_E4M3)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return FLOAT_TYPE(e4m3_to_fp32(data_a[a_offset + ib + iqs]));
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib + iqs;
    return vec2(e4m3_to_fp32(data_a[idx]), e4m3_to_fp32(data_a[idx + 1]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib + iqs;
    return vec4(e4m3_to_fp32(data_a[idx    ]), e4m3_to_fp32(data_a[idx + 1]),
                e4m3_to_fp32(data_a[idx + 2]), e4m3_to_fp32(data_a[idx + 3]));
}
vec4 dequantize4_2aligned(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib + iqs;
    return vec4(e4m3_to_fp32(data_a[idx    ]), e4m3_to_fp32(data_a[idx + 1]),
                e4m3_to_fp32(data_a[idx + 2]), e4m3_to_fp32(data_a[idx + 3]));
}
#endif

#if defined(DATA_A_F32) || defined(DATA_A_F16) || defined(DATA_A_BF16)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(0, 0);
}
#endif

#if defined(DATA_A_F8_E4M3)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1.0, 0.0);
}
#endif

#if defined(DATA_A_IQ1_M)
vec2 get_dm(uint ib, uint a_offset) {
    const uint sc0 = data_a_packed32[a_offset + ib].scales[0];
    const uint sc1 = data_a_packed32[a_offset + ib].scales[1];
    const uint d_bits = ((sc0 >> 12u) & 0xFu) | (((sc0 >> 28u) & 0xFu) << 4u) |
                        (((sc1 >> 12u) & 0xFu) << 8u) | (((sc1 >> 28u) & 0xFu) << 12u);
    const float d = float(unpackHalf2x16(d_bits).x);
    return vec2(d, 0);
}
#endif

#if defined(DATA_A_Q4_0) && defined(Q4_0_SB8)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(float(data_a_q4_sb8_b[idx >> 3u].d[idx & 7u]), 0);
}
#elif defined(DATA_A_Q8_0) && defined(Q8_0_SB8)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(float(data_a_q8_sb8_b[idx >> 3u].d[idx & 7u]), 0);
}
#elif defined(DATA_A_IQ4_XS) && defined(IQ4_XS_SB2)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(unpackHalf2x16(data_a_iq4_sb2_b[idx >> 1u].meta[idx & 1u].x).x, 0);
}
#elif defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(float(data_a_iq4_nl_sb8_b[idx >> 3u].d[idx & 7u]), 0);
}
#elif defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB4)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(float(data_a_iq4_nl_sb4_b[idx >> 2u].d[idx & 3u]), 0);
}
#elif defined(DATA_A_IQ3_XXS) && defined(IQ3_XXS_SB8)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(float(data_a_iq3xxs_sb8_f16[(idx >> 3u) * 392u + 384u + (idx & 7u)]), 0);
}
#elif defined(DATA_A_IQ3_S) && defined(IQ3_S_SB8)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(float(data_a_iq3s_sb8_f16[(idx >> 3u) * 440u + 432u + (idx & 7u)]), 0);
}
#elif defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || (defined(DATA_A_IQ3_XXS) && !defined(IQ3_XXS_SB8)) || (defined(DATA_A_IQ3_S) && !defined(IQ3_S_SB8)) || (defined(DATA_A_IQ4_XS) && !defined(IQ4_XS_SB2))
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a_packed16[a_offset + ib].d), 0);
}
#elif defined(DATA_A_Q2_0) || defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ4_NL) || defined(DATA_A_SPH3_KV) || defined(DATA_A_SPH2_KV) || defined(DATA_A_SPH3_PAIR64) || defined(DATA_A_SPH2_PAIR16)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_Q1_0)
vec2 get_dm(uint ib, uint a_offset) {
#if defined(Q1_0_SB8)
    const uint idx = a_offset + ib;
    const float d  = float(data_a_sb8_b[idx >> 3u].d[idx & 7u]);
#else
    const float d = float(data_a[a_offset + ib].d);
#endif
    return vec2(d, 0);
}
#endif

#if defined(DATA_A_MXFP4)
#if defined(MXFP4_SB16)
vec2 get_dm(uint ib, uint a_offset) {
    const uint idx = a_offset + ib;
    return vec2(e8m0_to_fp32(data_a_mxfp4_sb16_b[idx >> 4u].e[idx & 15u]), 0);
}
#else
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(e8m0_to_fp32(data_a[a_offset + ib].e), 0);
}
#endif
#endif

#if defined(DATA_A_NVFP4)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1.0, 0.0);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
vec2 get_dm(uint ib, uint a_offset) {
    const vec2 dm = vec2(data_a_packed32[a_offset + ib].dm);
    return dm;
}
#endif

#if defined(DATA_A_Q2_K)
#ifdef Q2_K_SB4
layout (binding = 0) readonly buffer ASb4Q2U32   { uint32_t data_a_q2_sb4_u32[]; };
layout (binding = 0) readonly buffer ASb4Q2F16V2 { f16vec2  data_a_q2_sb4_f16v2[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2u;
    const uint qsi = (iqs / 64u) * 32u + (iqs % 16u) * 2u; // 0,2,4..30 or 32..62
    const uint scalesi = iqs / 8u;                         // 0..15
    const uint qsshift = ((iqs % 64u) / 16u) * 2u;         // 0,2,4,6

    const uint idx = a_offset + ib;
    const uint sb = idx >> 2u;
    const uint bi = idx & 3u;
    const uint sb_u32 = sb * 84u;
    const uint body_u32 = sb_u32 + bi * 20u;

    const uint qs_u16 = (data_a_q2_sb4_u32[body_u32 + 4u + (qsi >> 2u)] >> (8u * (qsi & 2u))) & 0xFFFFu;
    const uvec2 qs = uvec2(qs_u16 & 0xFFu, qs_u16 >> 8u);
    const uint scales = (data_a_q2_sb4_u32[body_u32 + (scalesi >> 2u)] >> ((scalesi & 3u) << 3u)) & 0xFFu;
    const vec2 dm = vec2(data_a_q2_sb4_f16v2[sb_u32 + 80u + bi]);

    return dm.x * float(scales & 0xFu) * vec2((qs >> qsshift) & 3u) - dm.y * float(scales >> 4u);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint qsi = (iqs / 64) * 32 + (iqs % 16) * 2; // 0,2,4..30
    const uint scalesi = iqs / 8;                      // 0..15
    const uint qsshift = ((iqs % 64) / 16) * 2;        // 0,2,4,6

    const uvec2 qs = uvec2(data_a[a_offset + ib].qs[qsi], data_a[a_offset + ib].qs[qsi + 1]);
    const uint scales = data_a[a_offset + ib].scales[scalesi];
    const vec2 dm = vec2(data_a[a_offset + ib].dm);

    return dm.x * float(scales & 0xF) * vec2((qs >> qsshift) & 3) - dm.y * float(scales >> 4);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif
#endif

#if defined(DATA_A_TQ1_0)
float tq1_0_val(uint ib, uint e, uint a_offset) {
    const uint bidx = tq1_0_byte_of(e);
    const uint qbyte = uint(bidx < 48u ? data_a[a_offset + ib].qs[bidx]
                                       : data_a[a_offset + ib].qh[bidx - 48u]);
    return float(tq1_0_trit(qbyte, tq1_0_digit_of(e))) - 1.0;
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(tq1_0_val(ib, iqs, a_offset), tq1_0_val(ib, iqs + 1u, a_offset));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_TQ2_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    // elem e -> byte qs[(e/128)*32 + e%32], bits 2*((e%128)/32); w = q - 1 (d applied via get_dm)
    const uint qsi   = (iqs / 128) * 32 + (iqs % 32);  // iqs even -> qsi, qsi+1 in same group/level
    const uint shift = 2 * ((iqs % 128) / 32);

    const uvec2 qs = uvec2(data_a[a_offset + ib].qs[qsi], data_a[a_offset + ib].qs[qsi + 1]);
    return vec2((qs >> shift) & 3) - 1.0;
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_Q3_K)
#ifdef Q3_K_SB8
layout (binding = 0) readonly buffer ASb8Q3U32 { uint32_t  data_a_q3_sb8_u32[]; };
layout (binding = 0) readonly buffer ASb8Q3F16 { float16_t data_a_q3_sb8_f16[]; };
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2u;
    const uint n = iqs / 64u;
    const uint qsi = n * 32u + (iqs % 16u) * 2u;
    const uint hmi =           (iqs % 16u) * 2u;
    const uint is = iqs / 8u;
    const uint halfsplit = ((iqs % 64u) / 16u);
    const uint qsshift = halfsplit * 2u;
    const uint m = 1u << (4u * n + halfsplit);

    const uint idx = a_offset + ib;
    const uint sb = idx >> 3u;
    const uint bi = idx & 7u;
    const uint sb_u32 = sb * 220u;
    const uint body_u32 = sb_u32 + bi * 24u;
    const uint sc_u32 = sb_u32 + 192u + bi * 3u;

    const uint sc_lo = (data_a_q3_sb8_u32[sc_u32 + ((is & 7u) >> 2u)] >> ((is & 3u) << 3u)) & 0xFFu;
    const uint sc_hi = (data_a_q3_sb8_u32[sc_u32 + 2u] >> ((is & 3u) << 3u)) & 0xFFu;
    const int8_t us = int8_t(((sc_lo >> (4u * (is >> 3u))) & 0xFu) | (((sc_hi >> (2u * (is >> 2u))) & 3u) << 4u));
    const float dl = float(data_a_q3_sb8_f16[sb * 440u + 432u + bi]) * float(us - 32);

    const uint qs_u16 = (data_a_q3_sb8_u32[body_u32 + 8u + (qsi >> 2u)] >> (8u * (qsi & 2u))) & 0xFFFFu;
    const uint hm_u16 = (data_a_q3_sb8_u32[body_u32 + (hmi >> 2u)] >> (8u * (hmi & 2u))) & 0xFFFFu;
    const int q0 = int((qs_u16 >> qsshift) & 3u) - (((hm_u16 & m) != 0u) ? 0 : 4);
    const int q1 = int(((qs_u16 >> 8u) >> qsshift) & 3u) - ((((hm_u16 >> 8u) & m) != 0u) ? 0 : 4);
    return vec2(dl * float(q0), dl * float(q1));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 64;                     // 0,1
    const uint qsi = n * 32 + (iqs % 16) * 2;    // 0,2,4..62
    const uint hmi =          (iqs % 16) * 2;    // 0,2,4..30
    const uint j = (iqs % 64) / 4;               // 0..3
    const uint is = iqs / 8;                     // 0..15
    const uint halfsplit = ((iqs % 64) / 16);    // 0,1,2,3
    const uint qsshift = halfsplit * 2;          // 0,2,4,6
    const uint m = 1 << (4 * n + halfsplit);     // 1,2,4,8,16,32,64,128

    const int8_t us = int8_t(((data_a[a_offset + ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                          | (((data_a[a_offset + ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
    const float dl = float(data_a[a_offset + ib].d) * float(us - 32);

    return vec2(dl * float(int8_t((data_a[a_offset + ib].qs[qsi    ] >> qsshift) & 3) - (((data_a[a_offset + ib].hmask[hmi    ] & m) != 0) ? 0 : 4)),
                dl * float(int8_t((data_a[a_offset + ib].qs[qsi + 1] >> qsshift) & 3) - (((data_a[a_offset + ib].hmask[hmi + 1] & m) != 0) ? 0 : 4)));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif
#endif

#if defined(DATA_A_Q4_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 32;                   // 0,1,2,3
    const uint b = (iqs % 32) / 16;            // 0,1
    const uint is = 2 * n + b;                 // 0..7
    const uint qsi = n * 32 + (iqs % 16) * 2;  // 0,2,4..126

    const vec2 loadd = vec2(data_a[a_offset + ib].dm);

    const uint scidx0 = (is < 4) ? is : (is + 4);
    const uint scidx1 = (is < 4) ? is : (is - 4);
    const uint scidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint scidxshift1 = (is < 4) ? 0 : 2;
    const uint mbidx0 = is + 4;
    const uint mbidx1 = (is < 4) ? is + 4 : is;
    const uint mbidxmask0 = (is < 4) ? 0xF : 0xF0;
    const uint mbidxshift0 = (is < 4) ? 0 : 4;
    const uint mbidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint mbidxshift1 = (is < 4) ? 0 : 2;

    const uint8_t sc = uint8_t((data_a[a_offset + ib].scales[scidx0] & 0xF) | ((data_a[a_offset + ib].scales[scidx1] & scidxmask1) >> scidxshift1));
    const uint8_t mbyte = uint8_t((data_a[a_offset + ib].scales[mbidx0] & mbidxmask0) >> mbidxshift0 | ((data_a[a_offset + ib].scales[mbidx1] & mbidxmask1) >> mbidxshift1));

    const float d = loadd.x * sc;
    const float m = -loadd.y * mbyte;

    return vec2(fma(d, float((data_a[a_offset + ib].qs[qsi    ] >> (b * 4)) & 0xF), m),
                fma(d, float((data_a[a_offset + ib].qs[qsi + 1] >> (b * 4)) & 0xF), m));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_Q5_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 32;                   // 0,1,2,3
    const uint b = (iqs % 32) / 16;            // 0,1
    const uint is = 2 * n + b;                 // 0..7
    const uint qsi = n * 32 + (iqs % 16) * 2;  // 0,2,4..126
    const uint qhi = (iqs % 16) * 2;           // 0,2,4..30

    const uint8_t hm = uint8_t(1 << (iqs / 16));

    const vec2 loadd = vec2(data_a[a_offset + ib].dm);

    const uint scidx0 = (is < 4) ? is : (is + 4);
    const uint scidx1 = (is < 4) ? is : (is - 4);
    const uint scidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint scidxshift1 = (is < 4) ? 0 : 2;
    const uint mbidx0 = is + 4;
    const uint mbidx1 = (is < 4) ? is + 4 : is;
    const uint mbidxmask0 = (is < 4) ? 0xF : 0xF0;
    const uint mbidxshift0 = (is < 4) ? 0 : 4;
    const uint mbidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint mbidxshift1 = (is < 4) ? 0 : 2;

    const uint8_t sc    = uint8_t((data_a[a_offset + ib].scales[scidx0] & 0xF)                         | ((data_a[a_offset + ib].scales[scidx1] & scidxmask1) >> scidxshift1));
    const uint8_t mbyte = uint8_t(((data_a[a_offset + ib].scales[mbidx0] & mbidxmask0) >> mbidxshift0) | ((data_a[a_offset + ib].scales[mbidx1] & mbidxmask1) >> mbidxshift1));

    const float d = loadd.x * sc;
    const float m = -loadd.y * mbyte;

    return vec2(fma(d, float((data_a[a_offset + ib].qs[qsi    ] >> (b * 4)) & 0xF) + float((data_a[a_offset + ib].qh[qhi    ] & hm) != 0 ? 16 : 0), m),
                fma(d, float((data_a[a_offset + ib].qs[qsi + 1] >> (b * 4)) & 0xF) + float((data_a[a_offset + ib].qh[qhi + 1] & hm) != 0 ? 16 : 0), m));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_Q6_K)
#ifdef Q6_K_SB8
struct q6_k_body_bytes {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
};
struct block_q6_K_sb8_bytes {
    q6_k_body_bytes b[8];
    float16_t       d[8];
};
layout (binding = 0) readonly buffer ASb8Q6Bytes { block_q6_K_sb8_bytes data_a_q6_sb8_b[]; };

vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 64;                    // 0,1
    const uint b = (iqs % 64) / 32;             // 0,1
    const uint is_b = (iqs % 16) / 8;           // 0,1
    const uint qhshift = ((iqs % 64) / 16) * 2; // 0,2,4,6
    const uint is = 8 * n + qhshift + is_b;     // 0..15
    const uint qsi = n * 64 + (iqs % 32) * 2;   // 0,2,4..126
    const uint qhi = n * 32 + (iqs % 16) * 2;   // 0,2,4..62

    const uint idx = a_offset + ib;
    const uint sb = idx >> 3u;
    const uint bi = idx & 7u;
    const float d_f = float(data_a_q6_sb8_b[sb].d[bi]);
    const float dscale = d_f * float(data_a_q6_sb8_b[sb].b[bi].scales[is]);

    return vec2(dscale * float(int8_t(((data_a_q6_sb8_b[sb].b[bi].ql[qsi    ] >> (b * 4)) & 0xF) | (((data_a_q6_sb8_b[sb].b[bi].qh[qhi    ] >> qhshift) & 3) << 4)) - 32),
                dscale * float(int8_t(((data_a_q6_sb8_b[sb].b[bi].ql[qsi + 1] >> (b * 4)) & 0xF) | (((data_a_q6_sb8_b[sb].b[bi].qh[qhi + 1] >> qhshift) & 3) << 4)) - 32));
}
#else
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 64;                    // 0,1
    const uint b = (iqs % 64) / 32;             // 0,1
    const uint is_b = (iqs % 16) / 8;           // 0,1
    const uint qhshift = ((iqs % 64) / 16) * 2; // 0,2,4,6
    const uint is = 8 * n + qhshift + is_b;     // 0..15
    const uint qsi = n * 64 + (iqs % 32) * 2;   // 0,2,4..126
    const uint qhi = n * 32 + (iqs % 16) * 2;   // 0,2,4..62

    const float dscale = float(data_a[a_offset + ib].d) * float(data_a[a_offset + ib].scales[is]);

    return vec2(dscale * float(int8_t(((data_a[a_offset + ib].ql[qsi    ] >> (b * 4)) & 0xF) | (((data_a[a_offset + ib].qh[qhi    ] >> qhshift) & 3) << 4)) - 32),
                dscale * float(int8_t(((data_a[a_offset + ib].ql[qsi + 1] >> (b * 4)) & 0xF) | (((data_a[a_offset + ib].qh[qhi + 1] >> qhshift) & 3) << 4)) - 32));
}
#endif
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif
