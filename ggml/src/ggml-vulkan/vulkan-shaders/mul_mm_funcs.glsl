// k_pair is the K coordinate measured in FLOAT_TYPEV2 elements.
uint a_shmem_index(uint m, uint k_pair) {
    if (APPLY_SLM_A_RESHAPE) {
        const uint tile_width = TK / 2;
        return (k_pair / tile_width) * BM * tile_width
             + m * tile_width
             + k_pair % tile_width;
    }
    return m * SHMEM_STRIDE + k_pair;
}

uint a_shmem_stride() {
    return APPLY_SLM_A_RESHAPE ? TK / 2 : SHMEM_STRIDE;
}

void store_a(uint m, uint k_pair, FLOAT_TYPEV2 value) {
    buf_a[a_shmem_index(m, k_pair)] = value;
}

#ifdef AGX_CAN_BK32_PINGPONG
void store_a_agx(uint m, uint k_pair, FLOAT_TYPEV2 value) {
    if (AGX_PINGPONG_ACTIVE) {
        buf_a[agx_write_bank * BUF_A_BANK_STRIDE + a_shmem_index(m, k_pair)] = value;
        return;
    }
    store_a(m, k_pair, value);
}
#define store_a store_a_agx
#endif

#ifdef MULMAT_QUANT
float mxfp4_nib_val(const uint n) {
    const uint k = n & 7u;
    if (k == 0u) {
        return 0.0f;
    }
    const uint bits = ((n & 8u) << 28u) | (0x3F800000u + ((k == 1u ? 0u : k) << 22u));
    return uintBitsToFloat(bits);
}
#endif

void load_a_to_shmem(const uint pos_a, const uint row, const uint col, const uint src_col, const uint idx_m, const uint block, const uint end_k) {
#if defined(DATA_A_F32) || defined(DATA_A_F16)
#if LOAD_VEC_A == 8
    if (ALIGNED != 0) {
        const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV8 aa = FLOAT_TYPEV8(data_a[idx]);
        store_a(col, k_pair,     aa[0].xy);
        store_a(col, k_pair + 1, aa[0].zw);
        store_a(col, k_pair + 2, aa[1].xy);
        store_a(col, k_pair + 3, aa[1].zw);
        return;
    }
#elif LOAD_VEC_A == 4
    if (ALIGNED != 0) {
        const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV4 aa = FLOAT_TYPEV4(data_a[idx]);
        store_a(col, k_pair,     aa.xy);
        store_a(col, k_pair + 1, aa.zw);
        return;
    }
#endif
    const uint idx = pos_a + src_col * p.stride_a + row * 2;
    if (idx_m < p.M && block + row * 2 + 1 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(data_a_scalar[idx],
                                       data_a_scalar[idx + 1]));
    } else if (idx_m < p.M && block + row * 2 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(data_a_scalar[idx], 0.0f));
    } else {
        store_a(col, row, FLOAT_TYPEV2(0.0f));
    }
#elif defined(DATA_A_BF16)
#if LOAD_VEC_A == 4
    if (ALIGNED != 0) {
        const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
        const uint k_pair = row * LOAD_VEC_A / 2;
        FLOAT_TYPEV4 aa = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_a[idx]));
        store_a(col, k_pair,     aa.xy);
        store_a(col, k_pair + 1, aa.zw);
        return;
    }
#endif
    const uint idx = pos_a + src_col * p.stride_a + row * 2;
    if (idx_m < p.M && block + row * 2 + 1 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_a_scalar[idx]),
                                       TO_FLOAT_TYPE(data_a_scalar[idx + 1])));
    } else if (idx_m < p.M && block + row * 2 < end_k) {
        store_a(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_a_scalar[idx]), 0.0f));
    } else {
        store_a(col, row, FLOAT_TYPEV2(0.0f));
    }
#elif defined(DATA_A_IQ1_S)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 32;

    const float d = float(data_a[ib].d);
    const uint qh = data_a[ib].qh[ib32];
    const uint qs = data_a[ib].qs[ib8];
    const float dl = d * (2 * bitfieldExtract(qh, 12, 3) + 1);
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | (bitfieldExtract(qh, 3 * int(ib8 & 3), 3) << 8)]);

    [[unroll]] for (int k = 0; k < 4; ++k) {
        store_a(col, k_pair + k, FLOAT_TYPEV2(dl * (bitfieldExtract(grid, 4 * k    , 2) + delta),
                                            dl * (bitfieldExtract(grid, 4 * k + 2, 2) + delta)));

    }
#elif defined(DATA_A_IQ1_M)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib8 = idx % 32;
    const uint ib16 = ib8 / 2;

    const uint sc0 = data_a_packed32[ib].scales[0];
    const uint sc1 = data_a_packed32[ib].scales[1];
    const uint d_bits = ((sc0 >> 12u) & 0xFu) | (((sc0 >> 28u) & 0xFu) << 4u) |
                        (((sc1 >> 12u) & 0xFu) << 8u) | (((sc1 >> 28u) & 0xFu) << 12u);
    const float d = float(unpackHalf2x16(d_bits).x);
    const uint sc_w = ((ib8 & 16u) != 0u) ? sc1 : sc0;
    const uint sc = ((ib8 & 8u) != 0u) ? (sc_w >> 16u) : (sc_w & 0xFFFFu);
    const uint qs = (data_a_packed32[ib].qs[ib8 >> 2u] >> (8u * (ib8 & 3u))) & 0xFFu;
    const uint qh = (data_a_packed32[ib].qh[ib8 >> 3u] >> (4u * (ib8 & 7u))) & 0xFu;
    const float dl = d * (2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1);
    const float delta = ((qh & 8u) != 0u) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7u) << 8u)]);

    [[unroll]] for (int k = 0; k < 4; ++k) {
        store_a(col, k_pair + k, FLOAT_TYPEV2(dl * (bitfieldExtract(grid, 4 * k    , 2) + delta),
                                            dl * (bitfieldExtract(grid, 4 * k + 2, 2) + delta)));

    }
#elif defined(DATA_A_IQ2_XXS)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 4;

    const float d = float(data_a[ib].d);
    const uint qs = data_a[ib].qs[8 * ib32 + ib8];
    const uint signs = pack32(u8vec4(
        data_a[ib].qs[8*ib32 + 4],
        data_a[ib].qs[8*ib32 + 5],
        data_a[ib].qs[8*ib32 + 6],
        data_a[ib].qs[8*ib32 + 7]
    ));
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + (signs >> 28)));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    const uint sign = sign7 | (bitCount(sign7) << 7);
    const uvec2 grid = iq2xxs_grid[qs];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ2_XS)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint ib8 = idx % 4;

    const float d = float(data_a_packed16[ib].d);
    const uint scale = (uint(data_a_packed16[ib].scales[ib32 >> 1u]) >> (8u * (ib32 & 1u) + 2u * (ib8 & 2u))) & 0xFu;
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + scale));
    const uint qs = uint(data_a_packed16[ib].qs[4u * ib32 + ib8]);
    const uint sign7 = qs >> 9u;
    const uint sign = sign7 | ((bitCount(sign7) & 1u) << 7u);
    const uvec2 grid = iq2xs_grid[qs & 511u];
#ifdef FLOAT16
    // Branchless packed f16x2-XOR sign apply. Store offset-encoded contiguous f16 pairs
    // (grid byte + 1024.0), subtract the bias in f16, then XOR the per-lane sign bits.
    // Grid bytes are 0..127, so (1024 + byte) is exact in f16 and -byte survives XOR exactly.
    const uint m0 = ((sign &   1u) << 15u) | ((sign &   2u) << 30u);
    const uint m1 = ((sign &   4u) << 13u) | ((sign &   8u) << 28u);
    const uint m2 = ((sign &  16u) << 11u) | ((sign &  32u) << 26u);
    const uint m3 = ((sign &  64u) <<  9u) | ((sign & 128u) << 24u);
    const uint o0 = ((grid.x & 0x000000FFu) | ((grid.x << 8u) & 0x00FF0000u)) | 0x64006400u;
    const uint o1 = (((grid.x & 0x00FF0000u) >> 16u) | ((grid.x & 0xFF000000u) >> 8u)) | 0x64006400u;
    const uint o2 = ((grid.y & 0x000000FFu) | ((grid.y << 8u) & 0x00FF0000u)) | 0x64006400u;
    const uint o3 = (((grid.y & 0x00FF0000u) >> 16u) | ((grid.y & 0xFF000000u) >> 8u)) | 0x64006400u;
    const f16vec2 bias = f16vec2(-1024.0);

    store_a(col, k_pair,     db * unpackFloat2x16(packFloat2x16(unpackFloat2x16(o0) + bias) ^ m0));
    store_a(col, k_pair + 1, db * unpackFloat2x16(packFloat2x16(unpackFloat2x16(o1) + bias) ^ m1));
    store_a(col, k_pair + 2, db * unpackFloat2x16(packFloat2x16(unpackFloat2x16(o2) + bias) ^ m2));
    store_a(col, k_pair + 3, db * unpackFloat2x16(packFloat2x16(unpackFloat2x16(o3) + bias) ^ m3));
#else
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));
#endif

#elif defined(DATA_A_IQ2_S)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 32;
    const uint ib8 = idx % 32;
    const uint ib32 = ib8 / 4;

    const uint scale = (uint(data_a_packed16[ib].scales[ib32 >> 1u]) >> (8u * (ib32 & 1u) + 2u * (ib8 & 2u))) & 0xFu;
    const uint qs = (uint(data_a_packed16[ib].qs[ib8 >> 1u]) >> (8u * (ib8 & 1u))) & 0xFFu;
    const uint qh = (uint(data_a_packed16[ib].qh[ib32 >> 1u]) >> (8u * (ib32 & 1u))) & 0xFFu;
    const uint qhshift = 2 * (ib8 % 4);
    const uint sign = (uint(data_a_packed16[ib].qs[16u + (ib8 >> 1u)]) >> (8u * (ib8 & 1u))) & 0xFFu;

    const float d = float(data_a_packed16[ib].d);
    const FLOAT_TYPE db = FLOAT_TYPE(d * 0.25 * (0.5 + scale));
    const uvec2 grid = iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)];
    const vec4 grid0 = vec4(unpack8(grid.x));
    const vec4 grid1 = vec4(unpack8(grid.y));

    store_a(col, k_pair, db * FLOAT_TYPEV2((sign &   1) != 0 ? -grid0.x : grid0.x,
                                            (sign &   2) != 0 ? -grid0.y : grid0.y));

    store_a(col, k_pair + 1, db * FLOAT_TYPEV2((sign &   4) != 0 ? -grid0.z : grid0.z,
                                            (sign &   8) != 0 ? -grid0.w : grid0.w));

    store_a(col, k_pair + 2, db * FLOAT_TYPEV2((sign &  16) != 0 ? -grid1.x : grid1.x,
                                            (sign &  32) != 0 ? -grid1.y : grid1.y));

    store_a(col, k_pair + 3, db * FLOAT_TYPEV2((sign &  64) != 0 ? -grid1.z : grid1.z,
                                            (sign & 128) != 0 ? -grid1.w : grid1.w));

#elif defined(DATA_A_IQ3_XXS)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

#if LOAD_VEC_A == 8
    const uint ib = idx / 32;
    const uint iqs = idx % 32;
    const uint ib32 = iqs / 4;
    const uint iqs_in32 = iqs & 3;

    float d;
    uint qs16, signs;
    if (IQ3_XXS_SB8 != 0u) {
        const uint sb = ib >> 3u;
        const uint bi = ib & 7u;
        const uint body_u32 = sb * 196u + bi * 24u;
        d = float(data_a_iq3xxs_sb8_f16[sb * 392u + 384u + bi]);
        qs16 = uint(data_a_iq3xxs_sb8_u16[(body_u32 << 1u) + iqs]);
        signs = data_a_iq3xxs_sb8_u32[body_u32 + 16u + ib32];
    } else {
        d = float(data_a_packed16[ib].d);
        qs16 = uint(data_a_packed16[ib].qs[iqs]);
        signs = pack32(u16vec2(
            data_a_packed16[ib].qs[32 + 2 * ib32],
            data_a_packed16[ib].qs[33 + 2 * ib32]
        ));
    }
#if defined(FLOAT16)
    // Zero-i2f fp16 decode keeping 1 KB iq3xxs_grid (0 extra shmem):
    // 0x5C00 = 256.0 in fp16 (LSB = 0.25), exact for all grid bytes [4..62].
    const f16vec2 db2 = f16vec2(float16_t(d * fma(float(signs >> 28u), 2.0, 1.0)));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * int(iqs_in32), 7);
    const uint sign8 = sign7 | ((uint(bitCount(sign7)) & 1u) << 7u);
#if defined(MM_IQ3XXS_GRID_F16)
    // Pre-decoded 0.25x-scaled packed FP16 grid (uvec2 TG-SRAM) + Z3-proven mul-mask sign gen.
    const uvec2 g0 = iq3xxs_grid_f16[qs16 & 0xFFu];
    const uvec2 g1 = iq3xxs_grid_f16[qs16 >> 8u];
    const uint s_lo = sign8 & 0xFu;
    const uint s_hi = sign8 >> 4u;
    const uint s01 = (s_lo * 0x40008000u) & 0x80008000u;
    const uint s23 = (s_lo * 0x10002000u) & 0x80008000u;
    const uint s45 = (s_hi * 0x40008000u) & 0x80008000u;
    const uint s67 = (s_hi * 0x10002000u) & 0x80008000u;

    store_a(col, k_pair + 0, db2 * unpackFloat2x16(g0.x ^ s01));
    store_a(col, k_pair + 1, db2 * unpackFloat2x16(g0.y ^ s23));
    store_a(col, k_pair + 2, db2 * unpackFloat2x16(g1.x ^ s45));
    store_a(col, k_pair + 3, db2 * unpackFloat2x16(g1.y ^ s67));
#else
    const uint g0 = iq3xxs_grid[qs16 & 0xFFu];
    const uint g1 = iq3xxs_grid[qs16 >> 8u];
    const f16vec2 c256 = f16vec2(-256.0);
    const f16vec2 m01 = unpackFloat2x16(((g0 & 0x000000FFu) | ((g0 & 0x0000FF00u) << 8u)) | 0x5C005C00u) + c256;
    const f16vec2 m23 = unpackFloat2x16((((g0 >> 16u) & 0x000000FFu) | ((g0 >> 8u) & 0x00FF0000u)) | 0x5C005C00u) + c256;
    const f16vec2 m45 = unpackFloat2x16(((g1 & 0x000000FFu) | ((g1 & 0x0000FF00u) << 8u)) | 0x5C005C00u) + c256;
    const f16vec2 m67 = unpackFloat2x16((((g1 >> 16u) & 0x000000FFu) | ((g1 >> 8u) & 0x00FF0000u)) | 0x5C005C00u) + c256;
    const uint s_lo = sign8 & 0xFu;
    const uint s_hi = sign8 >> 4u;
    const uint s01 = (s_lo * 0x40008000u) & 0x80008000u;
    const uint s23 = (s_lo * 0x10002000u) & 0x80008000u;
    const uint s45 = (s_hi * 0x40008000u) & 0x80008000u;
    const uint s67 = (s_hi * 0x10002000u) & 0x80008000u;

    store_a(col, k_pair + 0, db2 * unpackFloat2x16(packFloat2x16(m01) ^ s01));
    store_a(col, k_pair + 1, db2 * unpackFloat2x16(packFloat2x16(m23) ^ s23));
    store_a(col, k_pair + 2, db2 * unpackFloat2x16(packFloat2x16(m45) ^ s45));
    store_a(col, k_pair + 3, db2 * unpackFloat2x16(packFloat2x16(m67) ^ s67));
#endif
#else
    const float db = d * 0.5 * (0.5 + float(signs >> 28));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * int(iqs_in32), 7);
    const uint sign8 = sign7 | (uint(bitCount(sign7)) << 7);
    const ivec4 vals0 = ivec4(unpack8(iq3xxs_grid[qs16 & 0xFFu]));
    const ivec4 vals1 = ivec4(unpack8(iq3xxs_grid[qs16 >> 8]));
    const ivec4 m0 = -(ivec4(sign8,      sign8 >> 1, sign8 >> 2, sign8 >> 3) & 1);
    const ivec4 m1 = -(ivec4(sign8 >> 4, sign8 >> 5, sign8 >> 6, sign8 >> 7) & 1);
    const vec4 v0 = db * vec4((vals0 ^ m0) - m0);
    const vec4 v1 = db * vec4((vals1 ^ m1) - m1);

    store_a(col, k_pair + 0, FLOAT_TYPEV2(v0.xy));
    store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
    store_a(col, k_pair + 2, FLOAT_TYPEV2(v1.xy));
    store_a(col, k_pair + 3, FLOAT_TYPEV2(v1.zw));
#endif
#else
    const uint ib = idx / 64;
    const uint iqs = idx % 64;
    const uint ib32 = iqs / 8;

    float d;
    uint qs, signs;
    if (IQ3_XXS_SB8 != 0u) {
        const uint sb = ib >> 3u;
        const uint bi = ib & 7u;
        const uint body_u32 = sb * 196u + bi * 24u;
        d = float(data_a_iq3xxs_sb8_f16[sb * 392u + 384u + bi]);
        qs = (data_a_iq3xxs_sb8_u32[body_u32 + (iqs >> 2u)] >> (8u * (iqs & 3u))) & 0xFFu;
        signs = data_a_iq3xxs_sb8_u32[body_u32 + 16u + ib32];
    } else {
        const uint is = QUANT_K_IQ3_XXS / 4 + 4 * ib32;
        d = float(data_a_packed16[ib].d);
        qs = (uint(data_a_packed16[ib].qs[iqs >> 1u]) >> (8u * (iqs & 1u))) & 0xFFu;
        signs = pack32(u16vec2(
            data_a_packed16[ib].qs[is/2],
            data_a_packed16[ib].qs[is/2+1]
        ));
    }
    const float db = d * 0.5 * (0.5 + (signs >> 28));
    const uint32_t sign7 = bitfieldExtract(signs, 7 * (int(iqs / 2) % 4), 7);
    const uint sign = (sign7 | (bitCount(sign7) << 7)) >> (4 * (idx % 2));
    const uint grid = iq3xxs_grid[qs];
    const vec4 v = db * vec4(unpack8(grid));

    store_a(col, k_pair, FLOAT_TYPEV2((sign &   1) != 0 ? -v.x : v.x,
                                        (sign &   2) != 0 ? -v.y : v.y));

    store_a(col, k_pair + 1, FLOAT_TYPEV2((sign &   4) != 0 ? -v.z : v.z,
                                        (sign &   8) != 0 ? -v.w : v.w));
#endif

#elif defined(DATA_A_IQ3_S)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 2;

    const uint ib = idx / 64;
    const uint iqs = idx % 64;
    const uint iqh = iqs / 8;

    float d;
    uint qs, qh, sign, scale;
    if (IQ3_S_SB8 != 0u) {
        const uint sb = ib >> 3u;
        const uint bi = ib & 7u;
        const uint sb_u32 = sb * 220u;
        const uint body_u32 = sb_u32 + bi * 26u;
        d = float(data_a_iq3s_sb8_f16[sb * 440u + 432u + bi]);
        qs = (data_a_iq3s_sb8_u32[body_u32 + (iqs >> 2u)] >> (8u * (iqs & 3u))) & 0xFFu;
        qh = (data_a_iq3s_sb8_u32[body_u32 + 24u + (iqh >> 2u)] >> (8u * (iqh & 3u))) & 0xFFu;
        sign = (data_a_iq3s_sb8_u32[body_u32 + 16u + (iqs >> 3u)] >> (4u * (iqs & 7u))) & 0xFu;
        scale = (data_a_iq3s_sb8_u32[sb_u32 + 208u + bi] >> (4u * iqh)) & 0xFu;
    } else {
        d = float(data_a_packed16[ib].d);
        qs = (uint(data_a_packed16[ib].qs[iqs >> 1u]) >> (8u * (iqs & 1u))) & 0xFFu;
        qh = (uint(data_a_packed16[ib].qh[iqh >> 1u]) >> (8u * (iqh & 1u))) & 0xFFu;
        sign = (uint(data_a_packed16[ib].signs[iqs >> 2u]) >> (4u * (iqs & 3u))) & 0xFu;
        scale = (uint(data_a_packed16[ib].scales[iqh >> 2u]) >> (4u * (iqh & 3u))) & 0xFu;
    }
    const float db = d * float(1u + 2u * scale);
    const uint32_t grid = iq3s_grid[qs | ((qh << (8 - (iqs % 8))) & 256)];
    const vec4 v = db * vec4(unpack8(grid));

    store_a(col, k_pair, FLOAT_TYPEV2((sign & 1u) != 0u ? -v.x : v.x,
                                        (sign & 2u) != 0u ? -v.y : v.y));

    store_a(col, k_pair + 1, FLOAT_TYPEV2((sign & 4u) != 0u ? -v.z : v.z,
                                        (sign & 8u) != 0u ? -v.w : v.w));

#elif defined(DATA_A_IQ4_XS)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 32;
    const uint ib32 = (idx % 32) / 4;
    const uint iq = 4 * ib32 + (idx % 4);

    float d;
    uint sl, sh, vui;
    if (IQ4_XS_SB2 != 0u) {
        const uint sb = ib >> 1u;
        const uint bi = ib & 1u;
        const uvec2 m = data_a_iq4_sb2_v1[sb].meta[bi];
        sl = (m.y >> (4u * ib32)) & 0xFu;
        sh = (m.x >> (16u + 2u * ib32)) & 3u;
        d = unpackHalf2x16(m.x).x;
        vui = uint(data_a_iq4_sb2_v1[sb].qs[(bi << 5u) | iq]);
    } else {
        sl = (data_a_packed32[ib].scales_l >> (4u * ib32)) & 0xFu;
        sh = (data_a_packed32[ib].scales_h >> (2u * ib32)) & 3u;
        d = float(data_a_packed32[ib].d);
        vui = uint(data_a_packed32[ib].qs[iq]);
    }
    const float dl = d * float(int(sl | (sh << 4)) - 32);

    const u8vec4 qs0 = unpack8( vui       & 0x0F0F0F0F);
    const u8vec4 qs1 = unpack8((vui >> 4) & 0x0F0F0F0F);
    const vec4 v0 = dl * vec4(kvalues_iq4nl[qs0.x], kvalues_iq4nl[qs0.y], kvalues_iq4nl[qs0.z], kvalues_iq4nl[qs0.w]);
    const vec4 v1 = dl * vec4(kvalues_iq4nl[qs1.x], kvalues_iq4nl[qs1.y], kvalues_iq4nl[qs1.z], kvalues_iq4nl[qs1.w]);

    store_a(col, k_pair,     FLOAT_TYPEV2(v0.xy));
    store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
    store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
    store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));

#elif defined(DATA_A_IQ4_NL)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 8;
    const uint iqs = idx & 0x07;

    FLOAT_TYPE d;
    uint vui;
    if (IQ4_NL_SOA == 1u) {
        const uint sb = ib >> 3u;
        const uint bi = ib & 7u;
        d = FLOAT_TYPE(data_a_iq4_nl_sb8_u16[sb].d[bi]);
        vui = uint(data_a_iq4_nl_sb8_u16[sb].qs[(bi << 3u) | iqs]);
    } else if (IQ4_NL_SOA == 2u) {
        const uint sb = ib >> 2u;
        const uint bi = ib & 3u;
        d = FLOAT_TYPE(data_a_iq4_nl_sb4_u16[sb].d[bi]);
        vui = uint(data_a_iq4_nl_sb4_u16[sb].qs[(bi << 3u) | iqs]);
    } else {
        d = FLOAT_TYPE(data_a_packed16[ib].d);
        vui = uint(data_a_packed16[ib].qs[iqs]);
    }

    store_a(col, k_pair, d * FLOAT_TYPEV2(kvalues_iq4nl[vui & 0xF],
                                            kvalues_iq4nl[bitfieldExtract(vui, 8, 4)]));

    store_a(col, k_pair + 8, d * FLOAT_TYPEV2(kvalues_iq4nl[bitfieldExtract(vui, 4, 4)],
                                            kvalues_iq4nl[vui >> 12]));

#elif defined(DATA_A_MXFP4)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint k_pair = row * LOAD_VEC_A / 4;

    const uint ib = idx / 8;
    const uint iqs = (idx & 0x07) * 2;

#ifdef USE_OCP_FP4
    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);
    const float d = e8m0_to_fp32(data_a[ib].e);
    const u8vec2 packed = u8vec2(vui, vui2);
    store_a(col, k_pair, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 0u)) * FLOAT_TYPE(d));
    store_a(col, k_pair + 8, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 4u)) * FLOAT_TYPE(d));
#else
    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);
    const float d = e8m0_to_fp32(data_a[ib].e) * 0.5;
    store_a(col, k_pair, FLOAT_TYPEV2(kvalues_mxfp4[vui  & 0xF] * d,
                                        kvalues_mxfp4[vui2 & 0xF] * d));

    store_a(col, k_pair + 8, FLOAT_TYPEV2(kvalues_mxfp4[vui  >>  4] * d,
                                        kvalues_mxfp4[vui2 >>  4] * d));

#endif
#elif defined(DATA_A_NVFP4)
    const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
    const uint eff_row = (row & 3) + (row & ~3) * 2;

    const uint ib = idx / 16u;
    const uint sub = (idx & 0xC) >> 2;
    const uint iqs = (idx & 0xF) * 2;
    const uint vui = uint(data_a[ib].qs[iqs]);
    const uint vui2 = uint(data_a[ib].qs[iqs+1]);

#ifdef USE_OCP_FP4
    const FLOAT_TYPE d = FLOAT_TYPE(ue4m3_from_bits(data_a[ib].d[sub]));
    const u8vec2 packed = u8vec2(vui, vui2);
    store_a(col, eff_row,     FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 0u)) * d);
    store_a(col, eff_row + 4, FLOAT_TYPEV2(bitcastExtractfe2m1EXT(packed, 4u)) * d);
#else
    const float d = ue4m3_to_fp32(data_a[ib].d[sub]) * 0.5;
    store_a(col, eff_row,     FLOAT_TYPEV2(kvalues_mxfp4[vui  & 0xF] * d,
                                            kvalues_mxfp4[vui2 & 0xF] * d));
    store_a(col, eff_row + 4, FLOAT_TYPEV2(kvalues_mxfp4[vui  >>  4] * d,
                                            kvalues_mxfp4[vui2 >>  4] * d));
#endif
#elif defined(DATA_A_F8_E4M3)
#if LOAD_VEC_A == 4
            if (ALIGNED != 0) {
                const uint idx = pos_a + src_col * p.stride_a / LOAD_VEC_A + row;
                const uint k_pair = row * LOAD_VEC_A / 2;
#if defined(FLOAT16)
                FLOAT_TYPEV4 aa = FLOAT_TYPEV4(e4m3_to_f16(data_a[idx]));
#else
                FLOAT_TYPEV4 aa = FLOAT_TYPEV4(e4m3_to_fp32(data_a[idx]));
#endif
                store_a(col, k_pair,     aa.xy);
                store_a(col, k_pair + 1, aa.zw);
                return;
            }
#endif
            const uint idx = pos_a + src_col * p.stride_a + row * 2;
#if defined(FLOAT16)
            if (idx_m < p.M && block + row * 2 + 1 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_f16(data_a_scalar[idx], data_a_scalar[idx + 1])));
            } else if (idx_m < p.M && block + row * 2 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_f16(data_a_scalar[idx]), 0.0f));
#else
            if (idx_m < p.M && block + row * 2 + 1 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_fp32(data_a_scalar[idx]),
                                               e4m3_to_fp32(data_a_scalar[idx + 1])));
            } else if (idx_m < p.M && block + row * 2 < end_k) {
                store_a(col, row, FLOAT_TYPEV2(e4m3_to_fp32(data_a_scalar[idx]), 0.0f));
#endif
            } else {
                store_a(col, row, FLOAT_TYPEV2(0.0f));
            }
#else
    if (MmTypeA == GGML_TYPE_Q4_0) {
        const uint k_pair = ((row >> 2u) << 4u) + ((row & 3u) << 1u);
        if (ALIGNED != 0 || block + ((row >> 2u) << 5u) < end_k) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

            const uint ib = idx / 4;
            const uint iqs = idx & 0x03;

            const float d = float(a_q4_0_p16.data[ib].d);
            const uint vui = uint(a_q4_0_p16.data[ib].qs[2*iqs]) | (uint(a_q4_0_p16.data[ib].qs[2*iqs + 1]) << 16);
            const vec4 v0 = (vec4(unpack8(vui & 0x0F0F0F0F)) - 8.0f) * d;
            const vec4 v1 = (vec4(unpack8((vui >> 4) & 0x0F0F0F0F)) - 8.0f) * d;

            store_a(col, k_pair, FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));
        } else {
            store_a(col, k_pair, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(0.0f));
        }
    } else if (MmTypeA == GGML_TYPE_Q4_0_SB8) {
        if (MM_WIDE_P16) {
            const uint k_pair = ((row >> 1u) << 4u) + ((row & 1u) << 2u);
            if (ALIGNED != 0 || block + ((row >> 1u) << 5u) < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
                const uint ib  = idx >> 1u;
                const uint iqs = idx & 1u;
                const uint sb  = ib >> 3u;
                const uint blk = ib & 7u;

                const uvec2 q2 = a_q4_0_sb8.data[sb].qs[(blk << 1u) | iqs];
#ifdef FLOAT16
                const f16vec2 dv = f16vec2(a_q4_0_sb8.data[sb].d[blk]);
                const f16vec2 c1032 = f16vec2(1032.0);
                const f16vec2 c72 = f16vec2(72.0);
                const uint x0 = q2.x;
                const uint x1 = q2.x >> 16u;
                const uint y0 = q2.y;
                const uint y1 = q2.y >> 16u;
                store_a(col, k_pair,       (unpackFloat2x16(((x0 & 0x000Fu) | ((x0 & 0x0F00u) << 8u)) | 0x64006400u) - c1032) * dv);
                store_a(col, k_pair + 1u,  (unpackFloat2x16(((x1 & 0x000Fu) | ((x1 & 0x0F00u) << 8u)) | 0x64006400u) - c1032) * dv);
                store_a(col, k_pair + 2u,  (unpackFloat2x16(((y0 & 0x000Fu) | ((y0 & 0x0F00u) << 8u)) | 0x64006400u) - c1032) * dv);
                store_a(col, k_pair + 3u,  (unpackFloat2x16(((y1 & 0x000Fu) | ((y1 & 0x0F00u) << 8u)) | 0x64006400u) - c1032) * dv);
                store_a(col, k_pair + 8u,  (unpackFloat2x16(((x0 & 0x00F0u) | ((x0 & 0xF000u) << 8u)) | 0x54005400u) - c72) * dv);
                store_a(col, k_pair + 9u,  (unpackFloat2x16(((x1 & 0x00F0u) | ((x1 & 0xF000u) << 8u)) | 0x54005400u) - c72) * dv);
                store_a(col, k_pair + 10u, (unpackFloat2x16(((y0 & 0x00F0u) | ((y0 & 0xF000u) << 8u)) | 0x54005400u) - c72) * dv);
                store_a(col, k_pair + 11u, (unpackFloat2x16(((y1 & 0x00F0u) | ((y1 & 0xF000u) << 8u)) | 0x54005400u) - c72) * dv);
#else
                const float d = float(a_q4_0_sb8.data[sb].d[blk]);
                const uvec4 v0l = unpack8( q2.x        & 0x0F0F0F0Fu);
                const uvec4 v1l = unpack8( q2.y        & 0x0F0F0F0Fu);
                const uvec4 v0h = unpack8((q2.x >> 4u) & 0x0F0F0F0Fu);
                const uvec4 v1h = unpack8((q2.y >> 4u) & 0x0F0F0F0Fu);
                const vec4 f0l = (vec4(v0l) - 8.0f) * d;
                const vec4 f1l = (vec4(v1l) - 8.0f) * d;
                const vec4 f0h = (vec4(v0h) - 8.0f) * d;
                const vec4 f1h = (vec4(v1h) - 8.0f) * d;
                store_a(col, k_pair,       FLOAT_TYPEV2(f0l.xy));
                store_a(col, k_pair + 1u,  FLOAT_TYPEV2(f0l.zw));
                store_a(col, k_pair + 2u,  FLOAT_TYPEV2(f1l.xy));
                store_a(col, k_pair + 3u,  FLOAT_TYPEV2(f1l.zw));
                store_a(col, k_pair + 8u,  FLOAT_TYPEV2(f0h.xy));
                store_a(col, k_pair + 9u,  FLOAT_TYPEV2(f0h.zw));
                store_a(col, k_pair + 10u, FLOAT_TYPEV2(f1h.xy));
                store_a(col, k_pair + 11u, FLOAT_TYPEV2(f1h.zw));
#endif
            } else {
                store_a(col, k_pair,       FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 2u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 3u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 8u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 9u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 10u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 11u, FLOAT_TYPEV2(0.0f));
            }
        } else {
            const uint k_pair = ((row >> 2u) << 4u) + ((row & 3u) << 1u);
            if (ALIGNED != 0 || block + ((row >> 2u) << 5u) < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
                const uint ib  = idx >> 2u;
                const uint iqs = idx & 3u;
                const uint sb  = ib >> 3u;
                const uint blk = ib & 7u;

                const uint x = a_q4_0_sb8_u32.data[sb].qs[(blk << 2u) | iqs];
#ifdef FLOAT16
                const f16vec2 dv = f16vec2(a_q4_0_sb8_u32.data[sb].d[blk]);
                const f16vec2 c1032 = f16vec2(1032.0);
                const f16vec2 c72 = f16vec2(72.0);
                const uint x0 = x;
                const uint x1 = x >> 16u;
                store_a(col, k_pair,      (unpackFloat2x16(((x0 & 0x000Fu) | ((x0 & 0x0F00u) << 8u)) | 0x64006400u) - c1032) * dv);
                store_a(col, k_pair + 1u, (unpackFloat2x16(((x1 & 0x000Fu) | ((x1 & 0x0F00u) << 8u)) | 0x64006400u) - c1032) * dv);
                store_a(col, k_pair + 8u, (unpackFloat2x16(((x0 & 0x00F0u) | ((x0 & 0xF000u) << 8u)) | 0x54005400u) - c72) * dv);
                store_a(col, k_pair + 9u, (unpackFloat2x16(((x1 & 0x00F0u) | ((x1 & 0xF000u) << 8u)) | 0x54005400u) - c72) * dv);
#else
                const float d = float(a_q4_0_sb8_u32.data[sb].d[blk]);
                const vec4 f0l = (vec4(unpack8( x        & 0x0F0F0F0Fu)) - 8.0f) * d;
                const vec4 f0h = (vec4(unpack8((x >> 4u) & 0x0F0F0F0Fu)) - 8.0f) * d;
                store_a(col, k_pair,      FLOAT_TYPEV2(f0l.xy));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(f0l.zw));
                store_a(col, k_pair + 8u, FLOAT_TYPEV2(f0h.xy));
                store_a(col, k_pair + 9u, FLOAT_TYPEV2(f0h.zw));
#endif
            } else {
                store_a(col, k_pair,      FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 8u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 9u, FLOAT_TYPEV2(0.0f));
            }
        }
    } else if (MmTypeA == GGML_TYPE_MXFP4_SB16) {
        if (MM_WIDE_P16) {
            const uint k_pair = ((row >> 1u) << 4u) + ((row & 1u) << 2u);
            if (ALIGNED != 0 || block + ((row >> 1u) << 5u) < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
                const uint ib  = idx >> 1u;
                const uint iqs = idx & 1u;
                const uint sb  = ib >> 4u;
                const uint blk = ib & 15u;

                const uvec2 q2 = a_mxfp4_sb16.data[sb].qs[(blk << 1u) | iqs];
                const float d = e8m0_to_fp32(a_mxfp4_sb16.data[sb].e[blk]) * 0.5;
                const uint x = q2.x;
                const uint y = q2.y;
                store_a(col, k_pair,       FLOAT_TYPEV2(mxfp4_nib_val(x & 0xFu) * d,          mxfp4_nib_val((x >> 8u) & 0xFu) * d));
                store_a(col, k_pair + 1u,  FLOAT_TYPEV2(mxfp4_nib_val((x >> 16u) & 0xFu) * d, mxfp4_nib_val((x >> 24u) & 0xFu) * d));
                store_a(col, k_pair + 2u,  FLOAT_TYPEV2(mxfp4_nib_val(y & 0xFu) * d,          mxfp4_nib_val((y >> 8u) & 0xFu) * d));
                store_a(col, k_pair + 3u,  FLOAT_TYPEV2(mxfp4_nib_val((y >> 16u) & 0xFu) * d, mxfp4_nib_val((y >> 24u) & 0xFu) * d));
                store_a(col, k_pair + 8u,  FLOAT_TYPEV2(mxfp4_nib_val((x >> 4u) & 0xFu) * d,  mxfp4_nib_val((x >> 12u) & 0xFu) * d));
                store_a(col, k_pair + 9u,  FLOAT_TYPEV2(mxfp4_nib_val((x >> 20u) & 0xFu) * d, mxfp4_nib_val(x >> 28u) * d));
                store_a(col, k_pair + 10u, FLOAT_TYPEV2(mxfp4_nib_val((y >> 4u) & 0xFu) * d,  mxfp4_nib_val((y >> 12u) & 0xFu) * d));
                store_a(col, k_pair + 11u, FLOAT_TYPEV2(mxfp4_nib_val((y >> 20u) & 0xFu) * d, mxfp4_nib_val(y >> 28u) * d));
            } else {
                store_a(col, k_pair,       FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 2u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 3u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 8u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 9u,  FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 10u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 11u, FLOAT_TYPEV2(0.0f));
            }
        } else {
            const uint k_pair = ((row >> 2u) << 4u) + ((row & 3u) << 1u);
            if (ALIGNED != 0 || block + ((row >> 2u) << 5u) < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
                const uint ib  = idx >> 2u;
                const uint iqs = idx & 3u;
                const uint sb  = ib >> 4u;
                const uint blk = ib & 15u;

                const uint x = a_mxfp4_sb16_u32.data[sb].qs[(blk << 2u) | iqs];
                const float d = e8m0_to_fp32(a_mxfp4_sb16_u32.data[sb].e[blk]) * 0.5;
                store_a(col, k_pair,      FLOAT_TYPEV2(mxfp4_nib_val(x & 0xFu) * d,          mxfp4_nib_val((x >> 8u) & 0xFu) * d));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(mxfp4_nib_val((x >> 16u) & 0xFu) * d, mxfp4_nib_val((x >> 24u) & 0xFu) * d));
                store_a(col, k_pair + 8u, FLOAT_TYPEV2(mxfp4_nib_val((x >> 4u) & 0xFu) * d,  mxfp4_nib_val((x >> 12u) & 0xFu) * d));
                store_a(col, k_pair + 9u, FLOAT_TYPEV2(mxfp4_nib_val((x >> 20u) & 0xFu) * d, mxfp4_nib_val(x >> 28u) * d));
            } else {
                store_a(col, k_pair,      FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 8u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 9u, FLOAT_TYPEV2(0.0f));
            }
        }
    } else if (MmTypeA == GGML_TYPE_Q4_1) {
        const uint k_pair = ((row >> 2u) << 4u) + ((row & 3u) << 1u);
        if (ALIGNED != 0 || block + ((row >> 2u) << 5u) < end_k) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

            const uint ib = idx / 4;
            const uint iqs = idx & 0x03;

            const vec2 dm = vec2(a_q4_1_p32.data[ib].dm);
            const uint vui = a_q4_1_p32.data[ib].qs[iqs];
            const vec4 v0 = vec4(unpack8(vui & 0x0F0F0F0F)) * dm.x + dm.y;
            const vec4 v1 = vec4(unpack8((vui >> 4) & 0x0F0F0F0F)) * dm.x + dm.y;

            store_a(col, k_pair, FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.zw));
        } else {
            store_a(col, k_pair, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(0.0f));
        }
    } else if (MmTypeA == GGML_TYPE_Q5_0) {
        if (MM_WIDE_P16) {
            const uint k_pair = ((row >> 2u) << 4u) + ((row & 3u) << 1u);
            if (ALIGNED != 0 || block + ((row >> 2u) << 5u) < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

                const uint ib = idx >> 2u;
                const uint iqs = idx & 3u;

                const float d = float(a_q5_0_p16.data[ib].d);
                const uint uint_qh = (uint(a_q5_0_p16.data[ib].qh[1]) << 16u) | uint(a_q5_0_p16.data[ib].qh[0]);
                const uvec2 qh0 = uvec2(((uint_qh >> (4u * iqs     )) << 4u) & 0x10u, (uint_qh >> (4u * iqs + 12u)) & 0x10u);
                const uvec2 qh1 = uvec2(((uint_qh >> (4u * iqs + 1u)) << 4u) & 0x10u, (uint_qh >> (4u * iqs + 13u)) & 0x10u);
                const uvec2 qh2 = uvec2(((uint_qh >> (4u * iqs + 2u)) << 4u) & 0x10u, (uint_qh >> (4u * iqs + 14u)) & 0x10u);
                const uvec2 qh3 = uvec2(((uint_qh >> (4u * iqs + 3u)) << 4u) & 0x10u, (uint_qh >> (4u * iqs + 15u)) & 0x10u);

                const uint vui = uint(a_q5_0_p16.data[ib].qs[2u * iqs]) | (uint(a_q5_0_p16.data[ib].qs[2u * iqs + 1u]) << 16u);
                const vec4 v0 = (vec4((vui & 0xFu) | qh0.x, ((vui >> 4u) & 0xFu) | qh0.y, ((vui >> 8u) & 0xFu) | qh1.x, ((vui >> 12u) & 0xFu) | qh1.y) - 16.0f) * d;
                const vec4 v1 = (vec4(((vui >> 16u) & 0xFu) | qh2.x, ((vui >> 20u) & 0xFu) | qh2.y, ((vui >> 24u) & 0xFu) | qh3.x, (vui >> 28u) | qh3.y) - 16.0f) * d;

                store_a(col, k_pair,      FLOAT_TYPEV2(v0.xz));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(v1.xz));
                store_a(col, k_pair + 8u, FLOAT_TYPEV2(v0.yw));
                store_a(col, k_pair + 9u, FLOAT_TYPEV2(v1.yw));
            } else {
                store_a(col, k_pair,      FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 8u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 9u, FLOAT_TYPEV2(0.0f));
            }
        } else {
            const uint k_pair = ((row >> 3u) << 4u) + (row & 7u);
            if (ALIGNED != 0 || block + ((row >> 3u) << 5u) < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

                const uint ib = idx / 8;
                const uint iqs = idx & 0x07;

                const float d = float(a_q5_0_p16.data[ib].d);
                const uint uint_qh = uint(a_q5_0_p16.data[ib].qh[1]) << 16 | uint(a_q5_0_p16.data[ib].qh[0]);
                const ivec2 qh0 = ivec2(((uint_qh >> 2*iqs) << 4) & 0x10, (uint_qh >> (2*iqs + 12)) & 0x10);
                const ivec2 qh1 = ivec2(((uint_qh >> (2*iqs + 1)) << 4) & 0x10, (uint_qh >> (2*iqs + 13)) & 0x10);

                const uint vui = uint(a_q5_0_p16.data[ib].qs[iqs]);
                const vec4 v = (vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y) - 16.0f) * d;

                store_a(col, k_pair, FLOAT_TYPEV2(v.xz));
                store_a(col, k_pair + 8, FLOAT_TYPEV2(v.yw));
            } else {
                store_a(col, k_pair, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 8, FLOAT_TYPEV2(0.0f));
            }
        }
    } else if (MmTypeA == GGML_TYPE_Q5_1) {
        const uint k_pair = ((row >> 2u) << 4u) + ((row & 3u) << 1u);
        if (ALIGNED != 0 || block + ((row >> 2u) << 5u) < end_k) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

            const uint ib = idx / 4;
            const uint iqs = idx & 0x03;

            const vec2 dm = vec2(a_q5_1_p32.data[ib].dm);
            const uint uint_qh = a_q5_1_p32.data[ib].qh;
            const uvec2 qh0 = uvec2(((uint_qh >> 4*iqs) << 4) & 0x10, (uint_qh >> (4*iqs + 12)) & 0x10);
            const uvec2 qh1 = uvec2(((uint_qh >> (4*iqs + 1)) << 4) & 0x10, (uint_qh >> (4*iqs + 13)) & 0x10);
            const uvec2 qh2 = uvec2(((uint_qh >> (4*iqs + 2)) << 4) & 0x10, (uint_qh >> (4*iqs + 14)) & 0x10);
            const uvec2 qh3 = uvec2(((uint_qh >> (4*iqs + 3)) << 4) & 0x10, (uint_qh >> (4*iqs + 15)) & 0x10);

            const uint vui = a_q5_1_p32.data[ib].qs[iqs];
            const vec4 v0 = vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, ((vui >> 12) & 0xF) | qh1.y) * dm.x + dm.y;
            const vec4 v1 = vec4(((vui >> 16) & 0xF) | qh2.x, ((vui >> 20) & 0xF) | qh2.y, ((vui >> 24) & 0xF) | qh3.x, ((vui >> 28) & 0xF) | qh3.y) * dm.x + dm.y;

            store_a(col, k_pair, FLOAT_TYPEV2(v0.xz));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(v1.xz));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(v0.yw));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(v1.yw));
        } else {
            store_a(col, k_pair, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 1, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 8, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 9, FLOAT_TYPEV2(0.0f));
        }
    } else if (MmTypeA == GGML_TYPE_Q8_0) {
        if (MM_WIDE_P16) {
            const uint k_pair = row * 4u;
            if (ALIGNED != 0 || block + row * 8u < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
                const uint ib = idx >> 2u;
                const uint iqs = idx & 3u;
                const uint qs_base = iqs << 2u;

                const FLOAT_TYPE d = FLOAT_TYPE(a_q8_0_p16.data[ib].d);
#ifdef FLOAT16
                const f16vec2 dv = f16vec2(d);
                const f16vec2 c1152 = f16vec2(1152.0);
                const uint p0 = uint(uint16_t(a_q8_0_p16.data[ib].qs[qs_base     ])) ^ 0x8080u;
                const uint p1 = uint(uint16_t(a_q8_0_p16.data[ib].qs[qs_base + 1u])) ^ 0x8080u;
                store_a(col, k_pair,      (unpackFloat2x16(((p0 & 0x00FFu) | ((p0 & 0xFF00u) << 8u)) | 0x64006400u) - c1152) * dv);
                store_a(col, k_pair + 1u, (unpackFloat2x16(((p1 & 0x00FFu) | ((p1 & 0xFF00u) << 8u)) | 0x64006400u) - c1152) * dv);
                const uint p2 = uint(uint16_t(a_q8_0_p16.data[ib].qs[qs_base + 2u])) ^ 0x8080u;
                const uint p3 = uint(uint16_t(a_q8_0_p16.data[ib].qs[qs_base + 3u])) ^ 0x8080u;
                store_a(col, k_pair + 2u, (unpackFloat2x16(((p2 & 0x00FFu) | ((p2 & 0xFF00u) << 8u)) | 0x64006400u) - c1152) * dv);
                store_a(col, k_pair + 3u, (unpackFloat2x16(((p3 & 0x00FFu) | ((p3 & 0xFF00u) << 8u)) | 0x64006400u) - c1152) * dv);
#else
                const i8vec4 q0 = unpack8(pack32(i16vec2(a_q8_0_p16.data[ib].qs[qs_base     ],
                                                          a_q8_0_p16.data[ib].qs[qs_base + 1u])));
                const i8vec4 q1 = unpack8(pack32(i16vec2(a_q8_0_p16.data[ib].qs[qs_base + 2u],
                                                          a_q8_0_p16.data[ib].qs[qs_base + 3u])));
                store_a(col, k_pair,      FLOAT_TYPEV2(q0.xy) * d);
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(q0.zw) * d);
                store_a(col, k_pair + 2u, FLOAT_TYPEV2(q1.xy) * d);
                store_a(col, k_pair + 3u, FLOAT_TYPEV2(q1.zw) * d);
#endif
            } else {
                store_a(col, k_pair,      FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 2u, FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 3u, FLOAT_TYPEV2(0.0f));
            }
        } else {
            const uint k_pair = row * mm_load_vec_a() / 2;
            if (ALIGNED != 0 || block + row * 4u < end_k) {
                const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
                const uint ib = idx / 8;
                const uint iqs = idx & 0x07;

                const FLOAT_TYPE d = FLOAT_TYPE(a_q8_0_p16.data[ib].d);
#ifdef FLOAT16
                const uint p0 = uint(uint16_t(a_q8_0_p16.data[ib].qs[2*iqs    ])) ^ 0x8080u;
                const uint p1 = uint(uint16_t(a_q8_0_p16.data[ib].qs[2*iqs + 1])) ^ 0x8080u;
                const f16vec2 q01 = unpackFloat2x16(((p0 & 0x00FFu) | ((p0 & 0xFF00u) << 8u)) | 0x64006400u) - f16vec2(1152.0);
                const f16vec2 q23 = unpackFloat2x16(((p1 & 0x00FFu) | ((p1 & 0xFF00u) << 8u)) | 0x64006400u) - f16vec2(1152.0);
                store_a(col, k_pair,     q01 * d);
                store_a(col, k_pair + 1, q23 * d);
#else
                const i8vec4 q = unpack8(pack32(i16vec2(a_q8_0_p16.data[ib].qs[2*iqs],
                                                        a_q8_0_p16.data[ib].qs[2*iqs + 1])));
                store_a(col, k_pair,     FLOAT_TYPEV2(q.xy) * d);
                store_a(col, k_pair + 1, FLOAT_TYPEV2(q.zw) * d);
#endif
            } else {
                store_a(col, k_pair,     FLOAT_TYPEV2(0.0f));
                store_a(col, k_pair + 1, FLOAT_TYPEV2(0.0f));
            }
        }
    } else if (MmTypeA == GGML_TYPE_Q8_0_SB8) {
        const uint k_pair = row * 4u;
        if (ALIGNED != 0 || block + row * 8u < end_k) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint ib  = idx >> 2u;
            const uint iqs = idx & 3u;
            const uint sb  = ib >> 3u;
            const uint blk = ib & 7u;

            const uvec2 q2 = a_q8_0_sb8.data[sb].qs[(blk << 2u) | iqs];
            const FLOAT_TYPE d = FLOAT_TYPE(a_q8_0_sb8.data[sb].d[blk]);
#ifdef FLOAT16
            const f16vec2 dv = f16vec2(d);
            const f16vec2 c1152 = f16vec2(1152.0);
            const uint p0 = q2.x ^ 0x80808080u;
            const uint p1 = q2.y ^ 0x80808080u;
            store_a(col, k_pair,      (unpackFloat2x16(((p0 & 0x00FFu) | ((p0 & 0xFF00u) << 8u)) | 0x64006400u) - c1152) * dv);
            store_a(col, k_pair + 1u, (unpackFloat2x16((((p0 >> 16u) & 0x00FFu) | ((p0 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1152) * dv);
            store_a(col, k_pair + 2u, (unpackFloat2x16(((p1 & 0x00FFu) | ((p1 & 0xFF00u) << 8u)) | 0x64006400u) - c1152) * dv);
            store_a(col, k_pair + 3u, (unpackFloat2x16((((p1 >> 16u) & 0x00FFu) | ((p1 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1152) * dv);
#else
            const i8vec4 q0 = unpack8(int(q2.x));
            const i8vec4 q1 = unpack8(int(q2.y));
            store_a(col, k_pair,      FLOAT_TYPEV2(q0.xy) * d);
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(q0.zw) * d);
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(q1.xy) * d);
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(q1.zw) * d);
#endif
        } else {
            store_a(col, k_pair,      FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(0.0f));
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(0.0f));
        }
    } else if (MmTypeA == GGML_TYPE_Q1_0) {
        const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib = idx / 16;
        const uint iqs = idx & 0xfu;

        const FLOAT_TYPE d  = FLOAT_TYPE(a_q1_0_p16.data[ib].d);
        const uint bits = uint(a_q1_0_p16.data[ib].qs[iqs / 2]) >> (8 * (iqs & 1));

#ifdef FLOAT16
        const uint dd = packFloat2x16(f16vec2(d, d));
        const uint nb = ~bits;
        store_a(col, k_pair,     unpackFloat2x16(dd ^ (((nb & 0x01u) << 15u) | ((nb & 0x02u) << 30u))));
        store_a(col, k_pair + 1, unpackFloat2x16(dd ^ (((nb & 0x04u) << 13u) | ((nb & 0x08u) << 28u))));
        store_a(col, k_pair + 2, unpackFloat2x16(dd ^ (((nb & 0x10u) << 11u) | ((nb & 0x20u) << 26u))));
        store_a(col, k_pair + 3, unpackFloat2x16(dd ^ (((nb & 0x40u) <<  9u) | ((nb & 0x80u) << 24u))));
#else
        const FLOAT_TYPE nd = -d;
        store_a(col, k_pair,     FLOAT_TYPEV2((bits & 0x01u) != 0u ? d : nd, (bits & 0x02u) != 0u ? d : nd));
        store_a(col, k_pair + 1, FLOAT_TYPEV2((bits & 0x04u) != 0u ? d : nd, (bits & 0x08u) != 0u ? d : nd));
        store_a(col, k_pair + 2, FLOAT_TYPEV2((bits & 0x10u) != 0u ? d : nd, (bits & 0x20u) != 0u ? d : nd));
        store_a(col, k_pair + 3, FLOAT_TYPEV2((bits & 0x40u) != 0u ? d : nd, (bits & 0x80u) != 0u ? d : nd));
#endif
    } else if (MmTypeA == GGML_TYPE_Q1_0_SB8) {
        const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * mm_load_vec_a() / 2;

        const uint ib  = idx >> 3u;
        const uint iqs = idx & 7u;
        const uint sb  = ib >> 3u;
        const uint blk = ib & 7u;

        const FLOAT_TYPE d = FLOAT_TYPE(a_q1_0_sb8.data[sb].d[blk]);
        const uint bits    = uint(a_q1_0_sb8.data[sb].qs[(blk << 3u) | iqs]);

#ifdef FLOAT16
        const uint dd = packFloat2x16(f16vec2(d, d));
        const uint nb = ~bits;
        store_a(col, k_pair,     unpackFloat2x16(dd ^ (((nb & 0x0001u) << 15u) | ((nb & 0x0002u) << 30u))));
        store_a(col, k_pair + 1, unpackFloat2x16(dd ^ (((nb & 0x0004u) << 13u) | ((nb & 0x0008u) << 28u))));
        store_a(col, k_pair + 2, unpackFloat2x16(dd ^ (((nb & 0x0010u) << 11u) | ((nb & 0x0020u) << 26u))));
        store_a(col, k_pair + 3, unpackFloat2x16(dd ^ (((nb & 0x0040u) <<  9u) | ((nb & 0x0080u) << 24u))));
        store_a(col, k_pair + 4, unpackFloat2x16(dd ^ (((nb & 0x0100u) <<  7u) | ((nb & 0x0200u) << 22u))));
        store_a(col, k_pair + 5, unpackFloat2x16(dd ^ (((nb & 0x0400u) <<  5u) | ((nb & 0x0800u) << 20u))));
        store_a(col, k_pair + 6, unpackFloat2x16(dd ^ (((nb & 0x1000u) <<  3u) | ((nb & 0x2000u) << 18u))));
        store_a(col, k_pair + 7, unpackFloat2x16(dd ^ (((nb & 0x4000u) <<  1u) | ((nb & 0x8000u) << 16u))));
#else
        const FLOAT_TYPE nd = -d;
        store_a(col, k_pair,     FLOAT_TYPEV2((bits & 0x0001u) != 0u ? d : nd, (bits & 0x0002u) != 0u ? d : nd));
        store_a(col, k_pair + 1, FLOAT_TYPEV2((bits & 0x0004u) != 0u ? d : nd, (bits & 0x0008u) != 0u ? d : nd));
        store_a(col, k_pair + 2, FLOAT_TYPEV2((bits & 0x0010u) != 0u ? d : nd, (bits & 0x0020u) != 0u ? d : nd));
        store_a(col, k_pair + 3, FLOAT_TYPEV2((bits & 0x0040u) != 0u ? d : nd, (bits & 0x0080u) != 0u ? d : nd));
        store_a(col, k_pair + 4, FLOAT_TYPEV2((bits & 0x0100u) != 0u ? d : nd, (bits & 0x0200u) != 0u ? d : nd));
        store_a(col, k_pair + 5, FLOAT_TYPEV2((bits & 0x0400u) != 0u ? d : nd, (bits & 0x0800u) != 0u ? d : nd));
        store_a(col, k_pair + 6, FLOAT_TYPEV2((bits & 0x1000u) != 0u ? d : nd, (bits & 0x2000u) != 0u ? d : nd));
        store_a(col, k_pair + 7, FLOAT_TYPEV2((bits & 0x4000u) != 0u ? d : nd, (bits & 0x8000u) != 0u ? d : nd));
#endif
    } else if (MmTypeA == GGML_TYPE_Q2_0) {
        if (MM_WIDE_P16) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 4u;

            const uint ib = idx >> 3u;
            const uint iqs = idx & 7u;

            const FLOAT_TYPE d = FLOAT_TYPE(a_q2_0_p16.data[ib].d);
            const uint bits = uint(a_q2_0_p16.data[ib].qs[iqs]);

            store_a(col, k_pair,      d * (FLOAT_TYPEV2( bits         & 3u, (bits >>  2u) & 3u) - FLOAT_TYPEV2(1.0f)));
            store_a(col, k_pair + 1u, d * (FLOAT_TYPEV2((bits >>  4u) & 3u, (bits >>  6u) & 3u) - FLOAT_TYPEV2(1.0f)));
            store_a(col, k_pair + 2u, d * (FLOAT_TYPEV2((bits >>  8u) & 3u, (bits >> 10u) & 3u) - FLOAT_TYPEV2(1.0f)));
            store_a(col, k_pair + 3u, d * (FLOAT_TYPEV2((bits >> 12u) & 3u, (bits >> 14u) & 3u) - FLOAT_TYPEV2(1.0f)));
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * mm_load_vec_a() / 2;

            const uint ib = idx / 16;
            const uint iqs = idx & 0xfu;

            const FLOAT_TYPE d = FLOAT_TYPE(a_q2_0.data[ib].d);
            const uint bits = uint(a_q2_0.data[ib].qs[iqs]);

            store_a(col, k_pair, d * (FLOAT_TYPEV2(bits & 3u, (bits >> 2u) & 3u) - FLOAT_TYPEV2(1.0f)));
            store_a(col, k_pair + 1, d * (FLOAT_TYPEV2((bits >> 4u) & 3u, bits >> 6u) - FLOAT_TYPEV2(1.0f)));
        }
    } else if (MmTypeA == GGML_TYPE_Q2_K) {
        if (MM_WIDE_P16) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 4u;

            const uint ib = idx >> 5u;                      // 8 values per idx
            const uint j = idx & 31u;                       // 0..31

            const uint scalesi = j >> 1u;                   // 0..15
            const uint qsshift = ((j & 15u) >> 2u) << 1u;   // 0,2,4,6
            const uint qsi_u32 = ((j >> 4u) << 3u) | ((j & 3u) << 1u);

            const uint qw0 = (a_q2_k_p32.data[ib].qs[qsi_u32     ] >> qsshift) & 0x03030303u;
            const uint qw1 = (a_q2_k_p32.data[ib].qs[qsi_u32 + 1u] >> qsshift) & 0x03030303u;
            const uint scales = a_q2_k.data[ib].scales[scalesi];
            const vec2 dm = vec2(a_q2_k.data[ib].dm);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 d = f16vec2(dm.x * float(scales & 0xFu));
            const f16vec2 m = f16vec2(-dm.y * float(scales >> 4u));
            const f16vec2 c1024 = f16vec2(1024.0);
            store_a(col, k_pair,      fma(d, unpackFloat2x16(((qw0 & 0x00FFu) | ((qw0 & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
            store_a(col, k_pair + 1u, fma(d, unpackFloat2x16((((qw0 >> 16u) & 0x00FFu) | ((qw0 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
            store_a(col, k_pair + 2u, fma(d, unpackFloat2x16(((qw1 & 0x00FFu) | ((qw1 & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
            store_a(col, k_pair + 3u, fma(d, unpackFloat2x16((((qw1 >> 16u) & 0x00FFu) | ((qw1 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
#else
            const float d_s = dm.x * float(scales & 0xFu);
            const float m_s = -dm.y * float(scales >> 4u);
            const vec4 v0 = d_s * vec4(unpack8(qw0)) + m_s;
            const vec4 v1 = d_s * vec4(unpack8(qw1)) + m_s;
            store_a(col, k_pair,      FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(v1.zw));
#endif
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 2u;

            const uint ib = idx >> 6u;                      // 4 values per idx
            const uint iqs = idx & 63u;                     // 0..63

            const uint scalesi = iqs >> 2u;                 // 0..15
            const uint qsshift = ((iqs & 31u) >> 3u) << 1u; // 0,2,4,6
            const uint qsi_u32 = ((iqs >> 5u) << 3u) | (iqs & 7u);

            const uint qw = (a_q2_k_p32.data[ib].qs[qsi_u32] >> qsshift) & 0x03030303u;
            const uint scales = a_q2_k.data[ib].scales[scalesi];
            const vec2 dm = vec2(a_q2_k.data[ib].dm);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 d = f16vec2(dm.x * float(scales & 0xFu));
            const f16vec2 m = f16vec2(-dm.y * float(scales >> 4u));
            const f16vec2 c1024 = f16vec2(1024.0);
            store_a(col, k_pair,      fma(d, unpackFloat2x16(((qw & 0x00FFu) | ((qw & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
            store_a(col, k_pair + 1u, fma(d, unpackFloat2x16((((qw >> 16u) & 0x00FFu) | ((qw >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
#else
            const float d_s = dm.x * float(scales & 0xFu);
            const float m_s = -dm.y * float(scales >> 4u);
            const vec4 v = d_s * vec4(unpack8(qw)) + m_s;
            store_a(col, k_pair,      FLOAT_TYPEV2(v.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(v.zw));
#endif
        }
    } else if (MmTypeA == GGML_TYPE_Q2_K_SB4) {
        if (MM_WIDE_P16) {
            // 16 weights/idx = exactly one Q2_K scale group (16 idx per 256-weight block); one 128-bit qs load.
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 8u;

            const uint ib = idx >> 4u;                      // 16 values per idx
            const uint j = idx & 15u;                       // scale group 0..15

            const uint qsshift = ((j >> 1u) & 3u) << 1u;    // 0,2,4,6

            const uint sb = ib >> 2u;
            const uint bi = ib & 3u;
            const uint sb_u32 = sb * 84u;
            const uint body_u32 = sb_u32 + bi * 20u;

            // body = scales[16] (1 x uvec4) + qs[64] (4 x uvec4): qs uvec4 index = 1 + n*2 + half
            const uvec4 qs_v = a_q2_k_sb4_u128.data[sb * 21u + bi * 5u + 1u + ((j >> 3u) << 1u) + (j & 1u)];
            const uvec4 qw = (qs_v >> qsshift) & 0x03030303u;
            const uint scales = (a_q2_k_sb4_u32.data[body_u32 + (j >> 2u)] >> ((j & 3u) << 3u)) & 0xFFu;
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            // Zero-i2f FP16 scale unpack: 0x5400 gives 64.0 + nibble/16.0 (exact power of 2).
            const f16vec2 dm_h = a_q2_k_sb4_f16v2.data[sb_u32 + 80u + bi] * f16vec2(16.0, -16.0);
            const f16vec2 sm_h = unpackFloat2x16(((scales & 0x0Fu) | ((scales & 0xF0u) << 12u)) | 0x54005400u) - f16vec2(64.0);
            const f16vec2 d = f16vec2(dm_h.x * sm_h.x);
            const f16vec2 m = f16vec2(dm_h.y * sm_h.y);
            const f16vec2 c1024 = f16vec2(1024.0);
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                const uint w = qw[i];
                store_a(col, k_pair + 2u * i,      fma(d, unpackFloat2x16(((w & 0x00FFu) | ((w & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
                store_a(col, k_pair + 2u * i + 1u, fma(d, unpackFloat2x16((((w >> 16u) & 0x00FFu) | ((w >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
            }
#else
            const vec2 dm = vec2(a_q2_k_sb4_f16v2.data[sb_u32 + 80u + bi]);
            const float d_s = dm.x * float(scales & 0xFu);
            const float m_s = -dm.y * float(scales >> 4u);
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                const vec4 v = d_s * vec4(unpack8(qw[i])) + m_s;
                store_a(col, k_pair + 2u * i,      FLOAT_TYPEV2(v.xy));
                store_a(col, k_pair + 2u * i + 1u, FLOAT_TYPEV2(v.zw));
            }
#endif
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 2u;

            const uint ib = idx >> 6u;                      // 4 values per idx
            const uint iqs = idx & 63u;                     // 0..63

            const uint scalesi = iqs >> 2u;                 // 0..15
            const uint qsshift = ((iqs & 31u) >> 3u) << 1u; // 0,2,4,6
            const uint qsi_u32 = ((iqs >> 5u) << 3u) | (iqs & 7u);

            const uint sb = ib >> 2u;
            const uint bi = ib & 3u;
            const uint sb_u32 = sb * 84u;
            const uint body_u32 = sb_u32 + bi * 20u;

            const uint qw = (a_q2_k_sb4_u32.data[body_u32 + 4u + qsi_u32] >> qsshift) & 0x03030303u;
            const uint scales = (a_q2_k_sb4_u32.data[body_u32 + (scalesi >> 2u)] >> ((scalesi & 3u) << 3u)) & 0xFFu;
            const vec2 dm = vec2(a_q2_k_sb4_f16v2.data[sb_u32 + 80u + bi]);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 d = f16vec2(dm.x * float(scales & 0xFu));
            const f16vec2 m = f16vec2(-dm.y * float(scales >> 4u));
            const f16vec2 c1024 = f16vec2(1024.0);
            store_a(col, k_pair,      fma(d, unpackFloat2x16(((qw & 0x00FFu) | ((qw & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
            store_a(col, k_pair + 1u, fma(d, unpackFloat2x16((((qw >> 16u) & 0x00FFu) | ((qw >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
#else
            const float d_s = dm.x * float(scales & 0xFu);
            const float m_s = -dm.y * float(scales >> 4u);
            const vec4 v = d_s * vec4(unpack8(qw)) + m_s;
            store_a(col, k_pair,      FLOAT_TYPEV2(v.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(v.zw));
#endif
        }
    } else if (MmTypeA == GGML_TYPE_Q3_K) {
        if (MM_WIDE_P16) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 4u;

            const uint ib = idx >> 5u;                      // 8 values per idx
            const uint j = idx & 31u;                       // 0..31

            const uint n = j >> 4u;                         // 0,1
            const uint halfsplit = (j >> 2u) & 3u;          // 0,1,2,3
            const uint qsshift = halfsplit << 1u;           // 0,2,4,6
            const uint hmshift = (n << 2u) | halfsplit;     // 0..7
            const uint is = j >> 1u;                        // 0..15
            const uint qsi_h = (n << 4u) | ((j & 3u) << 2u);
            const uint hmi_h = (j & 3u) << 2u;

            const int8_t us = int8_t(((a_q3_k.data[ib].scales[is & 7u] >> ((is >> 3u) << 2u)) & 0xFu)
                                    | (((a_q3_k.data[ib].scales[8u + (is & 3u)] >> ((is >> 2u) << 1u)) & 3u) << 4u));
            const float dl = float(a_q3_k.data[ib].d) * float(us - 32);

            const uint qs0 = (pack32(u16vec2(a_q3_k_p16.data[ib].qs[qsi_h     ], a_q3_k_p16.data[ib].qs[qsi_h + 1u])) >> qsshift) & 0x03030303u;
            const uint qs1 = (pack32(u16vec2(a_q3_k_p16.data[ib].qs[qsi_h + 2u], a_q3_k_p16.data[ib].qs[qsi_h + 3u])) >> qsshift) & 0x03030303u;
            const uint hm0 = ((pack32(u16vec2(a_q3_k_p16.data[ib].hmask[hmi_h     ], a_q3_k_p16.data[ib].hmask[hmi_h + 1u])) >> hmshift) & 0x01010101u) << 2u;
            const uint hm1 = ((pack32(u16vec2(a_q3_k_p16.data[ib].hmask[hmi_h + 2u], a_q3_k_p16.data[ib].hmask[hmi_h + 3u])) >> hmshift) & 0x01010101u) << 2u;
            const uint qb0 = qs0 | hm0;
            const uint qb1 = qs1 | hm1;
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 dlv = f16vec2(dl);
            const f16vec2 c1028 = f16vec2(1028.0);
            store_a(col, k_pair,      (unpackFloat2x16(((qb0 & 0x00FFu) | ((qb0 & 0xFF00u) << 8u)) | 0x64006400u) - c1028) * dlv);
            store_a(col, k_pair + 1u, (unpackFloat2x16((((qb0 >> 16u) & 0x00FFu) | ((qb0 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1028) * dlv);
            store_a(col, k_pair + 2u, (unpackFloat2x16(((qb1 & 0x00FFu) | ((qb1 & 0xFF00u) << 8u)) | 0x64006400u) - c1028) * dlv);
            store_a(col, k_pair + 3u, (unpackFloat2x16((((qb1 >> 16u) & 0x00FFu) | ((qb1 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1028) * dlv);
#else
            const vec4 v0 = (vec4(unpack8(qb0)) - 4.0f) * dl;
            const vec4 v1 = (vec4(unpack8(qb1)) - 4.0f) * dl;
            store_a(col, k_pair,      FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(v1.zw));
#endif
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * mm_load_vec_a() / 2;

            const uint ib = idx / 128;                   // 2 values per idx
            const uint iqs = idx % 128;                  // 0..127

            const uint n = iqs / 64;                     // 0,1
            const uint qsi = n * 32 + (iqs % 16) * 2;    // 0,2,4..62
            const uint hmi =          (iqs % 16) * 2;    // 0,2,4..30
            const uint is = iqs / 8;                     // 0..15
            const uint halfsplit = ((iqs % 64) / 16);    // 0,1,2,3
            const uint qsshift = halfsplit * 2;          // 0,2,4,6

            const int8_t us = int8_t(((a_q3_k.data[ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                                    | (((a_q3_k.data[ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
            const float dl = float(a_q3_k.data[ib].d) * float(us - 32);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const uint qbits = (uint(a_q3_k_p16.data[ib].qs[qsi / 2]) >> qsshift) & 0x0303u;
            const uint hbits = ((uint(a_q3_k_p16.data[ib].hmask[hmi / 2]) >> (4 * n + halfsplit)) & 0x0101u) << 2u;
            const uint qb = qbits | hbits; // q + 4*hm_bit -> in [0..7], subtract 4 => q - 4*(hm==0)
            const f16vec2 qv = unpackFloat2x16(((qb & 0x00FFu) | ((qb & 0xFF00u) << 8u)) | 0x64006400u) - f16vec2(1028.0);
            store_a(col, k_pair, f16vec2(dl) * qv);
#else
            const vec2 qs = vec2(unpack8((uint(a_q3_k_p16.data[ib].qs[qsi / 2]) >> qsshift) & 0x0303).xy);
            const vec2 hm = vec2(unpack8(((uint(a_q3_k_p16.data[ib].hmask[hmi / 2]) >> (4 * n + halfsplit)) & 0x0101 ^ 0x0101) << 2).xy);

            store_a(col, k_pair, FLOAT_TYPEV2(dl * (qs.x - hm.x),
                                            dl * (qs.y - hm.y)));
#endif
        }
    } else if (MmTypeA == GGML_TYPE_Q3_K_SB8) {
        if (MM_WIDE_P16) {
            // 16 weights/idx = exactly one Q3_K scale group (16 idx per 256-weight block); two 128-bit loads (hmask + qs).
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 8u;

            const uint ib = idx >> 4u;                      // 16 values per idx
            const uint j = idx & 15u;                       // scale group 0..15

            const uint n = j >> 3u;                         // 0,1
            const uint jj = (j >> 1u) & 3u;                 // 0..3
            const uint qsshift = jj << 1u;                  // 0,2,4,6
            const uint hmshift = (n << 2u) | jj;            // 0..7

            const uint sb = ib >> 3u;
            const uint bi = ib & 7u;
            const uint sb_u32 = sb * 220u;
            const uint sc_u32 = sb_u32 + 192u + bi * 3u;

            const uint sc_lo = a_q3_k_sb8_u32.data[sc_u32 + ((j & 7u) >> 2u)] >> ((j & 3u) << 3u);
            const uint sc_hi = a_q3_k_sb8_u32.data[sc_u32 + 2u] >> ((j & 3u) << 3u);
            const uint us = ((sc_lo >> ((j >> 3u) << 2u)) & 0xFu)
                          | (((sc_hi >> ((j >> 2u) << 1u)) & 3u) << 4u);

            // body = hmask[32] (2 x uvec4) + qs[64] (4 x uvec4): hm uvec4 index = half, qs uvec4 index = 2 + n*2 + half
            const uint body_u128 = sb * 55u + bi * 6u;
            const uvec4 hm_v = a_q3_k_sb8_u128.data[body_u128 + (j & 1u)];
            const uvec4 qs_v = a_q3_k_sb8_u128.data[body_u128 + 2u + (n << 1u) + (j & 1u)];
            const uvec4 qb = ((qs_v >> qsshift) & 0x03030303u) | (((hm_v >> hmshift) & 0x01010101u) << 2u);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            // Zero-i2f FP16 scale unpack: 0x5000 gives 32.0 + us/32.0 -> - 33.0 = (us - 32)/32.0 (exact).
            const float16_t dl_s = a_q3_k_sb8_f16.data[sb * 440u + 432u + bi] * float16_t(32.0);
            const float16_t sc_h = unpackFloat2x16((us & 0x3Fu) | 0x5000u).x - float16_t(33.0);
            const f16vec2 dlv = f16vec2(dl_s * sc_h);
            const f16vec2 c1028 = f16vec2(1028.0);
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                const uint w = qb[i];
                store_a(col, k_pair + 2u * i,      (unpackFloat2x16(((w & 0x00FFu) | ((w & 0xFF00u) << 8u)) | 0x64006400u) - c1028) * dlv);
                store_a(col, k_pair + 2u * i + 1u, (unpackFloat2x16((((w >> 16u) & 0x00FFu) | ((w >> 8u) & 0xFF0000u)) | 0x64006400u) - c1028) * dlv);
            }
#else
            const float dl = float(a_q3_k_sb8_f16.data[sb * 440u + 432u + bi]) * float(int(us) - 32);
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                const vec4 v = (vec4(unpack8(qb[i])) - 4.0f) * dl;
                store_a(col, k_pair + 2u * i,      FLOAT_TYPEV2(v.xy));
                store_a(col, k_pair + 2u * i + 1u, FLOAT_TYPEV2(v.zw));
            }
#endif
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * mm_load_vec_a() / 2;

            const uint ib = idx / 128u;                  // 2 values per idx
            const uint iqs = idx % 128u;                 // 0..127

            const uint n = iqs / 64u;                    // 0,1
            const uint qsi = n * 32u + (iqs % 16u) * 2u; // 0,2,4..62
            const uint hmi =           (iqs % 16u) * 2u; // 0,2,4..30
            const uint is = iqs / 8u;                    // 0..15
            const uint halfsplit = ((iqs % 64u) / 16u);  // 0,1,2,3
            const uint qsshift = halfsplit * 2u;         // 0,2,4,6

            const uint sb = ib >> 3u;
            const uint bi = ib & 7u;
            const uint sb_u32 = sb * 220u;
            const uint body_u32 = sb_u32 + bi * 24u;
            const uint sc_u32 = sb_u32 + 192u + bi * 3u;

            const uint sc_lo = (a_q3_k_sb8_u32.data[sc_u32 + ((is & 7u) >> 2u)] >> ((is & 3u) << 3u)) & 0xFFu;
            const uint sc_hi = (a_q3_k_sb8_u32.data[sc_u32 + 2u] >> ((is & 3u) << 3u)) & 0xFFu;
            const int8_t us = int8_t(((sc_lo >> (4u * (is >> 3u))) & 0xFu)
                                    | (((sc_hi >> (2u * (is >> 2u))) & 3u) << 4u));
            const float dl = float(a_q3_k_sb8_f16.data[sb * 440u + 432u + bi]) * float(us - 32);

            const uint qs_u16 = (a_q3_k_sb8_u32.data[body_u32 + 8u + (qsi >> 2u)] >> (8u * (qsi & 2u))) & 0xFFFFu;
            const uint hm_u16 = (a_q3_k_sb8_u32.data[body_u32 + (hmi >> 2u)] >> (8u * (hmi & 2u))) & 0xFFFFu;
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const uint qbits = (qs_u16 >> qsshift) & 0x0303u;
            const uint hbits = ((hm_u16 >> (4u * n + halfsplit)) & 0x0101u) << 2u;
            const uint qb = qbits | hbits;
            const f16vec2 qv = unpackFloat2x16(((qb & 0x00FFu) | ((qb & 0xFF00u) << 8u)) | 0x64006400u) - f16vec2(1028.0);
            store_a(col, k_pair, f16vec2(dl) * qv);
#else
            const vec2 qs = vec2(unpack8((qs_u16 >> qsshift) & 0x0303u).xy);
            const vec2 hm = vec2(unpack8(((hm_u16 >> (4u * n + halfsplit)) & 0x0101u ^ 0x0101u) << 2u).xy);
            store_a(col, k_pair, FLOAT_TYPEV2(dl * (qs.x - hm.x),
                                              dl * (qs.y - hm.y)));
#endif
        }
    } else if (MmTypeA == GGML_TYPE_Q4_K) {
        const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * 4u;

        const uint ib = idx >> 5u;                      // 8 values per idx
        const uint j = idx & 31u;                       // 0..31

        const uint n = j >> 3u;                         // 0,1,2,3
        const uint b = (j >> 2u) & 1u;                  // 0,1
        const uint is = j >> 2u;                        // 0..7

        // Single 128-bit load for dm + scales[0..2]
        const uvec4 hdr = a_q4_k_p64.data[ib].hdr;
        const vec2 loadd = unpackHalf2x16(hdr.x);
        const uint sh = (is & 3u) << 3u;
        const uint sc    = (is < 4u) ? ((hdr.y >> sh) & 63u) : (((hdr.w >> sh) & 15u) | (((hdr.y >> sh) & 0xC0u) >> 2u));
        const uint mbyte = (is < 4u) ? ((hdr.z >> sh) & 63u) : (((hdr.w >> (sh + 4u)) & 15u) | (((hdr.z >> sh) & 0xC0u) >> 2u));

        const uvec2 q2 = (a_q4_k_p64.data[ib].qs[(n << 2u) | (j & 3u)] >> (b << 2u)) & uvec2(0x0F0F0F0Fu);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
        const f16vec2 d = f16vec2(loadd.x * float(sc));
        const f16vec2 m = f16vec2(-loadd.y * float(mbyte));
        const f16vec2 c1024 = f16vec2(1024.0);
        store_a(col, k_pair,      fma(d, unpackFloat2x16(((q2.x & 0x00FFu) | ((q2.x & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
        store_a(col, k_pair + 1u, fma(d, unpackFloat2x16((((q2.x >> 16u) & 0x00FFu) | ((q2.x >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
        store_a(col, k_pair + 2u, fma(d, unpackFloat2x16(((q2.y & 0x00FFu) | ((q2.y & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
        store_a(col, k_pair + 3u, fma(d, unpackFloat2x16((((q2.y >> 16u) & 0x00FFu) | ((q2.y >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
#else
        const float d = loadd.x * float(sc);
        const float m = -loadd.y * float(mbyte);
        const vec4 q0 = vec4(unpack8(q2.x));
        const vec4 q1 = vec4(unpack8(q2.y));
        store_a(col, k_pair,      FLOAT_TYPEV2(fma(d, q0.x, m), fma(d, q0.y, m)));
        store_a(col, k_pair + 1u, FLOAT_TYPEV2(fma(d, q0.z, m), fma(d, q0.w, m)));
        store_a(col, k_pair + 2u, FLOAT_TYPEV2(fma(d, q1.x, m), fma(d, q1.y, m)));
        store_a(col, k_pair + 3u, FLOAT_TYPEV2(fma(d, q1.z, m), fma(d, q1.w, m)));
#endif
    } else if (MmTypeA == GGML_TYPE_Q5_K) {
        const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
        const uint k_pair = row * 4u;

        const uint ib = idx >> 5u;                      // 8 values per idx
        const uint j = idx & 31u;                       // 0..31

        const uint n = j >> 3u;                         // 0,1,2,3
        const uint b = (j >> 2u) & 1u;                  // 0,1
        const uint is = j >> 2u;                        // 0..7

        // Single 128-bit load for dm + scales[0..2]
        const uvec4 hdr = a_q5_k_p64.data[ib].hdr;
        const vec2 loadd = unpackHalf2x16(hdr.x);
        const uint sh = (is & 3u) << 3u;
        const uint sc    = (is < 4u) ? ((hdr.y >> sh) & 63u) : (((hdr.w >> sh) & 15u) | (((hdr.y >> sh) & 0xC0u) >> 2u));
        const uint mbyte = (is < 4u) ? ((hdr.z >> sh) & 63u) : (((hdr.w >> (sh + 4u)) & 15u) | (((hdr.z >> sh) & 0xC0u) >> 2u));

        const uvec2 qs2 = (a_q5_k_p64.data[ib].qs[(n << 2u) | (j & 3u)] >> (b << 2u)) & uvec2(0x0F0F0F0Fu);
        const uvec2 qh2 = ((a_q5_k_p64.data[ib].qh[j & 3u] >> is) & uvec2(0x01010101u)) << 4u;
        const uvec2 q2 = qs2 | qh2;
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
        const f16vec2 d = f16vec2(loadd.x * float(sc));
        const f16vec2 m = f16vec2(-loadd.y * float(mbyte));
        const f16vec2 c1024 = f16vec2(1024.0);
        store_a(col, k_pair,      fma(d, unpackFloat2x16(((q2.x & 0x00FFu) | ((q2.x & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
        store_a(col, k_pair + 1u, fma(d, unpackFloat2x16((((q2.x >> 16u) & 0x00FFu) | ((q2.x >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
        store_a(col, k_pair + 2u, fma(d, unpackFloat2x16(((q2.y & 0x00FFu) | ((q2.y & 0xFF00u) << 8u)) | 0x64006400u) - c1024, m));
        store_a(col, k_pair + 3u, fma(d, unpackFloat2x16((((q2.y >> 16u) & 0x00FFu) | ((q2.y >> 8u) & 0xFF0000u)) | 0x64006400u) - c1024, m));
#else
        const float d = loadd.x * float(sc);
        const float m = -loadd.y * float(mbyte);
        const vec4 q0 = vec4(unpack8(q2.x));
        const vec4 q1 = vec4(unpack8(q2.y));
        store_a(col, k_pair,      FLOAT_TYPEV2(fma(d, q0.x, m), fma(d, q0.y, m)));
        store_a(col, k_pair + 1u, FLOAT_TYPEV2(fma(d, q0.z, m), fma(d, q0.w, m)));
        store_a(col, k_pair + 2u, FLOAT_TYPEV2(fma(d, q1.x, m), fma(d, q1.y, m)));
        store_a(col, k_pair + 3u, FLOAT_TYPEV2(fma(d, q1.z, m), fma(d, q1.w, m)));
#endif
    } else if (MmTypeA == GGML_TYPE_Q6_K_SB8) {
        if (MM_WIDE_P16) {
            const uint k_pair = row * 4u;
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

            const uint ib = idx >> 5u;                      // 8 values per idx
            const uint sb = ib >> 3u;
            const uint bi = ib & 7u;
            const uint sb_u64 = sb * 210u;
            const uint body_u64 = sb_u64 + bi * 26u;
            const uint j = idx & 31u;                       // 0..31

            const uint n = j >> 4u;                         // 0,1
            const uint b = ((j >> 3u) & 1u) << 2u;          // 0,4
            const uint qhshift = ((j >> 2u) & 3u) << 1u;    // 0,2,4,6
            const uint is_b = (j >> 1u) & 1u;               // 0,1
            const uint is = (n << 3u) | qhshift | is_b;     // 0..15

            const float dscale = float(a_q6_k_sb8_f16.data[((sb_u64 + 208u) << 2u) | bi]) *
                                 float(a_q6_k_sb8_i8.data[(body_u64 << 3u) + 192u + is]);

            const uvec2 ql2 = (a_q6_k_sb8_u64.data[body_u64 + ((n << 3u) | (j & 7u))] >> b) & uvec2(0x0F0F0F0Fu);
            const uvec2 qh2 = ((a_q6_k_sb8_u64.data[body_u64 + 16u + ((n << 2u) | (j & 3u))] >> qhshift) & uvec2(0x03030303u)) << 4u;
            const uint qb0 = ql2.x | qh2.x;
            const uint qb1 = ql2.y | qh2.y;
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 ds = f16vec2(dscale);
            const f16vec2 c1056 = f16vec2(1056.0);
            store_a(col, k_pair,      (unpackFloat2x16(((qb0 & 0x00FFu) | ((qb0 & 0xFF00u) << 8u)) | 0x64006400u) - c1056) * ds);
            store_a(col, k_pair + 1u, (unpackFloat2x16((((qb0 >> 16u) & 0x00FFu) | ((qb0 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1056) * ds);
            store_a(col, k_pair + 2u, (unpackFloat2x16(((qb1 & 0x00FFu) | ((qb1 & 0xFF00u) << 8u)) | 0x64006400u) - c1056) * ds);
            store_a(col, k_pair + 3u, (unpackFloat2x16((((qb1 >> 16u) & 0x00FFu) | ((qb1 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1056) * ds);
#else
            const vec4 q0 = (vec4(unpack8(qb0)) - 32.0f) * dscale;
            const vec4 q1 = (vec4(unpack8(qb1)) - 32.0f) * dscale;
            store_a(col, k_pair,      FLOAT_TYPEV2(q0.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(q0.zw));
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(q1.xy));
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(q1.zw));
#endif
        } else {
            const uint k_pair = row;
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

            const uint ib = idx >> 7u;                      // 2 values per idx
            const uint sb = ib >> 3u;
            const uint bi = ib & 7u;
            const uint sb_u16 = sb * 840u;
            const uint body_u16 = sb_u16 + bi * 104u;
            const uint iqs = idx & 127u;                    // 0..127

            const uint n = iqs >> 6u;                       // 0,1
            const uint b = ((iqs >> 5u) & 1u) << 2u;        // 0,4
            const uint is_b = (iqs >> 3u) & 1u;             // 0,1
            const uint qhshift = ((iqs >> 4u) & 3u) << 1u;  // 0,2,4,6
            const uint is = (n << 3u) | qhshift | is_b;     // 0..15
            const uint qsi = (n << 5u) | (iqs & 31u);       // 0..63
            const uint qhi = (n << 4u) | (iqs & 15u);       // 0..31

            const float dscale = float(a_q6_k_sb8_f16.data[sb_u16 + 832u + bi]) *
                                 float(a_q6_k_sb8_i8.data[(body_u16 << 1u) + 192u + is]);

            const uint ql = (uint(a_q6_k_sb8_u16.data[body_u16 + qsi]) >> b) & 0x0F0Fu;
            const uint qh = (uint(a_q6_k_sb8_u16.data[body_u16 + 64u + qhi]) >> qhshift) & 0x0303u;
            const uint qb = ql | (qh << 4u);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 qv = unpackFloat2x16(((qb & 0x00FFu) | ((qb & 0xFF00u) << 8u)) | 0x64006400u) - f16vec2(1056.0);
            store_a(col, k_pair, qv * f16vec2(dscale));
#else
            const vec2 q = (vec2(unpack8(qb).xy) - 32.0f) * dscale;
            store_a(col, k_pair, FLOAT_TYPEV2(q.x, q.y));
#endif
        }
    } else if (MmTypeA == GGML_TYPE_Q6_K) {
        if (MM_WIDE_P16) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 4u;

            const uint ib = idx >> 5u;                      // 8 values per idx
            const uint j = idx & 31u;                       // 0..31

            const uint n = j >> 4u;                         // 0,1
            const uint b = ((j >> 3u) & 1u) << 2u;          // 0,4
            const uint qhshift = ((j >> 2u) & 3u) << 1u;    // 0,2,4,6
            const uint is_b = (j >> 1u) & 1u;               // 0,1
            const uint is = (n << 3u) | qhshift | is_b;     // 0..15
            const uint qsi = (n << 5u) | ((j & 7u) << 2u);  // 0..60 (step 4)
            const uint qhi = (n << 4u) | ((j & 3u) << 2u);  // 0..28 (step 4)

            const float dscale = float(a_q6_k.data[ib].d) * float(a_q6_k.data[ib].scales[is]);

            const uint ql0 = (pack32(u16vec2(a_q6_k_p16.data[ib].ql[qsi     ], a_q6_k_p16.data[ib].ql[qsi + 1u])) >> b) & 0x0F0F0F0Fu;
            const uint ql1 = (pack32(u16vec2(a_q6_k_p16.data[ib].ql[qsi + 2u], a_q6_k_p16.data[ib].ql[qsi + 3u])) >> b) & 0x0F0F0F0Fu;
            const uint qh0 = (pack32(u16vec2(a_q6_k_p16.data[ib].qh[qhi     ], a_q6_k_p16.data[ib].qh[qhi + 1u])) >> qhshift) & 0x03030303u;
            const uint qh1 = (pack32(u16vec2(a_q6_k_p16.data[ib].qh[qhi + 2u], a_q6_k_p16.data[ib].qh[qhi + 3u])) >> qhshift) & 0x03030303u;
            const uint qb0 = ql0 | (qh0 << 4u);
            const uint qb1 = ql1 | (qh1 << 4u);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 ds = f16vec2(dscale);
            const f16vec2 c1056 = f16vec2(1056.0);
            store_a(col, k_pair,      (unpackFloat2x16(((qb0 & 0x00FFu) | ((qb0 & 0xFF00u) << 8u)) | 0x64006400u) - c1056) * ds);
            store_a(col, k_pair + 1u, (unpackFloat2x16((((qb0 >> 16u) & 0x00FFu) | ((qb0 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1056) * ds);
            store_a(col, k_pair + 2u, (unpackFloat2x16(((qb1 & 0x00FFu) | ((qb1 & 0xFF00u) << 8u)) | 0x64006400u) - c1056) * ds);
            store_a(col, k_pair + 3u, (unpackFloat2x16((((qb1 >> 16u) & 0x00FFu) | ((qb1 >> 8u) & 0xFF0000u)) | 0x64006400u) - c1056) * ds);
#else
            const vec4 q0 = (vec4(unpack8(qb0)) - 32.0f) * dscale;
            const vec4 q1 = (vec4(unpack8(qb1)) - 32.0f) * dscale;
            store_a(col, k_pair,      FLOAT_TYPEV2(q0.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(q0.zw));
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(q1.xy));
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(q1.zw));
#endif
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * mm_load_vec_a() / 2;

            const uint ib = idx / 128;                  // 2 values per idx
            const uint iqs = idx % 128;                 // 0..127

            const uint n = iqs / 64;                    // 0,1
            const uint b = ((iqs % 64) / 32) * 4;       // 0,4
            const uint is_b = (iqs % 16) / 8;           // 0,1
            const uint qhshift = ((iqs % 64) / 16) * 2; // 0,2,4,6
            const uint is = 8 * n + qhshift + is_b;     // 0..15
            const uint qsi = n * 32 + (iqs % 32);       // 0..63
            const uint qhi = n * 16 + (iqs % 16);       // 0..31

            const float dscale = float(a_q6_k.data[ib].d) * float(a_q6_k.data[ib].scales[is]);

            const uint ql = (uint(a_q6_k_p16.data[ib].ql[qsi]) >> b) & 0x0F0Fu;
            const uint qh = (uint(a_q6_k_p16.data[ib].qh[qhi]) >> qhshift) & 0x0303u;
            const uint qb = ql | (qh << 4u);
#if defined(FLOAT16) && defined(ACC_TYPE_MAX)
            const f16vec2 qv = unpackFloat2x16(((qb & 0x00FFu) | ((qb & 0xFF00u) << 8u)) | 0x64006400u) - f16vec2(1056.0);
            store_a(col, k_pair, qv * f16vec2(dscale));
#else
            const vec2 q = (vec2(unpack8(qb).xy) - 32) * dscale;
            store_a(col, k_pair, FLOAT_TYPEV2(q.x, q.y));
#endif
        }
    } else if (MmTypeA == GGML_TYPE_TQ1_0) {
        const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

        const uint ib  = idx / 128;                        // 2 values per idx
        const uint iqs = (idx % 128) * 2;                  // elem 0,2,4..254

        const float d = float(a_tq1_0.data[ib].d);
        vec2 v;
        for (uint kk = 0u; kk < 2u; ++kk) {
            const uint e = iqs + kk;
            const uint bidx = tq1_0_byte_of(e);
            const uint qbyte = uint(bidx < 48u ? a_tq1_0.data[ib].qs[bidx]
                                               : a_tq1_0.data[ib].qh[bidx - 48u]);
            v[kk] = d * (float(tq1_0_trit(qbyte, tq1_0_digit_of(e))) - 1.0);
        }

        const uint k_pair = row * mm_load_vec_a() / 2;
        store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
    } else if (MmTypeA == GGML_TYPE_TQ2_0) {
        if (MM_WIDE_P16) {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;
            const uint k_pair = row * 4u;

            const uint ib = idx >> 5u;                      // 8 values per idx
            const uint j = idx & 31u;                       // 0..31

            const uint qsi_h = ((j >> 4u) << 4u) | ((j & 3u) << 2u);
            const uint shift = ((j >> 2u) & 3u) << 1u;      // 0,2,4,6

            const uint w0 = (pack32(u16vec2(a_tq2_0_p16.data[ib].qs[qsi_h     ], a_tq2_0_p16.data[ib].qs[qsi_h + 1u])) >> shift) & 0x03030303u;
            const uint w1 = (pack32(u16vec2(a_tq2_0_p16.data[ib].qs[qsi_h + 2u], a_tq2_0_p16.data[ib].qs[qsi_h + 3u])) >> shift) & 0x03030303u;
            const float d = float(a_tq2_0_p16.data[ib].d);

            const vec4 v0 = d * (vec4(unpack8(w0)) - 1.0f);
            const vec4 v1 = d * (vec4(unpack8(w1)) - 1.0f);

            store_a(col, k_pair,      FLOAT_TYPEV2(v0.xy));
            store_a(col, k_pair + 1u, FLOAT_TYPEV2(v0.zw));
            store_a(col, k_pair + 2u, FLOAT_TYPEV2(v1.xy));
            store_a(col, k_pair + 3u, FLOAT_TYPEV2(v1.zw));
        } else {
            const uint idx = pos_a + src_col * p.stride_a / mm_load_vec_a() + row;

            const uint ib = idx / 128;                         // 2 values per idx
            const uint iqs = (idx % 128) * 2;                  // elem 0,2,4..254

            const uint qsi   = (iqs / 128) * 32 + (iqs % 32);  // byte pair start
            const uint shift = 2 * ((iqs % 128) / 32);         // 0,2,4,6

            const uvec2 qs = uvec2(a_tq2_0.data[ib].qs[qsi], a_tq2_0.data[ib].qs[qsi + 1]);
            const float d = float(a_tq2_0.data[ib].d);

            const vec2 v = d * (vec2((qs >> shift) & 3) - 1.0);

            const uint k_pair = row * mm_load_vec_a() / 2;
            store_a(col, k_pair, FLOAT_TYPEV2(v.xy));
        }
    }
#endif
}

void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {
#ifdef COOPMAT_B_ROW_MAJOR
    const uint k = k_pair * 2;
    buf_b_rm[k * B_RM_STRIDE + n] = value.x;
    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;
#else
    buf_b[n * SHMEM_STRIDE + k_pair] = value;
#endif
}

#ifdef AGX_CAN_BK32_PINGPONG
void store_b_agx(uint n, uint k_pair, FLOAT_TYPEV2 value) {
    if (AGX_PINGPONG_ACTIVE) {
#ifdef COOPMAT_B_ROW_MAJOR
        const uint k = k_pair * 2;
        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + k * B_RM_STRIDE + n] = value.x;
        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + (k + 1) * B_RM_STRIDE + n] = value.y;
#else
        buf_b[n * SHMEM_STRIDE + k_pair] = value;
#endif
        return;
    }
    store_b(n, k_pair, value);
}
#define store_b store_b_agx
#endif

#if !defined(MUL_MAT_ID)
#ifdef AGX_CAN_PREFETCH_B
FLOAT_TYPEV8 load_b_vec_aligned(const uint pos_b, const uint row, const uint src_col) {
    const uint idx = pos_b + src_col * p.stride_b / LOAD_VEC_B + row;
    return FLOAT_TYPEV8(data_b[idx]);
}

void publish_b_vec_aligned(const uint row, const uint col, const FLOAT_TYPEV8 bb) {
    const uint k_pair = row * LOAD_VEC_B / 2;
    store_b(col, k_pair + 0, bb[0].xy);
    store_b(col, k_pair + 1, bb[0].zw);
    store_b(col, k_pair + 2, bb[1].xy);
    store_b(col, k_pair + 3, bb[1].zw);
}

FLOAT_TYPEV2 load_b_vec_unaligned(const uint pos_b, const uint row, const uint src_col, const uint idx_n, const uint block, const uint end_k) {
    const uint idx = pos_b + src_col * p.stride_b + row * 2;
    if (idx_n < p.N && block + row * 2 + 1 < end_k) {
        return FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                            TO_FLOAT_TYPE(data_b_scalar[idx + 1]));
    } else if (idx_n < p.N && block + row * 2 < end_k) {
        return FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f);
    }
    return FLOAT_TYPEV2(0.0f);
}

void publish_b_vec_unaligned(const uint row, const uint col, const FLOAT_TYPEV2 bv) {
    store_b(col, row, bv);
}

void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint src_col, const uint idx_n, const uint block, const uint end_k) {
    if (ALIGNED != 0) {
        publish_b_vec_aligned(row, col, load_b_vec_aligned(pos_b, row, src_col));
        return;
    }
    publish_b_vec_unaligned(row, col, load_b_vec_unaligned(pos_b, row, src_col, idx_n, block, end_k));
}
#else
void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint src_col, const uint idx_n, const uint block, const uint end_k) {
#if LOAD_VEC_B == 8
    if (ALIGNED != 0) {
        // Not supported for b_type bf16 because bf16mat2x4 does not exist
        const uint idx = pos_b + src_col * p.stride_b / LOAD_VEC_B + row;
        const uint k_pair = row * LOAD_VEC_B / 2;
        FLOAT_TYPEV8 bb = FLOAT_TYPEV8(data_b[idx]);
        store_b(col, k_pair + 0, bb[0].xy);
        store_b(col, k_pair + 1, bb[0].zw);
        store_b(col, k_pair + 2, bb[1].xy);
        store_b(col, k_pair + 3, bb[1].zw);
        return;
    }
#elif LOAD_VEC_B == 4
    if (ALIGNED != 0) {
        const uint idx = pos_b + src_col * p.stride_b / LOAD_VEC_B + row;
        const uint k_pair = row * LOAD_VEC_B / 2;
#if defined(DATA_B_BF16)
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_b[idx]));
#else
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(data_b[idx]);
#endif
        store_b(col, k_pair + 0, bb.xy);
        store_b(col, k_pair + 1, bb.zw);
        return;
    }
#endif
    const uint idx = pos_b + src_col * p.stride_b + row * 2;
    if (idx_n < p.N && block + row * 2 + 1 < end_k) {
        store_b(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                                       TO_FLOAT_TYPE(data_b_scalar[idx + 1])));
    } else if (idx_n < p.N && block + row * 2 < end_k) {
        store_b(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f));
    } else {
        store_b(col, row, FLOAT_TYPEV2(0.0f));
    }
}
#endif
#else
void load_b_to_shmem(const uint pos_b, const uint row, const uint col, const uint ic, const uint _ne1, const uint block, const uint end_k) {
#if LOAD_VEC_B == 8
    if (ALIGNED != 0) {
        // Not supported for b_type bf16 because bf16mat2x4 does not exist
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b / LOAD_VEC_B + (row_idx.x % p.ne11) * p.stride_b / LOAD_VEC_B + row;
        const uint k_pair = row * LOAD_VEC_B / 2;
        FLOAT_TYPEV8 bb = FLOAT_TYPEV8(data_b[idx]);
        store_b(col, k_pair + 0, bb[0].xy);
        store_b(col, k_pair + 1, bb[0].zw);
        store_b(col, k_pair + 2, bb[1].xy);
        store_b(col, k_pair + 3, bb[1].zw);
        return;
    }
#elif LOAD_VEC_B == 4
    if (ALIGNED != 0) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b / LOAD_VEC_B + (row_idx.x % p.ne11) * p.stride_b / LOAD_VEC_B + row;
        const uint k_pair = row * LOAD_VEC_B / 2;
#if defined(DATA_B_BF16)
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(TO_FLOAT_TYPE(data_b[idx]));
#else
        FLOAT_TYPEV4 bb = FLOAT_TYPEV4(data_b[idx]);
#endif
        store_b(col, k_pair + 0, bb.xy);
        store_b(col, k_pair + 1, bb.zw);
        return;
    }
#endif
    const uint row_i = ic * BN + col;
    if (row_i < _ne1 && block + row * 2 + 1 < end_k) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b + (row_idx.x % p.ne11) * p.stride_b + row * 2;
        store_b(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]),
                                       TO_FLOAT_TYPE(data_b_scalar[idx + 1])));
    } else if (row_i < _ne1 && block + row * 2 < end_k) {
        const u16vec2 row_idx = row_ids[col];
        const uint idx = pos_b + row_idx.y * p.batch_stride_b + (row_idx.x % p.ne11) * p.stride_b + row * 2;
        store_b(col, row, FLOAT_TYPEV2(TO_FLOAT_TYPE(data_b_scalar[idx]), 0.0f));
    } else {
        store_b(col, row, FLOAT_TYPEV2(0.0f));
    }
}
#endif

#ifdef AGX_CAN_BK32_PINGPONG
#undef store_a
#undef store_b
#endif
