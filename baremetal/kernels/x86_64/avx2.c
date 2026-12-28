#include "model.h"

#ifdef __clang__
#pragma clang fp contract(fast)
#endif

__extension__ typedef float v8f32 __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef uint32_t v8u32 __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef int32_t v8i32 __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef int16_t v16i16 __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef int16_t v8i16 __attribute__((vector_size(16), aligned(1), may_alias));
__extension__ typedef uint16_t v8u16 __attribute__((vector_size(16), aligned(1), may_alias));
__extension__ typedef char v32c __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef int8_t v32i8 __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef uint8_t v32u8 __attribute__((vector_size(32), aligned(1), may_alias));
__extension__ typedef int8_t v16i8 __attribute__((vector_size(16), aligned(1), may_alias));
__extension__ typedef uint8_t v16u8 __attribute__((vector_size(16), aligned(1), may_alias));

static inline float hsum_v8f32(v8f32 v) {
    v = v + __builtin_shufflevector(v, v, 4, 5, 6, 7, 0, 1, 2, 3);
    v = v + __builtin_shufflevector(v, v, 2, 3, 0, 1, 6, 7, 4, 5);
    v = v + __builtin_shufflevector(v, v, 1, 0, 3, 2, 5, 4, 7, 6);
    return v[0];
}

static inline int32_t hsum_v8i32(v8i32 v) {
    v = v + __builtin_shufflevector(v, v, 4, 5, 6, 7, 0, 1, 2, 3);
    v = v + __builtin_shufflevector(v, v, 2, 3, 0, 1, 6, 7, 4, 5);
    v = v + __builtin_shufflevector(v, v, 1, 0, 3, 2, 5, 4, 7, 6);
    return v[0];
}

#if !defined(__F16C__)
static inline v8f32 v8u32_as_f32(v8u32 u) {
    v8f32 f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline v8u32 v8f32_as_u32(v8f32 f) {
    v8u32 u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}
#endif

static inline v8f32 fp16x8_to_f32x8(v8u16 vh) {
#if defined(__F16C__)
    return (v8f32)__builtin_ia32_vcvtph2ps256((v8i16)vh);
#else
    v8u32 w = __builtin_convertvector(vh, v8u32) << 16u;
    v8u32 sign = w & 0x80000000u;
    v8u32 two_w = w + w;
    v8u32 exp_scale_u = {
        0x07800000u, 0x07800000u, 0x07800000u, 0x07800000u,
        0x07800000u, 0x07800000u, 0x07800000u, 0x07800000u
    };
    v8f32 norm = v8u32_as_f32((two_w >> 4u) + (0xE0u << 23u)) * v8u32_as_f32(exp_scale_u);
    v8f32 den = v8u32_as_f32((two_w >> 17u) | (126u << 23u)) - 0.5f;
    v8u32 is_den = (v8u32)(two_w < (1u << 27u));
    v8u32 mag = (is_den & v8f32_as_u32(den)) | (~is_den & v8f32_as_u32(norm));
    return v8u32_as_f32(sign | mag);
#endif
}

static inline void get_scale_min_k4_avx2(uint32_t j, const uint8_t q[BM_K_SCALE_SIZE], uint8_t * out_d, uint8_t * out_m) {
    if (j < 4u) {
        *out_d = (uint8_t)(q[j] & 63u);
        *out_m = (uint8_t)(q[j + 4u] & 63u);
    } else {
        *out_d = (uint8_t)((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *out_m = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

float bm_dot_f32_avx2(const float * a, const float * b, uint32_t n) {
    v8f32 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        acc0 = *(const v8f32 *)(a + i) * *(const v8f32 *)(b + i) + acc0;
        acc1 = *(const v8f32 *)(a + i + 8u) * *(const v8f32 *)(b + i + 8u) + acc1;
    }
    for (; i + 8u <= n; i += 8u) {
        acc0 = *(const v8f32 *)(a + i) * *(const v8f32 *)(b + i) + acc0;
    }
    float sum = hsum_v8f32(acc0 + acc1);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    __builtin_ia32_vzeroupper();
    return sum;
}

float bm_dot_f16_avx2(const uint16_t * a, const float * b, uint32_t n) {
    v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        v8f32 va = fp16x8_to_f32x8(*(const v8u16 *)(a + i));
        acc = va * *(const v8f32 *)(b + i) + acc;
    }
    float sum = hsum_v8f32(acc);
    for (; i < n; ++i) {
        sum += bm_fp16_to_f32(a[i]) * b[i];
    }
    __builtin_ia32_vzeroupper();
    return sum;
}

float bm_dot_q4_0_q8_0_avx2(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    const v16i16 ones = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const v32i8 off = {
        8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
        8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8
    };
    v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t ib = 0; ib < nb; ++ib) {
        v16u8 raw16 = *(const v16u8 *)w[ib].qs;
        v16u8 lo = raw16 & (uint8_t)0x0Fu;
        v16u8 hi = raw16 >> (uint8_t)4;
        v32i8 qx = __builtin_shufflevector(
            (v16i8)lo, (v16i8)hi,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
        qx = qx - off;

        v32i8 qy = *(const v32i8 *)x[ib].qs;

        v32c qxc = (v32c)qx;
        v32c qyc = (v32c)qy;
        v32c ax = __builtin_ia32_psignb256(qxc, qxc);
        v32c sy = __builtin_ia32_psignb256(qyc, qxc);
        v16i16 dot16 = __builtin_ia32_pmaddubsw256(ax, sy);
        v8i32 dot32 = __builtin_ia32_pmaddwd256(dot16, ones);
        v8f32 qf = __builtin_convertvector(dot32, v8f32);

        float d = bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d);
        v8f32 vd = {d, d, d, d, d, d, d, d};
        acc = vd * qf + acc;
    }

    float sum = hsum_v8f32(acc);
    __builtin_ia32_vzeroupper();
    return sum;
}

float bm_dot_q8_0_q8_0_avx2(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    const v16i16 ones = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t ib = 0; ib < nb; ++ib) {
        v32i8 qx = *(const v32i8 *)w[ib].qs;
        v32i8 qy = *(const v32i8 *)x[ib].qs;

        v32c qxc = (v32c)qx;
        v32c qyc = (v32c)qy;
        v32c ax = __builtin_ia32_psignb256(qxc, qxc);
        v32c sy = __builtin_ia32_psignb256(qyc, qxc);
        v16i16 dot16 = __builtin_ia32_pmaddubsw256(ax, sy);
        v8i32 dot32 = __builtin_ia32_pmaddwd256(dot16, ones);
        v8f32 qf = __builtin_convertvector(dot32, v8f32);

        float d = bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d);
        v8f32 vd = {d, d, d, d, d, d, d, d};
        acc = vd * qf + acc;
    }

    float sum = hsum_v8f32(acc);
    __builtin_ia32_vzeroupper();
    return sum;
}

float bm_dot_q4_K_q8_K_avx2(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_min_f = 0.0f;

    for (uint32_t ib = 0; ib < nb; ++ib) {
        uint8_t sc[8];
        uint8_t mn[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            get_scale_min_k4_avx2(j, w[ib].scales, &sc[j], &mn[j]);
        }

        int32_t sum_min = 0;
        for (uint32_t j = 0; j < BM_QK_K / 16u; ++j) {
            sum_min += (int32_t)x[ib].bsums[j] * (int32_t)mn[j / 2u];
        }

        v8i32 acc_i = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t * q4 = w[ib].qs;
        const int8_t * q8 = x[ib].qs;

        for (uint32_t g = 0; g < 4u; ++g) {
            v32u8 raw32 = *(const v32u8 *)q4;
            v32i8 q8_lo = *(const v32i8 *)q8;
            v32i8 q8_hi = *(const v32i8 *)(q8 + 32u);

            v32u8 lo = raw32 & (uint8_t)0x0Fu;
            v32u8 hi = raw32 >> (uint8_t)4;

            /* Unsigned 0..15 x signed -127..127 -> max pair sum 3810 << 32767 (no saturation) */
            v16i16 p_lo = __builtin_ia32_pmaddubsw256((v32c)lo, (v32c)q8_lo);
            v16i16 p_hi = __builtin_ia32_pmaddubsw256((v32c)hi, (v32c)q8_hi);

            int16_t s0 = (int16_t)sc[g * 2u + 0u];
            int16_t s1 = (int16_t)sc[g * 2u + 1u];
            v16i16 vs0 = {s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0,s0};
            v16i16 vs1 = {s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1,s1};

            acc_i = acc_i + __builtin_ia32_pmaddwd256(p_lo, vs0);
            acc_i = acc_i + __builtin_ia32_pmaddwd256(p_hi, vs1);

            q4 += 32u;
            q8 += 64u;
        }

        const float d = bm_fp16_to_f32(w[ib].d) * x[ib].d;
        const float dmin = bm_fp16_to_f32(w[ib].dmin) * x[ib].d;
        v8f32 vd = {d, d, d, d, d, d, d, d};
        acc = vd * __builtin_convertvector(acc_i, v8f32) + acc;
        sum_min_f -= dmin * (float)sum_min;
    }

    float sum = hsum_v8f32(acc) + sum_min_f;
    __builtin_ia32_vzeroupper();
    return sum;
}

float bm_dot_q6_K_q8_K_avx2(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    float sumf = 0.0f;

    for (uint32_t ib = 0; ib < nb; ++ib) {
        const uint8_t * ql = w[ib].ql;
        const uint8_t * qh = w[ib].qh;
        const int8_t * sc = w[ib].scales;
        const int8_t * q8 = x[ib].qs;

        int32_t sc_bsum = 0;
        for (uint32_t j = 0; j < 16u; ++j) {
            sc_bsum += (int32_t)sc[j] * (int32_t)x[ib].bsums[j];
        }

        v8i32 acc_i = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint32_t half = 0; half < 2u; ++half) {
            v32u8 ql0 = *(const v32u8 *)(ql + 0u);
            v32u8 ql1 = *(const v32u8 *)(ql + 32u);
            v32u8 qhv = *(const v32u8 *)qh;
            v32i8 y0 = *(const v32i8 *)(q8 + 0u);
            v32i8 y1 = *(const v32i8 *)(q8 + 32u);
            v32i8 y2 = *(const v32i8 *)(q8 + 64u);
            v32i8 y3 = *(const v32i8 *)(q8 + 96u);

            /* Unsigned 6-bit quants in [0..63]; max pair sum 2*63*127=16002 < 32767 */
            v32u8 u0 = (ql0 & (uint8_t)0x0Fu) | ((qhv & (uint8_t)0x03u) << (uint8_t)4);
            v32u8 u1 = (ql1 & (uint8_t)0x0Fu) | (((qhv >> (uint8_t)2) & (uint8_t)0x03u) << (uint8_t)4);
            v32u8 u2 = (ql0 >> (uint8_t)4) | (((qhv >> (uint8_t)4) & (uint8_t)0x03u) << (uint8_t)4);
            v32u8 u3 = (ql1 >> (uint8_t)4) | (((qhv >> (uint8_t)6) & (uint8_t)0x03u) << (uint8_t)4);

            v16i16 p0 = __builtin_ia32_pmaddubsw256((v32c)u0, (v32c)y0);
            v16i16 p1 = __builtin_ia32_pmaddubsw256((v32c)u1, (v32c)y1);
            v16i16 p2 = __builtin_ia32_pmaddubsw256((v32c)u2, (v32c)y2);
            v16i16 p3 = __builtin_ia32_pmaddubsw256((v32c)u3, (v32c)y3);

            int16_t s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
            int16_t s4 = sc[4], s5 = sc[5], s6 = sc[6], s7 = sc[7];
            v16i16 vs01 = {s0,s0,s0,s0,s0,s0,s0,s0, s1,s1,s1,s1,s1,s1,s1,s1};
            v16i16 vs23 = {s2,s2,s2,s2,s2,s2,s2,s2, s3,s3,s3,s3,s3,s3,s3,s3};
            v16i16 vs45 = {s4,s4,s4,s4,s4,s4,s4,s4, s5,s5,s5,s5,s5,s5,s5,s5};
            v16i16 vs67 = {s6,s6,s6,s6,s6,s6,s6,s6, s7,s7,s7,s7,s7,s7,s7,s7};

            acc_i = acc_i + __builtin_ia32_pmaddwd256(p0, vs01);
            acc_i = acc_i + __builtin_ia32_pmaddwd256(p1, vs23);
            acc_i = acc_i + __builtin_ia32_pmaddwd256(p2, vs45);
            acc_i = acc_i + __builtin_ia32_pmaddwd256(p3, vs67);

            ql += 64u;
            qh += 32u;
            sc += 8u;
            q8 += 128u;
        }

        /* Exact int32 bias subtraction per block (matches ggml_vec_dot_q6_K_q8_K) */
        const int32_t block_sum = hsum_v8i32(acc_i) - 32 * sc_bsum;
        const float d = bm_fp16_to_f32(w[ib].d) * x[ib].d;
        sumf += d * (float)block_sum;
    }

    __builtin_ia32_vzeroupper();
    return sumf;
}
