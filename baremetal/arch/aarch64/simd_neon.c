#include "model.h"

#ifdef __clang__
#pragma clang fp contract(fast)
#endif

__extension__ typedef __fp16 v4f16 __attribute__((vector_size(8), aligned(1), may_alias));
__extension__ typedef float v4f32 __attribute__((vector_size(16), aligned(1), may_alias));
__extension__ typedef int32_t v4i32 __attribute__((vector_size(16), aligned(1), may_alias));
__extension__ typedef int16_t v8i16 __attribute__((vector_size(16), aligned(1), may_alias));
__extension__ typedef int16_t v4i16 __attribute__((vector_size(8), aligned(1), may_alias));
__extension__ typedef int8_t v8i8 __attribute__((vector_size(8), aligned(1), may_alias));
__extension__ typedef uint8_t v8u8 __attribute__((vector_size(8), aligned(1), may_alias));

static inline float hsum_v4f32(v4f32 v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}

static inline int32_t hsum_v4i32(v4i32 v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}

static inline v4i32 widen_add_v8i16(v8i16 p) {
    v4i16 lo = __builtin_shufflevector(p, p, 0, 1, 2, 3);
    v4i16 hi = __builtin_shufflevector(p, p, 4, 5, 6, 7);
    return __builtin_convertvector(lo, v4i32) + __builtin_convertvector(hi, v4i32);
}

static inline v4i32 dot8_i8_i8_vec(v8i8 a, v8i8 b) {
    return widen_add_v8i16(__builtin_convertvector(a, v8i16) * __builtin_convertvector(b, v8i16));
}

static inline void get_scale_min_k4_neon(uint32_t j, const uint8_t q[BM_K_SCALE_SIZE], uint8_t * out_d, uint8_t * out_m) {
    if (j < 4u) {
        *out_d = (uint8_t)(q[j] & 63u);
        *out_m = (uint8_t)(q[j + 4u] & 63u);
    } else {
        *out_d = (uint8_t)((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *out_m = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

float bm_dot_f32_neon(const float * a, const float * b, uint32_t n) {
    v4f32 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f32 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        acc0 = *(const v4f32 *)(a + i) * *(const v4f32 *)(b + i) + acc0;
        acc1 = *(const v4f32 *)(a + i + 4u) * *(const v4f32 *)(b + i + 4u) + acc1;
    }
    for (; i + 4u <= n; i += 4u) {
        acc0 = *(const v4f32 *)(a + i) * *(const v4f32 *)(b + i) + acc0;
    }
    float sum = hsum_v4f32(acc0 + acc1);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float bm_dot_f16_neon(const uint16_t * a, const float * b, uint32_t n) {
    v4f32 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f32 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    /* FCVTL (v4f16 -> v4f32) is mandatory in ARMv8.0-A AdvSIMD (cortex-a72 safe). */
    for (; i + 8u <= n; i += 8u) {
        v4f32 va0 = __builtin_convertvector(*(const v4f16 *)(a + i), v4f32);
        v4f32 va1 = __builtin_convertvector(*(const v4f16 *)(a + i + 4u), v4f32);
        acc0 = va0 * *(const v4f32 *)(b + i) + acc0;
        acc1 = va1 * *(const v4f32 *)(b + i + 4u) + acc1;
    }
    for (; i + 4u <= n; i += 4u) {
        v4f32 va0 = __builtin_convertvector(*(const v4f16 *)(a + i), v4f32);
        acc0 = va0 * *(const v4f32 *)(b + i) + acc0;
    }
    float sum = hsum_v4f32(acc0 + acc1);
    for (; i < n; ++i) {
        sum += bm_fp16_to_f32(a[i]) * b[i];
    }
    return sum;
}

float bm_dot_q4_0_q8_0_neon(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    const v8i8 off = {8, 8, 8, 8, 8, 8, 8, 8};
    float sumf = 0.0f;

    for (uint32_t ib = 0; ib < nb; ++ib) {
        v4i32 acc = {0, 0, 0, 0};
        for (uint32_t j = 0; j < 16u; j += 8u) {
            v8u8 raw = *(const v8u8 *)(w[ib].qs + j);
            v8i8 x0 = *(const v8i8 *)(x[ib].qs + j);
            v8i8 x1 = *(const v8i8 *)(x[ib].qs + j + 16u);
            v8i8 v0 = (v8i8)(raw & (uint8_t)0x0Fu) - off;
            v8i8 v1 = (v8i8)(raw >> (uint8_t)4) - off;
            acc = acc + dot8_i8_i8_vec(v0, x0) + dot8_i8_i8_vec(v1, x1);
        }
        sumf += (float)hsum_v4i32(acc) * (bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d));
    }
    return sumf;
}

float bm_dot_q8_0_q8_0_neon(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        v4i32 acc = {0, 0, 0, 0};
        for (uint32_t j = 0; j < BM_QK_32; j += 8u) {
            v8i8 qw = *(const v8i8 *)(w[ib].qs + j);
            v8i8 qx = *(const v8i8 *)(x[ib].qs + j);
            acc = acc + dot8_i8_i8_vec(qw, qx);
        }
        sumf += (float)hsum_v4i32(acc) * (bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d));
    }
    return sumf;
}

float bm_dot_q4_K_q8_K_neon(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        uint8_t sc[8];
        uint8_t mn[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            get_scale_min_k4_neon(j, w[ib].scales, &sc[j], &mn[j]);
        }

        int32_t sum_min = 0;
        for (uint32_t j = 0; j < BM_QK_K / 16u; ++j) {
            sum_min += (int32_t)x[ib].bsums[j] * (int32_t)mn[j / 2u];
        }

        v4i32 sum_qv = {0, 0, 0, 0};
        const uint8_t * q4 = w[ib].qs;
        const int8_t * q8 = x[ib].qs;
        for (uint32_t g = 0; g < 4u; ++g) {
            v8i16 p_lo = {0, 0, 0, 0, 0, 0, 0, 0};
            v8i16 p_hi = {0, 0, 0, 0, 0, 0, 0, 0};
            /* 4 * 15 * 128 = 7680 << 32767: no int16 saturation. */
            for (uint32_t l = 0; l < 32u; l += 8u) {
                v8u8 raw = *(const v8u8 *)(q4 + l);
                v8i8 y_lo = *(const v8i8 *)(q8 + l);
                v8i8 y_hi = *(const v8i8 *)(q8 + 32u + l);
                p_lo = p_lo + __builtin_convertvector(raw & (uint8_t)0x0Fu, v8i16) * __builtin_convertvector(y_lo, v8i16);
                p_hi = p_hi + __builtin_convertvector(raw >> (uint8_t)4, v8i16) * __builtin_convertvector(y_hi, v8i16);
            }
            sum_qv = sum_qv + widen_add_v8i16(p_lo) * (int32_t)sc[g * 2u + 0u]
                            + widen_add_v8i16(p_hi) * (int32_t)sc[g * 2u + 1u];
            q4 += 32u;
            q8 += 64u;
        }

        const float d = bm_fp16_to_f32(w[ib].d) * x[ib].d;
        const float dmin = bm_fp16_to_f32(w[ib].dmin) * x[ib].d;
        sumf += d * (float)hsum_v4i32(sum_qv) - dmin * (float)sum_min;
    }
    return sumf;
}

float bm_dot_q6_K_q8_K_neon(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    const v8i8 off32 = {32, 32, 32, 32, 32, 32, 32, 32};
    float sumf = 0.0f;

    for (uint32_t ib = 0; ib < nb; ++ib) {
        const uint8_t * ql = w[ib].ql;
        const uint8_t * qh = w[ib].qh;
        const int8_t * sc = w[ib].scales;
        const int8_t * q8 = x[ib].qs;
        v4i32 block_v = {0, 0, 0, 0};

        for (uint32_t half = 0; half < 2u; ++half) {
            v4i32 sv[8] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            for (uint32_t l = 0; l < 32u; l += 8u) {
                const uint32_t is = l / 16u;
                v8u8 l0 = *(const v8u8 *)(ql + l);
                v8u8 l1 = *(const v8u8 *)(ql + 32u + l);
                v8u8 hv = *(const v8u8 *)(qh + l);
                v8i8 y0 = *(const v8i8 *)(q8 + l);
                v8i8 y1 = *(const v8i8 *)(q8 + 32u + l);
                v8i8 y2 = *(const v8i8 *)(q8 + 64u + l);
                v8i8 y3 = *(const v8i8 *)(q8 + 96u + l);

                v8i8 q1 = (v8i8)((l0 & (uint8_t)0x0Fu) | ((hv & (uint8_t)0x03u) << (uint8_t)4)) - off32;
                v8i8 q2 = (v8i8)((l1 & (uint8_t)0x0Fu) | (((hv >> (uint8_t)2) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
                v8i8 q3 = (v8i8)((l0 >> (uint8_t)4) | (((hv >> (uint8_t)4) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
                v8i8 q4 = (v8i8)((l1 >> (uint8_t)4) | (((hv >> (uint8_t)6) & (uint8_t)0x03u) << (uint8_t)4)) - off32;

                sv[is + 0u] = sv[is + 0u] + dot8_i8_i8_vec(q1, y0);
                sv[is + 2u] = sv[is + 2u] + dot8_i8_i8_vec(q2, y1);
                sv[is + 4u] = sv[is + 4u] + dot8_i8_i8_vec(q3, y2);
                sv[is + 6u] = sv[is + 6u] + dot8_i8_i8_vec(q4, y3);
            }
            for (uint32_t j = 0; j < 8u; ++j) {
                block_v = block_v + sv[j] * (int32_t)sc[j];
            }
            ql += 64u;
            qh += 32u;
            sc += 8u;
            q8 += 128u;
        }

        const float d = bm_fp16_to_f32(w[ib].d) * x[ib].d;
        sumf += d * (float)hsum_v4i32(block_v);
    }
    return sumf;
}
