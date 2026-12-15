#include "model.h"

#ifdef __clang__
#pragma clang fp contract(fast)
#endif

__extension__ typedef float v4f32 __attribute__((vector_size(16), aligned(1)));
__extension__ typedef int32_t v4i32 __attribute__((vector_size(16), aligned(1)));
__extension__ typedef int16_t v8i16 __attribute__((vector_size(16), aligned(1)));
__extension__ typedef int8_t v16i8 __attribute__((vector_size(16), aligned(1)));
__extension__ typedef uint8_t v16u8 __attribute__((vector_size(16), aligned(1)));
__extension__ typedef int8_t v8i8 __attribute__((vector_size(8), aligned(1)));
__extension__ typedef uint8_t v8u8 __attribute__((vector_size(8), aligned(1)));

static inline float hsum_v4f32(v4f32 v) {
    float arr[4];
    bm_memcpy(arr, &v, sizeof(arr));
    return (arr[0] + arr[1]) + (arr[2] + arr[3]);
}

static inline int32_t hsum_v4i32(v4i32 v) {
    int32_t arr[4];
    bm_memcpy(arr, &v, sizeof(arr));
    return (arr[0] + arr[1]) + (arr[2] + arr[3]);
}

static inline int32_t dot8_u8_i8_neon(v8u8 a, v8i8 b) {
    v8i16 va = __builtin_convertvector(a, v8i16);
    v8i16 vb = __builtin_convertvector(b, v8i16);
    v8i16 prod = va * vb;
    int16_t tmp[8];
    bm_memcpy(tmp, &prod, sizeof(tmp));
    return (int32_t)tmp[0] + (int32_t)tmp[1] + (int32_t)tmp[2] + (int32_t)tmp[3]
         + (int32_t)tmp[4] + (int32_t)tmp[5] + (int32_t)tmp[6] + (int32_t)tmp[7];
}

static inline int32_t dot8_i8_i8_neon(v8i8 a, v8i8 b) {
    v8i16 va = __builtin_convertvector(a, v8i16);
    v8i16 vb = __builtin_convertvector(b, v8i16);
    v8i16 prod = va * vb;
    int16_t tmp[8];
    bm_memcpy(tmp, &prod, sizeof(tmp));
    return (int32_t)tmp[0] + (int32_t)tmp[1] + (int32_t)tmp[2] + (int32_t)tmp[3]
         + (int32_t)tmp[4] + (int32_t)tmp[5] + (int32_t)tmp[6] + (int32_t)tmp[7];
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
        v4f32 va0, vb0, va1, vb1;
        bm_memcpy(&va0, a + i, sizeof(va0));
        bm_memcpy(&vb0, b + i, sizeof(vb0));
        bm_memcpy(&va1, a + i + 4u, sizeof(va1));
        bm_memcpy(&vb1, b + i + 4u, sizeof(vb1));
        acc0 = va0 * vb0 + acc0;
        acc1 = va1 * vb1 + acc1;
    }
    for (; i + 4u <= n; i += 4u) {
        v4f32 va0, vb0;
        bm_memcpy(&va0, a + i, sizeof(va0));
        bm_memcpy(&vb0, b + i, sizeof(vb0));
        acc0 = va0 * vb0 + acc0;
    }
    float sum = hsum_v4f32(acc0 + acc1);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float bm_dot_f16_neon(const uint16_t * a, const float * b, uint32_t n) {
    v4f32 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        v4f32 va = {
            bm_fp16_to_f32(a[i + 0u]),
            bm_fp16_to_f32(a[i + 1u]),
            bm_fp16_to_f32(a[i + 2u]),
            bm_fp16_to_f32(a[i + 3u])
        };
        v4f32 vb;
        bm_memcpy(&vb, b + i, sizeof(vb));
        acc = va * vb + acc;
    }
    float sum = hsum_v4f32(acc);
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
        int32_t sumi = 0;
        for (uint32_t j = 0; j < 16u; j += 8u) {
            v8u8 raw;
            v8i8 x0, x1;
            bm_memcpy(&raw, w[ib].qs + j, sizeof(raw));
            bm_memcpy(&x0, x[ib].qs + j, sizeof(x0));
            bm_memcpy(&x1, x[ib].qs + j + 16u, sizeof(x1));
            v8i8 v0 = (v8i8)(raw & (uint8_t)0x0Fu) - off;
            v8i8 v1 = (v8i8)(raw >> (uint8_t)4) - off;
            sumi += dot8_i8_i8_neon(v0, x0) + dot8_i8_i8_neon(v1, x1);
        }
        sumf += (float)sumi * (bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d));
    }
    return sumf;
}

float bm_dot_q8_0_q8_0_neon(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        int32_t sumi = 0;
        for (uint32_t j = 0; j < BM_QK_32; j += 8u) {
            v8i8 qw, qx;
            bm_memcpy(&qw, w[ib].qs + j, sizeof(qw));
            bm_memcpy(&qx, x[ib].qs + j, sizeof(qx));
            sumi += dot8_i8_i8_neon(qw, qx);
        }
        sumf += (float)sumi * (bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d));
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

        int32_t sum_q = 0;
        const uint8_t * q4 = w[ib].qs;
        const int8_t * q8 = x[ib].qs;
        for (uint32_t g = 0; g < 4u; ++g) {
            int32_t s_lo = 0;
            int32_t s_hi = 0;
            for (uint32_t l = 0; l < 32u; l += 8u) {
                v8u8 raw;
                v8i8 y_lo, y_hi;
                bm_memcpy(&raw, q4 + l, sizeof(raw));
                bm_memcpy(&y_lo, q8 + l, sizeof(y_lo));
                bm_memcpy(&y_hi, q8 + 32u + l, sizeof(y_hi));
                s_lo += dot8_u8_i8_neon(raw & (uint8_t)0x0Fu, y_lo);
                s_hi += dot8_u8_i8_neon(raw >> (uint8_t)4, y_hi);
            }
            sum_q += (int32_t)sc[g * 2u + 0u] * s_lo + (int32_t)sc[g * 2u + 1u] * s_hi;
            q4 += 32u;
            q8 += 64u;
        }

        const float d = bm_fp16_to_f32(w[ib].d) * x[ib].d;
        const float dmin = bm_fp16_to_f32(w[ib].dmin) * x[ib].d;
        sumf += d * (float)sum_q - dmin * (float)sum_min;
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
        int32_t block_sum = 0;

        for (uint32_t half = 0; half < 2u; ++half) {
            v4i32 acc0 = {0, 0, 0, 0};
            (void)acc0;
            int32_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t l = 0; l < 32u; l += 8u) {
                const uint32_t is = l / 16u;
                v8u8 l0, l1, hv;
                v8i8 y0, y1, y2, y3;
                bm_memcpy(&l0, ql + l, sizeof(l0));
                bm_memcpy(&l1, ql + 32u + l, sizeof(l1));
                bm_memcpy(&hv, qh + l, sizeof(hv));
                bm_memcpy(&y0, q8 + l, sizeof(y0));
                bm_memcpy(&y1, q8 + 32u + l, sizeof(y1));
                bm_memcpy(&y2, q8 + 64u + l, sizeof(y2));
                bm_memcpy(&y3, q8 + 96u + l, sizeof(y3));

                v8i8 q1 = (v8i8)((l0 & (uint8_t)0x0Fu) | ((hv & (uint8_t)0x03u) << (uint8_t)4)) - off32;
                v8i8 q2 = (v8i8)((l1 & (uint8_t)0x0Fu) | (((hv >> (uint8_t)2) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
                v8i8 q3 = (v8i8)((l0 >> (uint8_t)4) | (((hv >> (uint8_t)4) & (uint8_t)0x03u) << (uint8_t)4)) - off32;
                v8i8 q4 = (v8i8)((l1 >> (uint8_t)4) | (((hv >> (uint8_t)6) & (uint8_t)0x03u) << (uint8_t)4)) - off32;

                s[is + 0u] += dot8_i8_i8_neon(q1, y0);
                s[is + 2u] += dot8_i8_i8_neon(q2, y1);
                s[is + 4u] += dot8_i8_i8_neon(q3, y2);
                s[is + 6u] += dot8_i8_i8_neon(q4, y3);
            }
            for (uint32_t j = 0; j < 8u; ++j) {
                block_sum += (int32_t)sc[j] * s[j];
            }
            ql += 64u;
            qh += 32u;
            sc += 8u;
            q8 += 128u;
        }

        const float d = bm_fp16_to_f32(w[ib].d) * x[ib].d;
        sumf += d * (float)block_sum;
    }
    (void)hsum_v4i32;
    return sumf;
}
