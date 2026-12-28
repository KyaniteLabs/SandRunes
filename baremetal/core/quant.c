#include "model.h"

static inline uint32_t q_f32_to_bits(float f) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float q_bits_to_f32(uint32_t u) {
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

float bm_fp16_to_f32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = q_bits_to_f32(0x07800000u); /* 2^-112 */
    const float normalized = q_bits_to_f32((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const float denormalized = q_bits_to_f32((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denorm_cutoff = 1u << 27;
    const uint32_t result = sign |
        (two_w < denorm_cutoff ? q_f32_to_bits(denormalized) : q_f32_to_bits(normalized));
    return q_bits_to_f32(result);
}

uint16_t bm_f32_to_fp16(float f) {
    const float scale_to_inf = q_bits_to_f32(0x77800000u);  /* 2^112 */
    const float scale_to_zero = q_bits_to_f32(0x08800000u); /* 2^-110 */
    const uint32_t w = q_f32_to_bits(f);
    const float abs_f = q_bits_to_f32(w & 0x7fffffffu);
    float base = (abs_f * scale_to_inf) * scale_to_zero;

    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) {
        bias = 0x71000000u;
    }

    base = q_bits_to_f32((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = q_f32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

static inline int8_t round_q8_elem(float v) {
    /* IEEE-754 round-half-to-even matching x86 ggml quantize_row_q8_0 / q8_K */
    if (v != v) {
        return 0;
    }
    if (v >= 127.0f) {
        return 127;
    }
    if (v <= -127.0f) {
        return -127;
    }
    const int neg = (v < 0.0f);
    const float av = neg ? -v : v;
    const int32_t fl = (int32_t)av;
    const float frac = av - (float)fl;
    int32_t r = fl;
    if (frac > 0.5f || (frac == 0.5f && (fl & 1) != 0)) {
        r = fl + 1;
    }
    if (r > 127) {
        r = 127;
    }
    return (int8_t)(neg ? -r : r);
}

void bm_quantize_row_q8_0(const float * x, struct bm_block_q8_0 * y, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    for (uint32_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        const float * xb = x + (size_t)i * BM_QK_32;
        for (uint32_t j = 0; j < BM_QK_32; ++j) {
            float v = xb[j];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        y[i].d = bm_f32_to_fp16(d);
        for (uint32_t j = 0; j < BM_QK_32; ++j) {
            y[i].qs[j] = round_q8_elem(xb[j] * id);
        }
    }
}

void bm_quantize_row_q8_K(const float * x, struct bm_block_q8_K * y, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    for (uint32_t i = 0; i < nb; ++i) {
        const float * xb = x + (size_t)i * BM_QK_K;
        float max_v = 0.0f;
        float amax = 0.0f;
        for (uint32_t j = 0; j < BM_QK_K; ++j) {
            float ax = xb[j];
            if (ax < 0.0f) ax = -ax;
            if (ax > amax) {
                amax = ax;
                max_v = xb[j];
            }
        }
        if (amax == 0.0f) {
            bm_memset(&y[i], 0, sizeof(y[i]));
            continue;
        }
        const float iscale = -127.0f / max_v;
        for (uint32_t j = 0; j < BM_QK_K; ++j) {
            y[i].qs[j] = round_q8_elem(iscale * xb[j]);
        }
        for (uint32_t g = 0; g < BM_QK_K / 16u; ++g) {
            int32_t bsum = 0;
            for (uint32_t l = 0; l < 16u; ++l) {
                bsum += (int32_t)y[i].qs[g * 16u + l];
            }
            y[i].bsums[g] = (int16_t)bsum;
        }
        y[i].d = 1.0f / iscale;
    }
}

static inline void get_scale_min_k4(uint32_t j, const uint8_t q[BM_K_SCALE_SIZE], uint8_t * out_d, uint8_t * out_m) {
    if (j < 4u) {
        *out_d = (uint8_t)(q[j] & 63u);
        *out_m = (uint8_t)(q[j + 4u] & 63u);
    } else {
        *out_d = (uint8_t)((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *out_m = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

void bm_dequant_q8_0(const struct bm_block_q8_0 * src, float * dst, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        const float d = bm_fp16_to_f32(src[ib].d);
        float * out = dst + (size_t)ib * BM_QK_32;
        for (uint32_t j = 0; j < BM_QK_32; ++j) {
            out[j] = (float)src[ib].qs[j] * d;
        }
    }
}

void bm_dequant_q4_K(const struct bm_block_q4_K * src, float * dst, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        const float d = bm_fp16_to_f32(src[ib].d);
        const float dmin = bm_fp16_to_f32(src[ib].dmin);
        const uint8_t * q = src[ib].qs;
        float * out = dst + (size_t)ib * BM_QK_K;
        for (uint32_t g = 0; g < 4u; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(g * 2u + 0u, src[ib].scales, &sc0, &m0);
            get_scale_min_k4(g * 2u + 1u, src[ib].scales, &sc1, &m1);
            const float d1 = d * (float)sc0;
            const float dm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1;
            const float dm2 = dmin * (float)m1;
            for (uint32_t l = 0; l < 32u; ++l) {
                out[l] = d1 * (float)(q[l] & 0x0Fu) - dm1;
            }
            for (uint32_t l = 0; l < 32u; ++l) {
                out[32u + l] = d2 * (float)(q[l] >> 4) - dm2;
            }
            q += 32u;
            out += 64u;
        }
    }
}

void bm_dequant_q6_K(const struct bm_block_q6_K * src, float * dst, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        const float d = bm_fp16_to_f32(src[ib].d);
        const uint8_t * ql = src[ib].ql;
        const uint8_t * qh = src[ib].qh;
        const int8_t * sc = src[ib].scales;
        float * out = dst + (size_t)ib * BM_QK_K;
        for (uint32_t half = 0; half < 2u; ++half) {
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t is = l / 16u;
                const int32_t q1 = (int32_t)((ql[l + 0u] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int32_t q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int32_t q3 = (int32_t)((ql[l + 0u] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int32_t q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                out[l + 0u]  = d * (float)sc[is + 0u] * (float)q1;
                out[l + 32u] = d * (float)sc[is + 2u] * (float)q2;
                out[l + 64u] = d * (float)sc[is + 4u] * (float)q3;
                out[l + 96u] = d * (float)sc[is + 6u] * (float)q4;
            }
            out += 128u;
            ql += 64u;
            qh += 32u;
            sc += 8u;
        }
    }
}

float bm_dot_f32_scalar(const float * a, const float * b, uint32_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        s0 += a[i + 0u] * b[i + 0u];
        s1 += a[i + 1u] * b[i + 1u];
        s2 += a[i + 2u] * b[i + 2u];
        s3 += a[i + 3u] * b[i + 3u];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

float bm_dot_f16_scalar(const uint16_t * a, const float * b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        s += bm_fp16_to_f32(a[i]) * b[i];
    }
    return s;
}

float bm_dot_q4_0_q8_0_scalar(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        int32_t sumi0 = 0;
        int32_t sumi1 = 0;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t byte = w[ib].qs[j];
            const int32_t v0 = (int32_t)(byte & 0x0Fu) - 8;
            const int32_t v1 = (int32_t)(byte >> 4) - 8;
            sumi0 += v0 * (int32_t)x[ib].qs[j];
            sumi1 += v1 * (int32_t)x[ib].qs[j + 16u];
        }
        const int32_t sumi = sumi0 + sumi1;
        sumf += (float)sumi * bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d);
    }
    return sumf;
}

float bm_dot_q8_0_q8_0_scalar(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_32;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        int32_t sumi = 0;
        for (uint32_t j = 0; j < BM_QK_32; ++j) {
            sumi += (int32_t)w[ib].qs[j] * (int32_t)x[ib].qs[j];
        }
        sumf += (float)sumi * (bm_fp16_to_f32(w[ib].d) * bm_fp16_to_f32(x[ib].d));
    }
    return sumf;
}

float bm_dot_q4_K_q8_K_scalar(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        uint8_t sc[8];
        uint8_t mn[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            get_scale_min_k4(j, w[ib].scales, &sc[j], &mn[j]);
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
            for (uint32_t l = 0; l < 32u; ++l) {
                s_lo += (int32_t)(q4[l] & 0x0Fu) * (int32_t)q8[l];
                s_hi += (int32_t)(q4[l] >> 4) * (int32_t)q8[32u + l];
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

float bm_dot_q6_K_q8_K_scalar(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k) {
    const uint32_t nb = k / BM_QK_K;
    float sumf = 0.0f;
    for (uint32_t ib = 0; ib < nb; ++ib) {
        const uint8_t * ql = w[ib].ql;
        const uint8_t * qh = w[ib].qh;
        const int8_t * sc = w[ib].scales;
        const int8_t * q8 = x[ib].qs;
        int32_t block_sum = 0;

        for (uint32_t half = 0; half < 2u; ++half) {
            int32_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t is = l / 16u;
                const int32_t q1 = (int32_t)((ql[l + 0u] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int32_t q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int32_t q3 = (int32_t)((ql[l + 0u] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int32_t q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s[is + 0u] += q1 * (int32_t)q8[l + 0u];
                s[is + 2u] += q2 * (int32_t)q8[l + 32u];
                s[is + 4u] += q3 * (int32_t)q8[l + 64u];
                s[is + 6u] += q4 * (int32_t)q8[l + 96u];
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
    return sumf;
}

static inline float dot_f32_sel(const float * a, const float * b, uint32_t n, uint32_t use_simd) {
#if defined(__x86_64__) || defined(_M_X64)
    return use_simd ? bm_dot_f32_avx2(a, b, n) : bm_dot_f32_scalar(a, b, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return use_simd ? bm_dot_f32_neon(a, b, n) : bm_dot_f32_scalar(a, b, n);
#else
    (void)use_simd;
    return bm_dot_f32_scalar(a, b, n);
#endif
}

static inline float dot_f16_sel(const uint16_t * a, const float * b, uint32_t n, uint32_t use_simd) {
#if defined(__x86_64__) || defined(_M_X64)
    return use_simd ? bm_dot_f16_avx2(a, b, n) : bm_dot_f16_scalar(a, b, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return use_simd ? bm_dot_f16_neon(a, b, n) : bm_dot_f16_scalar(a, b, n);
#else
    (void)use_simd;
    return bm_dot_f16_scalar(a, b, n);
#endif
}

static inline float dot_q4_0_sel(const struct bm_block_q4_0 * w, const struct bm_block_q8_0 * x, uint32_t k, uint32_t use_simd) {
#if defined(__x86_64__) || defined(_M_X64)
    return use_simd ? bm_dot_q4_0_q8_0_avx2(w, x, k) : bm_dot_q4_0_q8_0_scalar(w, x, k);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return use_simd ? bm_dot_q4_0_q8_0_neon(w, x, k) : bm_dot_q4_0_q8_0_scalar(w, x, k);
#else
    (void)use_simd;
    return bm_dot_q4_0_q8_0_scalar(w, x, k);
#endif
}

static inline float dot_q8_0_sel(const struct bm_block_q8_0 * w, const struct bm_block_q8_0 * x, uint32_t k, uint32_t use_simd) {
#if defined(__x86_64__) || defined(_M_X64)
    return use_simd ? bm_dot_q8_0_q8_0_avx2(w, x, k) : bm_dot_q8_0_q8_0_scalar(w, x, k);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return use_simd ? bm_dot_q8_0_q8_0_neon(w, x, k) : bm_dot_q8_0_q8_0_scalar(w, x, k);
#else
    (void)use_simd;
    return bm_dot_q8_0_q8_0_scalar(w, x, k);
#endif
}

static inline float dot_q4_K_sel(const struct bm_block_q4_K * w, const struct bm_block_q8_K * x, uint32_t k, uint32_t use_simd) {
#if defined(__x86_64__) || defined(_M_X64)
    return use_simd ? bm_dot_q4_K_q8_K_avx2(w, x, k) : bm_dot_q4_K_q8_K_scalar(w, x, k);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return use_simd ? bm_dot_q4_K_q8_K_neon(w, x, k) : bm_dot_q4_K_q8_K_scalar(w, x, k);
#else
    (void)use_simd;
    return bm_dot_q4_K_q8_K_scalar(w, x, k);
#endif
}

static inline float dot_q6_K_sel(const struct bm_block_q6_K * w, const struct bm_block_q8_K * x, uint32_t k, uint32_t use_simd) {
#if defined(__x86_64__) || defined(_M_X64)
    return use_simd ? bm_dot_q6_K_q8_K_avx2(w, x, k) : bm_dot_q6_K_q8_K_scalar(w, x, k);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return use_simd ? bm_dot_q6_K_q8_K_neon(w, x, k) : bm_dot_q6_K_q8_K_scalar(w, x, k);
#else
    (void)use_simd;
    return bm_dot_q6_K_q8_K_scalar(w, x, k);
#endif
}

struct gemv_range_ctx {
    const struct bm_tensor_view * w;
    const float * x;
    const struct bm_block_q8_0 * x_q8;
    const struct bm_block_q8_K * x_q8_k;
    float * y;
    uint32_t use_simd;
};

static void gemv_range_worker(void * vctx, uint32_t lo, uint32_t hi, uint32_t worker_idx) {
    (void)worker_idx;
    const struct gemv_range_ctx * g = (const struct gemv_range_ctx *)vctx;
    const struct bm_tensor_view * w = g->w;
    const uint32_t cols = (uint32_t)w->ne[0];
    const uint8_t * base = (const uint8_t *)w->data;
    const uint32_t use_simd = g->use_simd;
    float * y = g->y;

    switch (w->dtype) {
        case BM_TYPE_F32: {
            const size_t stride = (size_t)cols * sizeof(float);
            for (uint32_t r = lo; r < hi; ++r) {
                const float * row = (const float *)(base + (size_t)r * stride);
                y[r] = dot_f32_sel(row, g->x, cols, use_simd);
            }
            break;
        }
        case BM_TYPE_F16: {
            const size_t stride = (size_t)cols * sizeof(uint16_t);
            for (uint32_t r = lo; r < hi; ++r) {
                const uint16_t * row = (const uint16_t *)(base + (size_t)r * stride);
                y[r] = dot_f16_sel(row, g->x, cols, use_simd);
            }
            break;
        }
        case BM_TYPE_Q4_0: {
            const uint32_t nb = cols / BM_QK_32;
            const size_t stride = (size_t)nb * sizeof(struct bm_block_q4_0);
            for (uint32_t r = lo; r < hi; ++r) {
                const struct bm_block_q4_0 * row = (const struct bm_block_q4_0 *)(base + (size_t)r * stride);
                y[r] = dot_q4_0_sel(row, g->x_q8, cols, use_simd);
            }
            break;
        }
        case BM_TYPE_Q8_0: {
            const uint32_t nb = cols / BM_QK_32;
            const size_t stride = (size_t)nb * sizeof(struct bm_block_q8_0);
            for (uint32_t r = lo; r < hi; ++r) {
                const struct bm_block_q8_0 * row = (const struct bm_block_q8_0 *)(base + (size_t)r * stride);
                y[r] = dot_q8_0_sel(row, g->x_q8, cols, use_simd);
            }
            break;
        }
        case BM_TYPE_Q4_K: {
            const uint32_t nb = cols / BM_QK_K;
            const size_t stride = (size_t)nb * sizeof(struct bm_block_q4_K);
            for (uint32_t r = lo; r < hi; ++r) {
                const struct bm_block_q4_K * row = (const struct bm_block_q4_K *)(base + (size_t)r * stride);
                y[r] = dot_q4_K_sel(row, g->x_q8_k, cols, use_simd);
            }
            break;
        }
        case BM_TYPE_Q6_K: {
            const uint32_t nb = cols / BM_QK_K;
            const size_t stride = (size_t)nb * sizeof(struct bm_block_q6_K);
            for (uint32_t r = lo; r < hi; ++r) {
                const struct bm_block_q6_K * row = (const struct bm_block_q6_K *)(base + (size_t)r * stride);
                y[r] = dot_q6_K_sel(row, g->x_q8_k, cols, use_simd);
            }
            break;
        }
        default:
            break;
    }
}

void bm_gemv_dispatch(
    const struct bm_tensor_view * w,
    const float * x,
    const struct bm_block_q8_0 * x_q8,
    const struct bm_block_q8_K * x_q8_k,
    float * y,
    uint32_t lo,
    uint32_t hi,
    uint32_t use_simd)
{
    if (!w || !y || lo >= hi) {
        return;
    }
    struct gemv_range_ctx gctx;
    gctx.w = w;
    gctx.x = x;
    gctx.x_q8 = x_q8;
    gctx.x_q8_k = x_q8_k;
    gctx.y = y;
    gctx.use_simd = use_simd;
    bm_smp_parallel_for(lo, hi, gemv_range_worker, &gctx);
}

void bm_gemv(const struct bm_matrix * w, const float * x, float * y, uint32_t lo, uint32_t hi) {
    if (!w || !w->data || !x || !y || lo >= hi || hi > w->rows) {
        return;
    }
    struct bm_tensor_view tv;
    tv.data = w->data;
    tv.dtype = w->dtype;
    tv.n_dims = 2;
    tv.ne[0] = w->cols;
    tv.ne[1] = w->rows;
    tv.ne[2] = 1;
    tv.ne[3] = 1;
    tv.nbytes = (size_t)w->rows * w->row_bytes;

    if (w->dtype == BM_TYPE_Q4_0 || w->dtype == BM_TYPE_Q8_0) {
        struct bm_block_q8_0 x_q8[32]; /* 1088 bytes: stays well below 4 KiB __chkstk threshold */
        if ((w->cols % BM_QK_32) != 0u) {
            return;
        }
        for (uint32_t r = lo; r < hi; ++r) {
            y[r] = 0.0f;
        }
        const uint8_t * base = (const uint8_t *)w->data;
        const size_t blk_sz = (w->dtype == BM_TYPE_Q4_0)
            ? sizeof(struct bm_block_q4_0) : sizeof(struct bm_block_q8_0);
        for (uint32_t k0 = 0u; k0 < w->cols; k0 += 1024u) {
            uint32_t chunk_k = w->cols - k0;
            if (chunk_k > 1024u) chunk_k = 1024u;
            uint32_t blk0 = k0 / BM_QK_32;
            bm_quantize_row_q8_0(x + k0, x_q8, chunk_k);
            for (uint32_t r = lo; r < hi; ++r) {
                const uint8_t * row_blk = base + (size_t)r * w->row_bytes + (size_t)blk0 * blk_sz;
                if (w->dtype == BM_TYPE_Q4_0) {
                    y[r] += bm_dot_q4_0_q8_0_scalar((const struct bm_block_q4_0 *)row_blk, x_q8, chunk_k);
                } else {
                    y[r] += bm_dot_q8_0_q8_0_scalar((const struct bm_block_q8_0 *)row_blk, x_q8, chunk_k);
                }
            }
        }
    } else if (w->dtype == BM_TYPE_Q4_K || w->dtype == BM_TYPE_Q6_K) {
        struct bm_block_q8_K x_q8_k[4]; /* 1168 bytes: well below 4 KiB __chkstk threshold */
        if ((w->cols % BM_QK_K) != 0u) {
            return;
        }
        for (uint32_t r = lo; r < hi; ++r) {
            y[r] = 0.0f;
        }
        const uint8_t * base = (const uint8_t *)w->data;
        const size_t blk_sz = (w->dtype == BM_TYPE_Q4_K)
            ? sizeof(struct bm_block_q4_K) : sizeof(struct bm_block_q6_K);
        for (uint32_t k0 = 0u; k0 < w->cols; k0 += 1024u) {
            uint32_t chunk_k = w->cols - k0;
            if (chunk_k > 1024u) chunk_k = 1024u;
            uint32_t blk0 = k0 / BM_QK_K;
            bm_quantize_row_q8_K(x + k0, x_q8_k, chunk_k);
            for (uint32_t r = lo; r < hi; ++r) {
                const uint8_t * row_blk = base + (size_t)r * w->row_bytes + (size_t)blk0 * blk_sz;
                if (w->dtype == BM_TYPE_Q4_K) {
                    y[r] += bm_dot_q4_K_q8_K_scalar((const struct bm_block_q4_K *)row_blk, x_q8_k, chunk_k);
                } else {
                    y[r] += bm_dot_q6_K_q8_K_scalar((const struct bm_block_q6_K *)row_blk, x_q8_k, chunk_k);
                }
            }
        }
    } else {
        bm_gemv_dispatch(&tv, x, NULL, NULL, y, lo, hi, 0u);
    }
}
