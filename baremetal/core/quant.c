#include "model.h"

static inline uint32_t q_f32_to_bits(float f) {
    uint32_t u = 0;
    bm_memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float q_bits_to_f32(uint32_t u) {
    float f = 0.0f;
    bm_memcpy(&f, &u, sizeof(f));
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
    /* IEEE-754 round-half-to-even matching x86 ggml quantize_row_q8_0 */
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

void bm_gemv_dispatch(
    const struct bm_tensor_view * w,
    const float * x,
    const struct bm_block_q8_0 * x_q8,
    float * y,
    uint32_t lo,
    uint32_t hi,
    uint32_t use_avx2)
{
    const uint32_t cols = (uint32_t)w->ne[0];
    const uint8_t * base = (const uint8_t *)w->data;
    switch (w->dtype) {
        case BM_TYPE_F32: {
            const size_t stride = (size_t)cols * sizeof(float);
            for (uint32_t r = lo; r < hi; ++r) {
                const float * row = (const float *)(base + (size_t)r * stride);
                y[r] = use_avx2 ? bm_dot_f32_avx2(row, x, cols) : bm_dot_f32_scalar(row, x, cols);
            }
            break;
        }
        case BM_TYPE_F16: {
            const size_t stride = (size_t)cols * sizeof(uint16_t);
            for (uint32_t r = lo; r < hi; ++r) {
                const uint16_t * row = (const uint16_t *)(base + (size_t)r * stride);
                y[r] = use_avx2 ? bm_dot_f16_avx2(row, x, cols) : bm_dot_f16_scalar(row, x, cols);
            }
            break;
        }
        case BM_TYPE_Q4_0: {
            const uint32_t nb = cols / BM_QK_32;
            const size_t stride = (size_t)nb * sizeof(struct bm_block_q4_0);
            for (uint32_t r = lo; r < hi; ++r) {
                const struct bm_block_q4_0 * row = (const struct bm_block_q4_0 *)(base + (size_t)r * stride);
                y[r] = use_avx2 ? bm_dot_q4_0_q8_0_avx2(row, x_q8, cols) : bm_dot_q4_0_q8_0_scalar(row, x_q8, cols);
            }
            break;
        }
        case BM_TYPE_Q8_0: {
            const uint32_t nb = cols / BM_QK_32;
            const size_t stride = (size_t)nb * sizeof(struct bm_block_q8_0);
            for (uint32_t r = lo; r < hi; ++r) {
                const struct bm_block_q8_0 * row = (const struct bm_block_q8_0 *)(base + (size_t)r * stride);
                y[r] = use_avx2 ? bm_dot_q8_0_q8_0_avx2(row, x_q8, cols) : bm_dot_q8_0_q8_0_scalar(row, x_q8, cols);
            }
            break;
        }
        default:
            break;
    }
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
    } else {
        bm_gemv_dispatch(&tv, x, NULL, y, lo, hi, 0u);
    }
}
