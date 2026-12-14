#include "model.h"

#ifdef __clang__
#pragma clang fp contract(fast)
#endif

typedef float v8f32 __attribute__((vector_size(32), aligned(1)));
typedef int32_t v8i32 __attribute__((vector_size(32), aligned(1)));
typedef int16_t v16i16 __attribute__((vector_size(32), aligned(1)));
typedef char v32c __attribute__((vector_size(32), aligned(1)));
typedef int8_t v32i8 __attribute__((vector_size(32), aligned(1)));
typedef int8_t v16i8 __attribute__((vector_size(16), aligned(1)));
typedef uint8_t v16u8 __attribute__((vector_size(16), aligned(1)));

static inline float hsum_v8f32(v8f32 v) {
    float arr[8];
    bm_memcpy(arr, &v, sizeof(arr));
    return ((arr[0] + arr[1]) + (arr[2] + arr[3])) + ((arr[4] + arr[5]) + (arr[6] + arr[7]));
}

float bm_dot_f32_avx2(const float * a, const float * b, uint32_t n) {
    v8f32 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        v8f32 va;
        v8f32 vb;
        bm_memcpy(&va, a + i, sizeof(va));
        bm_memcpy(&vb, b + i, sizeof(vb));
        acc = va * vb + acc;
    }
    float sum = hsum_v8f32(acc);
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
        v8f32 va = {
            bm_fp16_to_f32(a[i + 0u]),
            bm_fp16_to_f32(a[i + 1u]),
            bm_fp16_to_f32(a[i + 2u]),
            bm_fp16_to_f32(a[i + 3u]),
            bm_fp16_to_f32(a[i + 4u]),
            bm_fp16_to_f32(a[i + 5u]),
            bm_fp16_to_f32(a[i + 6u]),
            bm_fp16_to_f32(a[i + 7u])
        };
        v8f32 vb;
        bm_memcpy(&vb, b + i, sizeof(vb));
        acc = va * vb + acc;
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
        v16u8 raw16;
        bm_memcpy(&raw16, w[ib].qs, sizeof(raw16));
        v16u8 lo = raw16 & (uint8_t)0x0Fu;
        v16u8 hi = raw16 >> (uint8_t)4;
        v32i8 qx = __builtin_shufflevector(
            (v16i8)lo, (v16i8)hi,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
        qx = qx - off;

        v32i8 qy;
        bm_memcpy(&qy, x[ib].qs, sizeof(qy));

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
        v32i8 qx;
        v32i8 qy;
        bm_memcpy(&qx, w[ib].qs, sizeof(qx));
        bm_memcpy(&qy, x[ib].qs, sizeof(qy));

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
