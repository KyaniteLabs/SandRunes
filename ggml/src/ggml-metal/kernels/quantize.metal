#include "common.h"
#include "dequantize.h"
#include "quantize.h"

static inline device char * cpy_dst_row(
        constant ggml_metal_kargs_cpy & args,
        device char * dst,
        int32_t i01,
        int32_t i02,
        int32_t i03,
        int32_t dstep = 1,
        int32_t i00   = 0) {
    if (args.ne00 == args.ne0 && args.ne01 == args.ne1 && args.ne02 == args.ne2) {
        return dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1 + (i00 / dstep)*args.nb0;
    }

    const uint64_t ne0   = (uint64_t) args.ne0;
    const uint64_t ne10  = (uint64_t) args.ne1 * ne0;
    const uint64_t ne210 = (uint64_t) args.ne2 * ne10;
    const uint64_t n     = (((uint64_t) i03 * (uint64_t) args.ne02 + (uint64_t) i02) * (uint64_t) args.ne01 + (uint64_t) i01) * (uint64_t) args.ne00 + (uint64_t) i00;

    if (n <= 0xffffffffULL && ne210 <= 0xffffffffULL) {
        const uint32_t n32    = (uint32_t) n;
        const uint32_t ne0u   = (uint32_t) ne0;
        const uint32_t ne10u  = (uint32_t) ne10;
        const uint32_t ne210u = (uint32_t) ne210;
        const uint32_t i3 = n32 < ne210u ? 0 : n32 / ne210u;
        const uint32_t r2 = n32 - i3 * ne210u;
        const uint32_t i2 = r2 < ne10u ? 0 : r2 / ne10u;
        const uint32_t r1 = r2 - i2 * ne10u;
        const uint32_t i1 = r1 / ne0u;
        const uint32_t i0 = (r1 - i1 * ne0u) / (uint32_t) dstep;
        return dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;
    }

    const uint64_t i3 = n / ne210;
    const uint64_t r2 = n - i3 * ne210;
    const uint64_t i2 = r2 / ne10;
    const uint64_t r1 = r2 - i2 * ne10;
    const uint64_t i1 = r1 / ne0;
    const uint64_t i0 = (r1 - i1 * ne0) / (uint64_t) dstep;
    return dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;
}

// 16-byte float load that is safe for any byte alignment (packed fallback)
static inline float4 cpy_load_f4(device const char * p) {
    if (((size_t) p & 15) == 0) {
        return *(device const float4 *) p;
    }
    return float4(*(device const packed_float4 *) p);
}

template<typename T, int N>
static inline vec<T, N> cpy_load_vec(device const char * p) {
    if (((size_t) p & (sizeof(vec<T, N>) - 1)) == 0) {
        return *(device const vec<T, N> *) p;
    }
    vec<T, N> r;
    for (int i = 0; i < N; ++i) {
        r[i] = *(device const T *)(p + i*sizeof(T));
    }
    return r;
}

template<typename T, int N>
static inline void cpy_store_vec(device char * p, const vec<T, N> v) {
    if (((size_t) p & (sizeof(vec<T, N>) - 1)) == 0) {
        *(device vec<T, N> *) p = v;
        return;
    }
    for (int i = 0; i < N; ++i) {
        *(device T *)(p + i*sizeof(T)) = v[i];
    }
}

// vectorized variant of kernel_cpy_t_t for contiguous rows (nb00 == sizeof(T0), nb0 == sizeof(T1), ne00 % N == 0):
// N elements per thread, chunk index fastest so consecutive threadgroups stream consecutive memory
template<typename T0, typename T1, int N>
kernel void kernel_cpy_t_t_vec(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t nw0 = (int32_t) ((args.nk0 + ntg[0] - 1) / ntg[0]);
    const int32_t i01 = (int32_t) (tgpig[0] / nw0)*ntg[1] + tpitg.y;
    const int32_t iw0 = tgpig[0] % nw0;

    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i00 = iw0*ntg[0] + tpitg.x;

    if (i00 < args.nk0) {
        device const char * src = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + (i00*N)*args.nb00;
        device       char * d   = cpy_dst_row(args, dst, i01, i02, i03, 1, i00*N);

        cpy_store_vec<T1, N>(d, vec<T1, N>(cpy_load_vec<T0, N>(src)));
    }
}

typedef decltype(kernel_cpy_t_t_vec<float, float, 4>) kernel_cpy_t_vec;

template [[host_name("kernel_cpy_f32_f32_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<float,   float,   4>;
template [[host_name("kernel_cpy_f32_f16_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<float,   half,    8>;
template [[host_name("kernel_cpy_f32_i32_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<float,   int32_t, 4>;
template [[host_name("kernel_cpy_i32_f32_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<int32_t, float,   4>;
template [[host_name("kernel_cpy_i32_i32_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<int32_t, int32_t, 4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_f32_bf16_vec")]]  kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<float,   bfloat,  8>;
#endif
template [[host_name("kernel_cpy_f16_f32_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<half,    float,   4>;
template [[host_name("kernel_cpy_f16_f16_vec")]]   kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<half,    half,    8>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_bf16_f32_vec")]]  kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<bfloat,  float,   4>;
template [[host_name("kernel_cpy_bf16_bf16_vec")]] kernel kernel_cpy_t_vec kernel_cpy_t_t_vec<bfloat,  bfloat,  8>;
#endif

template<typename T0, typename T1>
kernel void kernel_cpy_t_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    device char * dst_data = cpy_dst_row(args, dst, i01, i02, i03);

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.ne00;) {
        device const T0 * src = (device T0 *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        *(device T1 *)(dst_data + i00*args.nb0) = (T1) src[0];
        break;
    }
}

typedef decltype(kernel_cpy_t_t<float, float>) kernel_cpy_t;

template [[host_name("kernel_cpy_f32_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   float>;
template [[host_name("kernel_cpy_f32_f16")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   half>;
template [[host_name("kernel_cpy_f32_i32")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   int32_t>;
template [[host_name("kernel_cpy_i32_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<int32_t, float>;
template [[host_name("kernel_cpy_i32_i32")]]   kernel kernel_cpy_t kernel_cpy_t_t<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_f32_bf16")]]  kernel kernel_cpy_t kernel_cpy_t_t<float,   bfloat>;
#endif
template [[host_name("kernel_cpy_f16_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<half,    float>;
template [[host_name("kernel_cpy_f16_f16")]]   kernel kernel_cpy_t kernel_cpy_t_t<half,    half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_bf16_f32")]]  kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  float>;
template [[host_name("kernel_cpy_bf16_bf16")]] kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  bfloat>;
#endif

template<short QK,
         typename block_q,
         void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_cpy_f32_q(
        constant ggml_metal_kargs_cpy & args,
        device const char * src0,
        device char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    device block_q * dst_data = (device block_q *)(cpy_dst_row(args, dst, i01, i02, i03, QK));

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        device const float * src = (device const float *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + (i00*QK)*args.nb00);

        quantize_func(src, dst_data[i00]);

        break;
    }
}

typedef decltype(kernel_cpy_f32_q<QK8_0,  block_q8_0,  quantize_q8_0>)  cpy_f_q_t;

template [[host_name("kernel_cpy_f32_q8_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK8_0,  block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_cpy_f32_q1_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK1_0,  block_q1_0,   quantize_q1_0>;
template [[host_name("kernel_cpy_f32_q2_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK2_0,  block_q2_0,   quantize_q2_0>;
template [[host_name("kernel_cpy_f32_q4_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK4_0,  block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_cpy_f32_q4_1")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK4_1,  block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_cpy_f32_q5_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK5_0,  block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_cpy_f32_q5_1")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK5_1,  block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_cpy_f32_iq4_nl")]] kernel cpy_f_q_t kernel_cpy_f32_q<QK4_NL, block_iq4_nl, quantize_iq4_nl>;
template [[host_name("kernel_cpy_f32_tq2_0")]]  kernel cpy_f_q_t kernel_cpy_f32_q<QK_K,   block_tq2_0,  quantize_tq2_0>;

// SIMD-cooperative f32 -> QK32 block quantization (kernel_cpy_f32_q_simd)
//
// 8 lanes cooperate per 32-float block: lane sl owns src[4*sl .. 4*sl+3] which it loads with a
// single 16 B access (the source is read exactly once). 4 blocks per 32-lane SIMD group. The
// block-wide reductions are simd_shuffle_xor butterflies inside each 8-lane sub-group (masks
// 4, 2, 1): no threadgroup memory, no barriers. Lanes 0..3 hold the low nibbles (elements 0..15),
// lanes 4..7 the high nibbles (elements 16..31); the packed nibbles are exchanged with one
// simd_shuffle_xor(., 4) so lanes 0..3 write qs[0..15] as four 2-byte-safe ushort2 stores while
// lane 0 writes d (and m / qh). The arithmetic is identical to the scalar quantize_* helpers.

// keep the value from the lowest sub-lane index on exact |x| ties (matches the sequential
// j = 0..31 scan of quantize_q4_0 / quantize_q5_0)
static inline float cpy_simd_max_first(thread float & max, const ushort sl, const ushort m) {
    const float o  = simd_shuffle_xor(max, m);
    const float ao = fabs(o);
    const float a  = fabs(max);

    if (ao > a || (ao == a && (sl & m))) {
        max = o;
    }

    return max;
}

static inline float cpy_simd_min(thread float & v, const ushort m) {
    return v = min(v, simd_shuffle_xor(v, m));
}

static inline float cpy_simd_max(thread float & v, const ushort m) {
    return v = max(v, simd_shuffle_xor(v, m));
}

struct cpy_q4_0_simd {
    static inline float scale(const float4 v, const ushort sl, thread float & aux) {
#pragma METAL fp math_mode(safe)
        float amax = 0.0f;
        float max  = 0.0f;

        // sequential scan of the 4 lane-local elements (lowest j wins ties)
        {
            const float x = v.x;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }
        {
            const float x = v.y;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }
        {
            const float x = v.z;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }
        {
            const float x = v.w;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }

        max = cpy_simd_max_first(max, sl, 4);
        max = cpy_simd_max_first(max, sl, 2);
        max = cpy_simd_max_first(max, sl, 1);

        aux = 0.0f;

        return max / -8;
    }

    static inline uint pack(const float4 v, const float id, const thread float & aux) {
#pragma METAL fp math_mode(safe)
        const uint8_t xi0 = MIN(15, (int8_t)(v.x*id + 8.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(v.y*id + 8.5f));
        const uint8_t xi2 = MIN(15, (int8_t)(v.z*id + 8.5f));
        const uint8_t xi3 = MIN(15, (int8_t)(v.w*id + 8.5f));

        return (uint) xi0 | ((uint) xi1 << 8) | ((uint) xi2 << 16) | ((uint) xi3 << 24);
    }

    static inline void store(device block_q4_0 * dst, const ushort sl, const float d, const thread float & aux,
                             const uint nib, const bool active) {
        const uint hi = simd_shuffle_xor(nib, 4);

        if (!active || sl >= 4) {
            return;
        }

        const uint qs = (nib & 0x0F0F0F0Fu) | ((hi & 0x0F0F0F0Fu) << 4);

        *((device packed_ushort2 *)(dst->qs + 4*sl)) = packed_ushort2(ushort2(qs & 0xFFFFu, qs >> 16));

        if (sl == 0) {
            dst->d = d;
        }
    }
};

struct cpy_q4_1_simd {
    static inline float scale(const float4 v, const ushort sl, thread float & minv) {
#pragma METAL fp math_mode(safe)
        float mn = min(min(v.x, v.y), min(v.z, v.w));
        float mx = max(max(v.x, v.y), max(v.z, v.w));

        mn = cpy_simd_min(mn, 4);
        mn = cpy_simd_min(mn, 2);
        mn = cpy_simd_min(mn, 1);

        mx = cpy_simd_max(mx, 4);
        mx = cpy_simd_max(mx, 2);
        mx = cpy_simd_max(mx, 1);

        minv = mn;

        return (mx - mn) / ((1 << 4) - 1);
    }

    static inline uint pack(const float4 v, const float id, const thread float & minv) {
#pragma METAL fp math_mode(safe)
        const float x0 = (v.x - minv)*id;
        const float x1 = (v.y - minv)*id;
        const float x2 = (v.z - minv)*id;
        const float x3 = (v.w - minv)*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 0.5f));
        const uint8_t xi2 = MIN(15, (int8_t)(x2 + 0.5f));
        const uint8_t xi3 = MIN(15, (int8_t)(x3 + 0.5f));

        return (uint) xi0 | ((uint) xi1 << 8) | ((uint) xi2 << 16) | ((uint) xi3 << 24);
    }

    static inline void store(device block_q4_1 * dst, const ushort sl, const float d, const thread float & minv,
                             const uint nib, const bool active) {
        const uint hi = simd_shuffle_xor(nib, 4);

        if (!active || sl >= 4) {
            return;
        }

        const uint qs = (nib & 0x0F0F0F0Fu) | ((hi & 0x0F0F0F0Fu) << 4);

        *((device packed_ushort2 *)(dst->qs + 4*sl)) = packed_ushort2(ushort2(qs & 0xFFFFu, qs >> 16));

        if (sl == 0) {
            dst->d = d;
            dst->m = minv;
        }
    }
};

struct cpy_q5_0_simd {
    static inline float scale(const float4 v, const ushort sl, thread float & aux) {
#pragma METAL fp math_mode(safe)
        float amax = 0.0f;
        float max  = 0.0f;

        {
            const float x = v.x;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }
        {
            const float x = v.y;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }
        {
            const float x = v.z;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }
        {
            const float x = v.w;
            if (amax < fabs(x)) { amax = fabs(x); max = x; }
        }

        max = cpy_simd_max_first(max, sl, 4);
        max = cpy_simd_max_first(max, sl, 2);
        max = cpy_simd_max_first(max, sl, 1);

        aux = 0.0f;

        return max / -16;
    }

    static inline uint pack(const float4 v, const float id, const thread float & aux) {
#pragma METAL fp math_mode(safe)
        const uint8_t xi0 = MIN(31, (int8_t)(v.x*id + 16.5f));
        const uint8_t xi1 = MIN(31, (int8_t)(v.y*id + 16.5f));
        const uint8_t xi2 = MIN(31, (int8_t)(v.z*id + 16.5f));
        const uint8_t xi3 = MIN(31, (int8_t)(v.w*id + 16.5f));

        return (uint) xi0 | ((uint) xi1 << 8) | ((uint) xi2 << 16) | ((uint) xi3 << 24);
    }

    static inline void store(device block_q5_0 * dst, const ushort sl, const float d, const thread float & aux,
                             const uint nib, const bool active) {
        const uint hi = simd_shuffle_xor(nib, 4);

        // qh bit 4*sl + k = bit 4 of the k-th lane-local quant
        uint qh = ((nib >>  4) & 1u) | (((nib >> 12) & 1u) << 1) | (((nib >> 20) & 1u) << 2) | (((nib >> 28) & 1u) << 3);
        qh <<= 4*sl;
        qh |= simd_shuffle_xor(qh, 4);
        qh |= simd_shuffle_xor(qh, 2);
        qh |= simd_shuffle_xor(qh, 1);

        if (!active) {
            return;
        }

        if (sl < 4) {
            const uint qs = (nib & 0x0F0F0F0Fu) | ((hi & 0x0F0F0F0Fu) << 4);

            *((device packed_ushort2 *)(dst->qs + 4*sl)) = packed_ushort2(ushort2(qs & 0xFFFFu, qs >> 16));
        }

        if (sl == 0) {
            dst->d = d;

            *((device packed_ushort2 *)(dst->qh)) = packed_ushort2(ushort2(qh & 0xFFFFu, qh >> 16));
        }
    }
};

struct cpy_q5_1_simd {
    static inline float scale(const float4 v, const ushort sl, thread float & minv) {
#pragma METAL fp math_mode(safe)
        float mn = min(min(v.x, v.y), min(v.z, v.w));
        float mx = max(max(v.x, v.y), max(v.z, v.w));

        mn = cpy_simd_min(mn, 4);
        mn = cpy_simd_min(mn, 2);
        mn = cpy_simd_min(mn, 1);

        mx = cpy_simd_max(mx, 4);
        mx = cpy_simd_max(mx, 2);
        mx = cpy_simd_max(mx, 1);

        minv = mn;

        return (mx - mn) / 31;
    }

    static inline uint pack(const float4 v, const float id, const thread float & minv) {
#pragma METAL fp math_mode(safe)
        const float x0 = (v.x - minv)*id;
        const float x1 = (v.y - minv)*id;
        const float x2 = (v.z - minv)*id;
        const float x3 = (v.w - minv)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);
        const uint8_t xi2 = (uint8_t)(x2 + 0.5f);
        const uint8_t xi3 = (uint8_t)(x3 + 0.5f);

        return (uint) xi0 | ((uint) xi1 << 8) | ((uint) xi2 << 16) | ((uint) xi3 << 24);
    }

    static inline void store(device block_q5_1 * dst, const ushort sl, const float d, const thread float & minv,
                             const uint nib, const bool active) {
        const uint hi = simd_shuffle_xor(nib, 4);

        uint qh = ((nib >>  4) & 1u) | (((nib >> 12) & 1u) << 1) | (((nib >> 20) & 1u) << 2) | (((nib >> 28) & 1u) << 3);
        qh <<= 4*sl;
        qh |= simd_shuffle_xor(qh, 4);
        qh |= simd_shuffle_xor(qh, 2);
        qh |= simd_shuffle_xor(qh, 1);

        if (!active) {
            return;
        }

        if (sl < 4) {
            const uint qs = (nib & 0x0F0F0F0Fu) | ((hi & 0x0F0F0F0Fu) << 4);

            *((device packed_ushort2 *)(dst->qs + 4*sl)) = packed_ushort2(ushort2(qs & 0xFFFFu, qs >> 16));
        }

        if (sl == 0) {
            dst->d = d;
            dst->m = minv;

            *((device packed_ushort2 *)(dst->qh)) = packed_ushort2(ushort2(qh & 0xFFFFu, qh >> 16));
        }
    }
};

struct cpy_q8_0_simd {
    static inline float scale(const float4 v, const ushort sl, thread float & aux) {
#pragma METAL fp math_mode(safe)
        float amax = MAX(MAX(fabs(v.x), fabs(v.y)), MAX(fabs(v.z), fabs(v.w)));

        amax = cpy_simd_max(amax, 4);
        amax = cpy_simd_max(amax, 2);
        amax = cpy_simd_max(amax, 1);

        aux = 0.0f;

        return amax / ((1 << 7) - 1);
    }

    static inline uint pack(const float4 v, const float id, const thread float & aux) {
#pragma METAL fp math_mode(safe)
        const int8_t q0 = round(v.x*id);
        const int8_t q1 = round(v.y*id);
        const int8_t q2 = round(v.z*id);
        const int8_t q3 = round(v.w*id);

        return (uint) (uint8_t) q0 | ((uint) (uint8_t) q1 << 8) | ((uint) (uint8_t) q2 << 16) | ((uint) (uint8_t) q3 << 24);
    }

    static inline void store(device block_q8_0 * dst, const ushort sl, const float d, const thread float & aux,
                             const uint nib, const bool active) {
        if (!active) {
            return;
        }

        // each lane owns qs[4*sl .. 4*sl+3]
        *((device packed_ushort2 *)(dst->qs + 4*sl)) = packed_ushort2(ushort2(nib & 0xFFFFu, nib >> 16));

        if (sl == 0) {
            dst->d = d;
        }
    }
};

// args.nk0 = blocks per source row (ne00 / 32). Blocks are assigned flat within each (i02, i03)
// plane so that consecutive threadgroups always stream consecutive memory for contiguous sources.
// Each 8-lane sub-group quantizes BPL consecutive blocks (independent chains -> latency hiding).
template<typename block_q, typename policy, int BPL>
kernel void kernel_cpy_f32_q_simd(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];

    const uint   nk0  = (uint) args.nk0;
    const uint   nfb  = nk0*(uint) args.ne01;
    const uint   fb0  = (tgpig[0]*(ntg[0]/8) + tiitg/8)*BPL;
    const ushort sl   = tiisg & 7;

    const uint   i010 = fb0 < nfb ? fb0 / nk0 : 0;
    const uint   blk0 = fb0 < nfb ? fb0 - i010*nk0 : 0;

    device const char * src_pl = src0 + i03*args.nb03 + i02*args.nb02;

    float4  v[BPL];
    uint    blk[BPL];
    int32_t i01[BPL];
    bool    act[BPL];

    for (int b = 0; b < BPL; ++b) {
        if (b == 0) {
            i01[b] = i010;
            blk[b] = blk0;
        } else {
            const bool next_row = blk[b-1] + 1 >= nk0;
            i01[b] = next_row ? i01[b-1] + 1 : i01[b-1];
            blk[b] = next_row ? 0 : blk[b-1] + 1;
        }

        act[b] = fb0 + b < nfb;
        v[b]   = 0.0f;

        if (act[b]) {
            v[b] = cpy_load_f4(src_pl + i01[b]*args.nb01 + blk[b]*32*args.nb00 + 4*sl*args.nb00);
        }
    }

    for (int b = 0; b < BPL; ++b) {
        thread float aux = 0.0f;
        const float d   = policy::scale(v[b], sl, aux);
        const float id  = d ? 1.0f/d : 0.0f;
        const uint  nib = policy::pack(v[b], id, aux);

        device block_q * dst_blk = act[b]
            ? (device block_q *) cpy_dst_row(args, dst, i01[b], i02, i03, 32, (int32_t) (blk[b]*32))
            : nullptr;

        policy::store(dst_blk, sl, d, aux, nib, act[b]);
    }
}

typedef decltype(kernel_cpy_f32_q_simd<block_q8_0, cpy_q8_0_simd, 4>) cpy_f_q_simd_t;

template [[host_name("kernel_cpy_f32_q8_0_simd")]] kernel cpy_f_q_simd_t kernel_cpy_f32_q_simd<block_q8_0, cpy_q8_0_simd, 4>;
template [[host_name("kernel_cpy_f32_q4_0_simd")]] kernel cpy_f_q_simd_t kernel_cpy_f32_q_simd<block_q4_0, cpy_q4_0_simd, 4>;
template [[host_name("kernel_cpy_f32_q4_1_simd")]] kernel cpy_f_q_simd_t kernel_cpy_f32_q_simd<block_q4_1, cpy_q4_1_simd, 4>;
template [[host_name("kernel_cpy_f32_q5_0_simd")]] kernel cpy_f_q_simd_t kernel_cpy_f32_q_simd<block_q5_0, cpy_q5_0_simd, 4>;
template [[host_name("kernel_cpy_f32_q5_1_simd")]] kernel cpy_f_q_simd_t kernel_cpy_f32_q_simd<block_q5_1, cpy_q5_1_simd, 4>;

template<typename T4x4, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread T4x4 &)>
kernel void kernel_cpy_q_f32(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    device const block_q * src_data = (device const block_q *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T4x4    * dst_data = (device       T4x4    *)cpy_dst_row(args, dst, i01, i02, i03);

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        T4x4 temp;
        dequantize_func(src_data + i00/nl, i00%nl, temp);
        dst_data[i00] = temp;

        break;
    }
}

typedef decltype(kernel_cpy_q_f32<float4x4, block_q4_0, 2, dequantize_q4_0>) cpy_q_f_t;

template [[host_name("kernel_cpy_q1_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q1_0, 8, dequantize_q1_0>;
template [[host_name("kernel_cpy_q2_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q2_0, 4, dequantize_q2_0>;
template [[host_name("kernel_cpy_q4_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_cpy_q4_1_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_cpy_q5_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_cpy_q5_1_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_cpy_q8_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_cpy_nvfp4_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_nvfp4, 4, dequantize_nvfp4>;

template [[host_name("kernel_cpy_tq2_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_tq2_0, QK_NL, dequantize_tq2_0>;

template [[host_name("kernel_cpy_q1_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q1_0, 8, dequantize_q1_0>;
template [[host_name("kernel_cpy_q2_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q2_0, 4, dequantize_q2_0>;
template [[host_name("kernel_cpy_q4_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_cpy_q4_1_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_cpy_q5_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_cpy_q5_1_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_cpy_q8_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_cpy_nvfp4_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_nvfp4, 4, dequantize_nvfp4>;

template [[host_name("kernel_cpy_tq2_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_tq2_0, QK_NL, dequantize_tq2_0>;

template<typename T>
static void concat_copy(device const char * src, device char * dst, const int n, const int tid, const int nth) {
    if (n <= 0) {
        return;
    }

    constexpr int N = 16/sizeof(T);
    typedef vec<T, N> T16;

    device const T * x = (device const T *)src;
    device       T * y = (device       T *)dst;

    const size_t rx = (size_t)x % 16;

    if (rx != (size_t)y % 16 || rx % sizeof(T) != 0) {
        for (int i = tid; i < n; i += nth) {
            y[i] = x[i];
        }

        return;
    }

    const int np  = min((int)(((16 - rx) % 16)/sizeof(T)), n);
    const int n16 = (n - np)/N;

    for (int i = tid; i < np; i += nth) {
        y[i] = x[i];
    }

    device const T16 * x16 = (device const T16 *)(x + np);
    device       T16 * y16 = (device       T16 *)(y + np);

    for (int i = tid; i < n16; i += nth) {
        y16[i] = x16[i];
    }

    for (int i = np + n16*N + tid; i < n; i += nth) {
        y[i] = x[i];
    }
}

template<typename T>
kernel void kernel_concat(
        constant ggml_metal_kargs_concat & args,
        device  const char * src0,
        device  const char * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = ntg.y == 1 ? tgpig.x/args.nc0 : tgpig.x*ntg.y + tpitg.y;
    const int ic = ntg.y == 1 ? tgpig.x%args.nc0 : 0;

    if (i1 >= args.ne1) {
        return;
    }

    const int o0 = args.dim == 0 ? args.ne00 : 0;
    const int o1 = args.dim == 1 ? args.ne01 : 0;
    const int o2 = args.dim == 2 ? args.ne02 : 0;
    const int o3 = args.dim == 3 ? args.ne03 : 0;

    // chunk ic of nc0 along the row
    const int n0  = (args.ne0 + args.nc0 - 1)/args.nc0;
    const int i0b = ntg.y == 1 ? ic*n0 : 0;
    const int i0e = ntg.y == 1 ? min(args.ne0, (ic + 1)*n0) : args.ne0;

    if (args.nb0 == sizeof(T) && args.nb00 == sizeof(T) && args.nb10 == sizeof(T)) {
        const bool in0 = i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03;

        const int na = in0 ? min(i0e - i0b, max(0, args.ne00 - i0b)) : 0;
        const int nb = i0e - i0b - na;

        device const char * r0 = src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01;
        device const char * r1 = src1 + (i3 - o3)*args.nb13 + (i2 - o2)*args.nb12 + (i1 - o1)*args.nb11;
        device       char * rd = dst  + i3*args.nb3  + i2*args.nb2  + i1*args.nb1;

        concat_copy<T>(r0 + i0b*sizeof(T), rd + i0b*sizeof(T), na, tpitg.x, ntg.x);
        concat_copy<T>(r1 + (i0b + na - o0)*sizeof(T), rd + (i0b + na)*sizeof(T), nb, tpitg.x, ntg.x);

        return;
    }

    for (int i0 = i0b + tpitg.x; i0 < i0e; i0 += ntg.x) {
        device const T * x;

        if (i0 < args.ne00 && i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
            x = (device const T *)(src0 + (i3       )*args.nb03 + (i2       )*args.nb02 + (i1       )*args.nb01 + (i0       )*args.nb00);
        } else {
            x = (device const T *)(src1 + (i3 - o3)*args.nb13 + (i2 - o2)*args.nb12 + (i1 - o1)*args.nb11 + (i0 - o0)*args.nb10);
        }

        device T * y = (device T *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

        *y = *x;
    }
}

typedef decltype(kernel_concat<float>) kernel_concat_t;

template [[host_name("kernel_concat_f32")]]  kernel kernel_concat_t kernel_concat<float>;
template [[host_name("kernel_concat_f16")]]  kernel kernel_concat_t kernel_concat<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_concat_bf16")]] kernel kernel_concat_t kernel_concat<bfloat>;
#endif
template [[host_name("kernel_concat_i8")]]   kernel kernel_concat_t kernel_concat<char>;
template [[host_name("kernel_concat_i16")]]  kernel kernel_concat_t kernel_concat<short>;
template [[host_name("kernel_concat_i32")]]  kernel kernel_concat_t kernel_concat<int>;
template [[host_name("kernel_concat_i64")]]  kernel kernel_concat_t kernel_concat<long>;

template<typename block_q>
kernel void kernel_concat_q(
        constant ggml_metal_kargs_concat & args,
        device  const char * src0,
        device  const char * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    // note: for quantized types, the args are in units of blocks (nb0 == type_size)
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = ntg.y == 1 ? tgpig.x/args.nc0 : tgpig.x*ntg.y + tpitg.y;
    const int ic = ntg.y == 1 ? tgpig.x%args.nc0 : 0;

    if (i1 >= args.ne1) {
        return;
    }

    const int o0 = args.dim == 0 ? args.ne00 : 0;
    const int o1 = args.dim == 1 ? args.ne01 : 0;
    const int o2 = args.dim == 2 ? args.ne02 : 0;
    const int o3 = args.dim == 3 ? args.ne03 : 0;

    // chunk ic of nc0 along the row
    const int n0  = (args.ne0 + args.nc0 - 1)/args.nc0;
    const int i0e = min(args.ne0, (ic + 1)*n0);

    for (int i0 = ic*n0 + tpitg.x; i0 < i0e; i0 += ntg.x) {
        device const block_q * x;

        if (i0 < args.ne00 && i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
            x = (device const block_q *)(src0 + (i3       )*args.nb03 + (i2       )*args.nb02 + (i1       )*args.nb01 + (i0       )*args.nb00);
        } else {
            x = (device const block_q *)(src1 + (i3 - o3)*args.nb13 + (i2 - o2)*args.nb12 + (i1 - o1)*args.nb11 + (i0 - o0)*args.nb10);
        }

        device block_q * y = (device block_q *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

        *y = *x;
    }
}

typedef decltype(kernel_concat_q<block_q4_0>) kernel_concat_q_t;

template [[host_name("kernel_concat_q4_0")]] kernel kernel_concat_q_t kernel_concat_q<block_q4_0>;
template [[host_name("kernel_concat_q4_1")]] kernel kernel_concat_q_t kernel_concat_q<block_q4_1>;
template [[host_name("kernel_concat_q5_0")]] kernel kernel_concat_q_t kernel_concat_q<block_q5_0>;
template [[host_name("kernel_concat_q5_1")]] kernel kernel_concat_q_t kernel_concat_q<block_q5_1>;
template [[host_name("kernel_concat_q8_0")]] kernel kernel_concat_q_t kernel_concat_q<block_q8_0>;

template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_get_rows_q(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg  [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (device const block_q *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (device      float4x4 *) ((      device char *) dst  + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        float4x4 temp;
        dequantize_func(psrc + ind/nl, ind%nl, temp);
        pdst[ind] = temp;

        break;
    }
}

template<typename T0, typename T>
kernel void kernel_get_rows_f(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (const device T0 *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (      device T  *) ((      device char *)  dst + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        pdst[ind] = psrc[ind];

        break;
    }
}

typedef decltype(kernel_get_rows_f<float, float>) get_rows_f_t;

template [[host_name("kernel_get_rows_f32")]]  kernel get_rows_f_t kernel_get_rows_f<float, float>;
template [[host_name("kernel_get_rows_f16")]]  kernel get_rows_f_t kernel_get_rows_f<half,  float>;
template [[host_name("kernel_get_rows_i32")]]  kernel get_rows_f_t kernel_get_rows_f<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_get_rows_bf16")]] kernel get_rows_f_t kernel_get_rows_f<bfloat, float>;
#endif

typedef decltype(kernel_get_rows_q<block_q4_0, 2, dequantize_q4_0>) get_rows_q_t;

template [[host_name("kernel_get_rows_q1_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q1_0,    8, dequantize_q1_0>;
template [[host_name("kernel_get_rows_q2_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q2_0,    4, dequantize_q2_0>;
template [[host_name("kernel_get_rows_q4_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_0,    2, dequantize_q4_0>;
template [[host_name("kernel_get_rows_q4_1")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_1,    2, dequantize_q4_1>;
template [[host_name("kernel_get_rows_q5_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_0,    2, dequantize_q5_0>;
template [[host_name("kernel_get_rows_q5_1")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_1,    2, dequantize_q5_1>;
template [[host_name("kernel_get_rows_q8_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q8_0,    2, dequantize_q8_0>;
template [[host_name("kernel_get_rows_mxfp4")]]   kernel get_rows_q_t kernel_get_rows_q<block_mxfp4,   2, dequantize_mxfp4>;
template [[host_name("kernel_get_rows_nvfp4")]]   kernel get_rows_q_t kernel_get_rows_q<block_nvfp4,   4, dequantize_nvfp4>;
template [[host_name("kernel_get_rows_q2_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q2_K,    QK_NL, dequantize_q2_K>;
template [[host_name("kernel_get_rows_q3_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q3_K,    QK_NL, dequantize_q3_K>;
template [[host_name("kernel_get_rows_q4_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_K,    QK_NL, dequantize_q4_K>;
template [[host_name("kernel_get_rows_q5_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_K,    QK_NL, dequantize_q5_K>;
template [[host_name("kernel_get_rows_q6_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q6_K,    QK_NL, dequantize_q6_K>;
template [[host_name("kernel_get_rows_iq2_xxs")]] kernel get_rows_q_t kernel_get_rows_q<block_iq2_xxs, QK_NL, dequantize_iq2_xxs>;
template [[host_name("kernel_get_rows_iq2_xs")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq2_xs,  QK_NL, dequantize_iq2_xs>;
template [[host_name("kernel_get_rows_iq3_xxs")]] kernel get_rows_q_t kernel_get_rows_q<block_iq3_xxs, QK_NL, dequantize_iq3_xxs>;
template [[host_name("kernel_get_rows_iq3_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq3_s,   QK_NL, dequantize_iq3_s>;
template [[host_name("kernel_get_rows_iq2_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq2_s,   QK_NL, dequantize_iq2_s>;
template [[host_name("kernel_get_rows_iq1_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq1_s,   QK_NL, dequantize_iq1_s>;
template [[host_name("kernel_get_rows_iq1_m")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq1_m,   QK_NL, dequantize_iq1_m>;
template [[host_name("kernel_get_rows_iq4_nl")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq4_nl,  2,     dequantize_iq4_nl>;
template [[host_name("kernel_get_rows_iq4_xs")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq4_xs,  QK_NL, dequantize_iq4_xs>;
template [[host_name("kernel_get_rows_tq2_0")]]   kernel get_rows_q_t kernel_get_rows_q<block_tq2_0,   QK_NL, dequantize_tq2_0>;

template<typename TS, typename TI, short QK, typename block_q, void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_set_rows_q(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device block_q * dst_row = (      device block_q *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS      * src_row = (const device TS      *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        quantize_func(src_row + QK*ind, dst_row[ind]);
    }
}

template<typename TS, typename TI, typename block_q, void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_set_rows_q32(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device block_q * dst_row = (      device block_q *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS      * src_row = (const device TS      *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        quantize_func(src_row + 32*ind, dst_row[ind]);
    }
}

template<typename TS, typename TI, typename TD>
kernel void kernel_set_rows_f(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device TD * dst_row = (      device TD *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS * src_row = (const device TS *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        dst_row[ind] = (TD) src_row[ind];
    }
}

typedef decltype(kernel_set_rows_f<float, int64_t, float>) set_rows_f_t;

template [[host_name("kernel_set_rows_f32_i64_f32")]]   kernel set_rows_f_t kernel_set_rows_f<float, int64_t, float>;
template [[host_name("kernel_set_rows_f32_i32_f32")]]   kernel set_rows_f_t kernel_set_rows_f<float, int32_t, float>;
template [[host_name("kernel_set_rows_f32_i64_f16")]]   kernel set_rows_f_t kernel_set_rows_f<float, int64_t, half>;
template [[host_name("kernel_set_rows_f32_i32_f16")]]   kernel set_rows_f_t kernel_set_rows_f<float, int32_t, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_set_rows_f32_i64_bf16")]]  kernel set_rows_f_t kernel_set_rows_f<float, int64_t, bfloat>;
template [[host_name("kernel_set_rows_f32_i32_bf16")]]  kernel set_rows_f_t kernel_set_rows_f<float, int32_t, bfloat>;
#endif

template [[host_name("kernel_set_rows_f16_i64_f16")]]   kernel set_rows_f_t kernel_set_rows_f<half, int64_t, half>;
template [[host_name("kernel_set_rows_f16_i32_f16")]]   kernel set_rows_f_t kernel_set_rows_f<half, int32_t, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_set_rows_bf16_i64_bf16")]] kernel set_rows_f_t kernel_set_rows_f<bfloat, int64_t, bfloat>;
template [[host_name("kernel_set_rows_bf16_i32_bf16")]] kernel set_rows_f_t kernel_set_rows_f<bfloat, int32_t, bfloat>;
#endif

typedef decltype(kernel_set_rows_q32<float, int64_t, block_q8_0, quantize_q8_0>) set_rows_q32_t;

template [[host_name("kernel_set_rows_f32_i64_q8_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_set_rows_f32_i32_q8_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_set_rows_f32_i64_q4_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_set_rows_f32_i32_q4_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_set_rows_f32_i64_q4_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_set_rows_f32_i32_q4_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_set_rows_f32_i64_q5_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_set_rows_f32_i32_q5_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_set_rows_f32_i64_q5_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_set_rows_f32_i32_q5_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_set_rows_f32_i64_iq4_nl")]] kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_iq4_nl, quantize_iq4_nl>;
template [[host_name("kernel_set_rows_f32_i32_iq4_nl")]] kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_iq4_nl, quantize_iq4_nl>;

typedef decltype(kernel_set_rows_q<float, int64_t, QK_K, block_tq2_0, quantize_tq2_0>) set_rows_qK_t;

template [[host_name("kernel_set_rows_f32_i64_tq2_0")]]  kernel set_rows_qK_t kernel_set_rows_q<float, int64_t, QK_K, block_tq2_0, quantize_tq2_0>;
template [[host_name("kernel_set_rows_f32_i32_tq2_0")]]  kernel set_rows_qK_t kernel_set_rows_q<float, int32_t, QK_K, block_tq2_0, quantize_tq2_0>;

