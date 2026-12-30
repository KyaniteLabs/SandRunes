#include "fitq2.cuh"
#include "ggml-fitq2.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
namespace {

struct fitq2_code_dev {
    int      family;
    int      V;
    int      L;
    int      kS_c;
    int      f_bits;
    int      sc;
    int      delta;
    int      W;
    int      wc;
    int      B;
    float    centre;
};

__device__ __constant__ uint32_t FITQ2_DEV_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
__device__ __constant__ uint32_t FITQ2_DEV_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

static const fitq2_code_dev FITQ2_HOST_CODES[GGML_FITQ2_NUM_CODES] = {
    { GGML_FITQ2_FAM_V16_LIN,  16, 32,  8, 0, 1, 0,  4,  4, 128,   1.5f }, // fq0p5
    { GGML_FITQ2_FAM_V16_TERN, 16, 32, 12, 0, 1, 0,  6,  6, 192,   1.0f }, // fq0p75
    { GGML_FITQ2_FAM_U4_V8,     8, 32,  8, 0, 1, 0,  8,  8, 256,   7.5f }, // fq1
    { GGML_FITQ2_FAM_Q2,        8, 32, 10, 0, 1, 0, 10, 10, 320,  15.0f }, // fq1p25
    { GGML_FITQ2_FAM_Q2,        8, 32, 12, 0, 1, 0, 12, 12, 384,  15.0f }, // fq1p5
    { GGML_FITQ2_FAM_Q2,        4, 32,  7, 0, 1, 0, 14, 14, 448,  15.0f }, // fq1p75
    { GGML_FITQ2_FAM_Q3,        4, 32,  8, 0, 1, 0, 16, 16, 512,  22.5f }, // fq2
    { GGML_FITQ2_FAM_Q3,        4, 32, 10, 0, 1, 0, 20, 20, 640,  22.5f }, // fq2p5
    { GGML_FITQ2_FAM_Q2,        4, 32,  8, 1, 1, 8, 24, 16, 512,  19.0f }, // fq3
    { GGML_FITQ2_FAM_Q2,        4, 24,  6, 2, 1, 4, 28, 12, 384,  21.0f }, // fq3p5
    { GGML_FITQ2_FAM_Q3,        4, 32,  8, 2, 1, 4, 32, 16, 512,  28.5f }, // fq4
    { GGML_FITQ2_FAM_Q3,        4, 32, 10, 2, 1, 4, 36, 20, 640,  28.5f }, // fq4p5
    { GGML_FITQ2_FAM_Q3,        4, 32,  8, 3, 4, 7, 40, 16, 512, 114.5f }, // fq5
    { GGML_FITQ2_FAM_Q3,        4, 24,  6, 4, 3, 4, 44, 12, 384,  97.5f }, // fq5p5
    { GGML_FITQ2_FAM_Q4,        4, 32,  8, 4, 3, 4, 48, 16, 512, 120.0f }, // fq6
};

static inline bool fitq2_is_pow2_i(int v) {
    return v > 0 && (v & (v - 1)) == 0;
}

static inline int fitq2_resolve_a8_block_host(int k, int block_size) {
    if (k <= 0) {
        return -1;
    }
    if (block_size <= 0) {
        return k;
    }
    if (block_size < 16 || !fitq2_is_pow2_i(block_size)) {
        return -1;
    }
    const int lp2 = k & -k;
    const int b = (block_size < lp2) ? block_size : lp2;
    return (k % b == 0) ? b : -1;
}

static __device__ __forceinline__ int fitq2_dp4a(uint32_t a_u32, int b_i32, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && !defined(GGML_USE_HIP)
    return __dp4a((int) a_u32, b_i32, c);
#else
    const int8_t * a = reinterpret_cast<const int8_t *>(&a_u32);
    const int8_t * b = reinterpret_cast<const int8_t *>(&b_i32);
    return c + (int) a[0] * (int) b[0] + (int) a[1] * (int) b[1]
             + (int) a[2] * (int) b[2] + (int) a[3] * (int) b[3];
#endif
}

static __device__ __forceinline__ uint32_t fitq2_extract_state_dev(
        const uint32_t * w, int B, int wc, int L, int kS_c, int t) {
    int s0 = (t + 1) * kS_c - L;
    if (s0 < 0) {
        s0 += B;
    }
    const int j   = s0 >> 5;
    const int off = s0 & 31;
    const uint32_t hi = w[j];
    const uint32_t lo = w[(j + 1 == wc) ? 0 : (j + 1)];
    /* st = low32((w[j+1]:w[j]) >> (32 - off)) == hi << off | lo >> (32 - off): one SHF via __funnelshift_l,
     * which is exact at off == 0 (returns w[j]) unlike the __funnelshift_r(lo, hi, 32 - off) spelling. */
    const uint32_t st = __funnelshift_l(lo, hi, off);
    return (L == 32) ? st : ((st >> (32 - L)) & ((1u << L) - 1u));
}

static __device__ __forceinline__ uint32_t fitq2_unpack_fine_step(
        const uint32_t * pw, int f_bits, int t) {
    if (f_bits == 1) {
        return (pw[t >> 3] >> (t & 7)) & 0x01010101u;
    }
    if (f_bits == 2) {
        return (pw[t >> 2] >> ((t & 3) << 1)) & 0x03030303u;
    }
    if (f_bits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        const uint32_t u0 = pw[3 * g + 0];
        const uint32_t u1 = pw[3 * g + 1];
        const uint32_t u2 = pw[3 * g + 2];
        if (s < 6) {
            const uint32_t u = (s < 2) ? u0 : ((s < 4) ? u1 : u2);
            return (u >> ((s & 1) * 3)) & 0x07070707u;
        }
        if (s == 6) {
            return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        }
        return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
    if (f_bits == 4) {
        return (pw[t >> 1] >> ((t & 1) << 2)) & 0x0F0F0F0Fu;
    }
    return 0u;
}

static __device__ __forceinline__ void fitq2_decode_step_v4(
        const uint32_t * tw, fitq2_code_dev cd, int t, uint32_t & out_q4) {
    const uint32_t st = fitq2_extract_state_dev(tw, cd.B, cd.wc, cd.L, cd.kS_c, t);
    const uint32_t k0 = FITQ2_DEV_K0[t & 3];
    const uint32_t A  = st * k0;
    uint32_t cw;
    /* NOTE: on sm_75 this 3-instruction form (SHF, LOP3, IMAD(x,-15,A)) is shorter than the
     * per-byte equivalent (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F), which needs 4. */
    if (cd.family == GGML_FITQ2_FAM_Q2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (cd.family == GGML_FITQ2_FAM_Q3) {
        const uint32_t Bw = st * FITQ2_DEV_K1[t & 3];
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
    } else {
        const uint32_t Bw = st * FITQ2_DEV_K1[t & 3];
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
    }
    if (cd.f_bits > 0) {
        const uint32_t fw = fitq2_unpack_fine_step(tw + cd.wc, cd.f_bits, t);
        out_q4 = (uint32_t) cd.sc * cw + (uint32_t) cd.delta * fw;
    } else {
        out_q4 = cw;
    }
}

static __device__ __forceinline__ void fitq2_decode_step_v8(
        const uint32_t * tw, fitq2_code_dev cd, int t, uint32_t & q0, uint32_t & q1) {
    const uint32_t st = fitq2_extract_state_dev(tw, cd.B, cd.wc, cd.L, cd.kS_c, t);
    const uint32_t A  = st * FITQ2_DEV_K0[t & 3];
    if (cd.family == GGML_FITQ2_FAM_U4_V8) {
        q0 = A & 0x0F0F0F0Fu;
        q1 = (A >> 4) & 0x0F0F0F0Fu;
    } else {
        const uint32_t Bw = st * FITQ2_DEV_K1[t & 3];
        q0 = A  - 15u * ((A  >> 4) & 0x0F0F0F0Fu);
        q1 = Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu);
    }
}

static __device__ __forceinline__ void fitq2_decode_step_v16(
        const uint32_t * tw, fitq2_code_dev cd, int t,
        uint32_t & q0, uint32_t & q1, uint32_t & q2, uint32_t & q3) {
    const uint32_t st = fitq2_extract_state_dev(tw, cd.B, cd.wc, cd.L, cd.kS_c, t);
    uint32_t A = st * FITQ2_DEV_K0[t & 3];
    if (cd.family == GGML_FITQ2_FAM_V16_TERN) {
        A = A - ((A >> 1) & 0x55555555u);
    }
    q0 = (A >> 0) & 0x03030303u;
    q1 = (A >> 2) & 0x03030303u;
    q2 = (A >> 4) & 0x03030303u;
    q3 = (A >> 6) & 0x03030303u;
}

static __device__ __forceinline__ int fitq2_load_i32_unaligned(const int8_t * p) {
    const uint32_t u = (uint32_t) (uint8_t) p[0]
                     | ((uint32_t) (uint8_t) p[1] << 8)
                     | ((uint32_t) (uint8_t) p[2] << 16)
                     | ((uint32_t) (uint8_t) p[3] << 24);
    return (int) u;
}

static __global__ void fitq2_signs_fwht_f32_kernel(
        const float * x, const uint32_t * sign_in, float * x_rot, int m_x, int k, int rot_in) {
    extern __shared__ float smem[];
    const int blk = blockIdx.x;
    const int base = blk * rot_in;
    const int half = rot_in >> 1;
    const float inv = (float) (1.0 / sqrt((double) rot_in));

    for (int ti = blockIdx.y; ti < m_x; ti += gridDim.y) {
        const float * xr = x + (size_t) ti * (size_t) k + (size_t) base;
        float * yr = x_rot + (size_t) ti * (size_t) k + (size_t) base;

        for (int i = threadIdx.x; i < rot_in; i += blockDim.x) {
            const int idx = base + i;
            float v = xr[i];
            if ((sign_in[idx >> 5] >> (idx & 31)) & 1u) {
                v = -v;
            }
            smem[i] = v;
        }
        __syncthreads();

        for (int h = 1; h < rot_in; h <<= 1) {
            for (int p = threadIdx.x; p < half; p += blockDim.x) {
                const int grp = p / h;
                const int j   = p - grp * h;
                const int i0  = (grp * h << 1) + j;
                const int i1  = i0 + h;
                const float a = smem[i0];
                const float b = smem[i1];
                smem[i0] = a + b;
                smem[i1] = a - b;
            }
            __syncthreads();
        }

        for (int i = threadIdx.x; i < rot_in; i += blockDim.x) {
            yr[i] = __fmul_rn(smem[i], inv);
        }
        __syncthreads();
    }
}

static __global__ void fitq2_quantize_a8_kernel(
        const float * x_in, int8_t * a_q, float * a_scale, int32_t * a_bsum,
        int m_x, int k, int bsz, int nb) {
    const int b = blockIdx.x;

    __shared__ float smax[8];
    __shared__ int32_t ssum[8];
    __shared__ float s_amax;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int ti = blockIdx.y; ti < m_x; ti += gridDim.y) {
        const float * xb = x_in + (size_t) ti * (size_t) k + (size_t) b * (size_t) bsz;
        int8_t * qb = a_q + (size_t) ti * (size_t) k + (size_t) b * (size_t) bsz;

        float local_max = 1e-8f;
        for (int i = threadIdx.x; i < bsz; i += blockDim.x) {
            const float av = fabsf(xb[i]);
            if (av > local_max) {
                local_max = av;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, local_max, off);
            if (o > local_max) {
                local_max = o;
            }
        }
        if (lane == 0) {
            smax[warp] = local_max;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nwarps) ? smax[lane] : 1e-8f;
            for (int off = 16; off > 0; off >>= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, v, off);
                if (o > v) {
                    v = o;
                }
            }
            if (lane == 0) {
                s_amax = v < 1e-8f ? 1e-8f : v;
                a_scale[(size_t) ti * (size_t) nb + (size_t) b] = __fdiv_rn(s_amax, 127.0f);
            }
        }
        __syncthreads();

        const float s_inv = __fdiv_rn(127.0f, s_amax);
        int32_t local_sum = 0;
        for (int i = threadIdx.x; i < bsz; i += blockDim.x) {
            const float v = __fmul_rn(xb[i], s_inv);
            int32_t qv = 0;
            if (v == v) {
                if (v >= 127.0f) {
                    qv = 127;
                } else if (v <= -127.0f) {
                    qv = -127;
                } else {
                    qv = __float2int_rn(v);
                }
            }
            qb[i] = (int8_t) qv;
            local_sum += qv;
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0) {
            ssum[warp] = local_sum;
        }
        __syncthreads();
        if (warp == 0) {
            int32_t v = (lane < nwarps) ? ssum[lane] : 0;
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                a_bsum[(size_t) ti * (size_t) nb + (size_t) b] = v;
            }
        }
        __syncthreads();
    }
}

static __global__ void fitq2_gemm_packed_dp4a_kernel(
        const uint32_t * streams,
        fitq2_code_dev   cd,
        const int8_t   * a_q,
        const float    * a_scale,
        const int32_t  * a_bsum,
        const int32_t  * ids,
        int              n_expert_used,
        int              ne11,
        int              E,
        int              m_slots,
        int              n,
        int              k,
        int              bsz,
        int              nb,
        int              split_k,
        int              nb_per_split,
        double         * w_acc) {
    const int warp_in_cta = threadIdx.y;
    const int lane        = threadIdx.x;
    const int nt_n        = n / 16;
    const int tn          = blockIdx.x * blockDim.y + warp_in_cta;
    if (tn >= nt_n) {
        return;
    }

    /* Split-K along A8 blocks: CTA (x, y, z) accumulates blocks [z*nb_per_split, ...) into
     * w_acc[(z * m_slots + slot) * n + r]; fitq2_finalize_out_kernel sums the splits in fixed
     * z order, so the result is deterministic (no atomics) across runs. */
    const int b_begin = blockIdx.z * nb_per_split;
    const int b_end   = min(nb, b_begin + nb_per_split);
    const size_t split_off = (size_t) blockIdx.z * (size_t) m_slots * (size_t) n;

    const int nt_k = k / 16;
    const int tk_per_blk = bsz / 16;
    const bool orig_xor_s8 = (cd.centre >= 64.0f);
    const size_t expert_stride = (size_t) nt_k * (size_t) nt_n * (size_t) cd.W;
    const int r = (cd.V == 16) ? lane : (lane >> 1);
    const int h = lane & 1;

    for (int slot = blockIdx.y; slot < m_slots; slot += gridDim.y) {
        int e = 0;
        int ti_x = slot;
        double * w_row = w_acc + split_off + (size_t) slot * (size_t) n;
        if (ids != nullptr) {
            e = ids[slot];
            if (e < 0 || e >= E) {
                if (lane < 16) {
                    w_row[(size_t) (tn * 16 + lane)] = 0.0;
                }
                continue;
            }
            const int i12 = slot / n_expert_used;
            const int iex = slot - i12 * n_expert_used;
            ti_x = i12 * ne11 + (iex % ne11);
        }

        const uint32_t * e_streams = streams + (size_t) e * expert_stride;
        const int8_t * a_row = a_q + (size_t) ti_x * (size_t) k;

        double acc_d = 0.0;
        for (int b = b_begin; b < b_end; ++b) {
            const int tk0 = b * tk_per_blk;
            int32_t b_acc = 0;
            for (int tk = tk0; tk < tk0 + tk_per_blk; ++tk) {
                const uint32_t * tw = e_streams + ((size_t) tk * (size_t) nt_n + (size_t) tn) * (size_t) cd.W;
                if (cd.V == 4) {
                    uint32_t q0, q1;
                    fitq2_decode_step_v4(tw, cd, 2 * lane + 0, q0);
                    fitq2_decode_step_v4(tw, cd, 2 * lane + 1, q1);
                    q0 ^= 0x80808080u;
                    q1 ^= 0x80808080u;
                    const int * a_ptr = reinterpret_cast<const int *>(a_row + tk * 16 + h * 8);
                    b_acc = fitq2_dp4a(q0, a_ptr[0], b_acc);
                    b_acc = fitq2_dp4a(q1, a_ptr[1], b_acc);
                } else if (cd.V == 8) {
                    uint32_t q0, q1;
                    fitq2_decode_step_v8(tw, cd, lane, q0, q1);
                    q0 ^= 0x80808080u;
                    q1 ^= 0x80808080u;
                    const int * a_ptr = reinterpret_cast<const int *>(a_row + tk * 16 + h * 8);
                    b_acc = fitq2_dp4a(q0, a_ptr[0], b_acc);
                    b_acc = fitq2_dp4a(q1, a_ptr[1], b_acc);
                } else {
                    if (lane < 16) {
                        uint32_t q0, q1, q2, q3;
                        fitq2_decode_step_v16(tw, cd, lane, q0, q1, q2, q3);
                        q0 ^= 0x80808080u;
                        q1 ^= 0x80808080u;
                        q2 ^= 0x80808080u;
                        q3 ^= 0x80808080u;
                        const int * a_ptr = reinterpret_cast<const int *>(a_row + tk * 16);
                        b_acc = fitq2_dp4a(q0, a_ptr[0], b_acc);
                        b_acc = fitq2_dp4a(q1, a_ptr[1], b_acc);
                        b_acc = fitq2_dp4a(q2, a_ptr[2], b_acc);
                        b_acc = fitq2_dp4a(q3, a_ptr[3], b_acc);
                    }
                }
            }
            if (cd.V != 16) {
                b_acc += __shfl_xor_sync(0xffffffffu, b_acc, 1);
                if (h == 0) {
                    const double sc = (double) a_scale[(size_t) ti_x * (size_t) nb + (size_t) b];
                    const int32_t bias = orig_xor_s8 ? 0 : (128 * a_bsum[(size_t) ti_x * (size_t) nb + (size_t) b]);
                    acc_d += sc * (double) (b_acc + bias);
                }
            } else if (lane < 16) {
                const double sc = (double) a_scale[(size_t) ti_x * (size_t) nb + (size_t) b];
                const int32_t bias = orig_xor_s8 ? 0 : (128 * a_bsum[(size_t) ti_x * (size_t) nb + (size_t) b]);
                acc_d += sc * (double) (b_acc + bias);
            }
        }

        if ((cd.V != 16 && h == 0) || (cd.V == 16 && lane < 16)) {
            w_row[(size_t) (tn * 16 + r)] = acc_d;
        }
    }
}

static __global__ void fitq2_gemm_plain8_dp4a_kernel(
        const int8_t  * w_i8,
        const int8_t  * a_q,
        const float   * a_scale,
        const int32_t * ids,
        int             n_expert_used,
        int             ne11,
        int             E,
        int             m_slots,
        int             n,
        int             k,
        int             bsz,
        int             nb,
        double        * w_acc) {
    const int lane = threadIdx.x;
    const int r    = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n) {
        return;
    }

    for (int slot = blockIdx.y; slot < m_slots; slot += gridDim.y) {
        int e = 0;
        int ti_x = slot;
        if (ids != nullptr) {
            e = ids[slot];
            if (e < 0 || e >= E) {
                if (lane == 0) {
                    w_acc[(size_t) slot * (size_t) n + (size_t) r] = 0.0;
                }
                continue;
            }
            const int i12 = slot / n_expert_used;
            const int iex = slot - i12 * n_expert_used;
            ti_x = i12 * ne11 + (iex % ne11);
        }

        const int8_t * wr = w_i8 + ((size_t) e * (size_t) n + (size_t) r) * (size_t) k;
        const int8_t * ar = a_q  + (size_t) ti_x * (size_t) k;

        double acc_d = 0.0;
        for (int b = 0; b < nb; ++b) {
            const int off0 = b * bsz;
            int32_t b_acc = 0;
            for (int j = lane * 16; j < bsz; j += 32 * 16) {
                const int8_t * wp = wr + off0 + j;
                const int8_t * ap = ar + off0 + j;
                if ((((uintptr_t) wp | (uintptr_t) ap) & 15u) == 0u) {
                    const int4 wv = *reinterpret_cast<const int4 *>(wp);
                    const int4 av = *reinterpret_cast<const int4 *>(ap);
                    b_acc = fitq2_dp4a((uint32_t) wv.x, av.x, b_acc);
                    b_acc = fitq2_dp4a((uint32_t) wv.y, av.y, b_acc);
                    b_acc = fitq2_dp4a((uint32_t) wv.z, av.z, b_acc);
                    b_acc = fitq2_dp4a((uint32_t) wv.w, av.w, b_acc);
                } else {
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t wu = (uint32_t) fitq2_load_i32_unaligned(wp + w * 4);
                        const int      au = fitq2_load_i32_unaligned(ap + w * 4);
                        b_acc = fitq2_dp4a(wu, au, b_acc);
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                b_acc += __shfl_xor_sync(0xffffffffu, b_acc, off);
            }
            if (lane == 0) {
                acc_d += (double) a_scale[(size_t) ti_x * (size_t) nb + (size_t) b] * (double) b_acc;
            }
        }
        if (lane == 0) {
            w_acc[(size_t) slot * (size_t) n + (size_t) r] = acc_d;
        }
    }
}

static __global__ void fitq2_finalize_out_kernel(
        const double   * w_acc,
        const float    * s_row,
        const float    * a_scale,
        const int32_t  * a_bsum,
        const int32_t  * ids,
        const uint32_t * out_signs,
        double           unit,
        double           eff_centre,
        int              n_expert_used,
        int              ne11,
        int              E,
        int              m_slots,
        int              n,
        int              nb,
        int              rot_out,
        int              split_k,
        float          * dst) {
    extern __shared__ double smem_d[];
    const int half = rot_out >> 1;
    const int sign_words_e = (n + 31) >> 5;
    const double scale = (rot_out > 1) ? sqrt((double) rot_out) : 1.0;

    for (int slot = blockIdx.y; slot < m_slots; slot += gridDim.y) {
        int e = 0;
        int ti_x = slot;
        if (ids != nullptr) {
            e = ids[slot];
            if (e < 0 || e >= E) {
                if (rot_out > 1) {
                    const int r0 = blockIdx.x * rot_out;
                    for (int j = threadIdx.x; j < rot_out; j += blockDim.x) {
                        dst[(size_t) slot * (size_t) n + (size_t) (r0 + j)] = 0.0f;
                    }
                } else {
                    const int r = blockIdx.x * blockDim.x + threadIdx.x;
                    if (r < n) {
                        dst[(size_t) slot * (size_t) n + (size_t) r] = 0.0f;
                    }
                }
                continue;
            }
            const int i12 = slot / n_expert_used;
            const int iex = slot - i12 * n_expert_used;
            ti_x = i12 * ne11 + (iex % ne11);
        }

        double w_sum_a = 0.0;
        for (int b = 0; b < nb; ++b) {
            w_sum_a += (double) a_bsum[(size_t) ti_x * (size_t) nb + (size_t) b]
                     * (double) a_scale[(size_t) ti_x * (size_t) nb + (size_t) b];
        }

        const float * sr = s_row + (size_t) e * (size_t) n;
        if (rot_out <= 1) {
            const int r = blockIdx.x * blockDim.x + threadIdx.x;
            if (r < n) {
                const size_t col = (size_t) slot * (size_t) n + (size_t) r;
                double w = 0.0;
                for (int sk = 0; sk < split_k; ++sk) {
                    w += w_acc[(size_t) sk * (size_t) m_slots * (size_t) n + col];
                }
                const double val = (double) sr[r] * unit * (w - eff_centre * w_sum_a);
                dst[(size_t) slot * (size_t) n + (size_t) r] = (float) val;
            }
            continue;
        }

        const int r0 = blockIdx.x * rot_out;
        for (int j = threadIdx.x; j < rot_out; j += blockDim.x) {
            const int r = r0 + j;
            const size_t col = (size_t) slot * (size_t) n + (size_t) r;
            double w = 0.0;
            for (int sk = 0; sk < split_k; ++sk) {
                w += w_acc[(size_t) sk * (size_t) m_slots * (size_t) n + col];
            }
            const float y_rot = (float) ((double) sr[r] * unit * (w - eff_centre * w_sum_a));
            smem_d[j] = (double) y_rot;
        }
        __syncthreads();

        for (int h = 1; h < rot_out; h <<= 1) {
            for (int p = threadIdx.x; p < half; p += blockDim.x) {
                const int grp = p / h;
                const int j   = p - grp * h;
                const int i0  = (grp * h << 1) + j;
                const int i1  = i0 + h;
                const double a = smem_d[i0];
                const double b = smem_d[i1];
                smem_d[i0] = a + b;
                smem_d[i1] = a - b;
            }
            __syncthreads();
        }

        const uint32_t * esigns = out_signs + (size_t) e * (size_t) sign_words_e;
        for (int j = threadIdx.x; j < rot_out; j += blockDim.x) {
            const int r = r0 + j;
            double v = smem_d[j] / scale;
            if ((esigns[r >> 5] >> (r & 31)) & 1u) {
                v = -v;
            }
            dst[(size_t) slot * (size_t) n + (size_t) r] = (float) v;
        }
        __syncthreads();
    }
}

struct fitq2_parsed_op {
    int32_t code_idx;
    int32_t rot_in;
    int32_t rot_out;
    int32_t a8_block_size;
    float   unit;
    int32_t flags;
    const ggml_tensor * streams;
    const ggml_tensor * cur;
    const ggml_tensor * s_row;
    const ggml_tensor * ids;
    const ggml_tensor * sign_in;
    const ggml_tensor * out_signs;
};

static bool fitq2_parse_op(const ggml_tensor * op, bool is_id, fitq2_parsed_op & out) {
    out = {};
    if (!op || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    out.code_idx      = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 0);
    out.rot_in        = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    out.rot_out       = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 2);
    out.a8_block_size = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 3);
    const int32_t u_i = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 4);
    memcpy(&out.unit, &u_i, sizeof(out.unit));
    out.flags         = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 5);

    if (out.code_idx < -1 || out.code_idx >= GGML_FITQ2_NUM_CODES) {
        return false;
    }
    if (!std::isfinite(out.unit) || (out.code_idx >= 0 && out.unit <= 0.0f)) {
        return false;
    }
    if (!fitq2_is_pow2_i(out.rot_in) || out.rot_in > 8192 || !fitq2_is_pow2_i(out.rot_out) || out.rot_out > 4096) {
        return false;
    }
    out.streams = op->src[0];
    out.cur     = op->src[1];
    out.s_row   = op->src[2];
    if (out.cur->type != GGML_TYPE_F32 || out.s_row->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(out.streams) || !ggml_is_contiguous(out.cur) || !ggml_is_contiguous(out.s_row) || !ggml_is_contiguous(op)) {
        return false;
    }
    int s = 3;
    if (out.flags & 1) {
        if (!is_id || s >= GGML_MAX_SRC || !op->src[s] || op->src[s]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op->src[s])) {
            return false;
        }
        out.ids = op->src[s++];
    } else if (is_id) {
        return false;
    }
    if (out.flags & 2) {
        if (s >= GGML_MAX_SRC || !op->src[s] || op->src[s]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op->src[s])) {
            return false;
        }
        out.sign_in = op->src[s++];
    } else if (out.rot_in > 1) {
        return false;
    }
    if (out.flags & 4) {
        if (s >= GGML_MAX_SRC || !op->src[s] || op->src[s]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op->src[s])) {
            return false;
        }
        out.out_signs = op->src[s++];
    } else if (out.rot_out > 1) {
        return false;
    }
    const int64_t k = out.cur->ne[0];
    const int64_t n = out.s_row->ne[0];
    const int64_t E = out.s_row->ne[1];
    if (k <= 0 || n <= 0 || E <= 0 || k > INT32_MAX / 2 || n > INT32_MAX / 2 || E > INT32_MAX ||
            out.s_row->ne[2] != 1 || out.s_row->ne[3] != 1) {
        return false;
    }
    if (!is_id && E != 1) {
        return false;
    }
    if ((k % 16) != 0 || (n % 16) != 0 || (k % out.rot_in) != 0 || (n % out.rot_out) != 0) {
        return false;
    }
    if (out.cur->ne[1] < 0 || out.cur->ne[2] < 0 || out.cur->ne[3] < 0 ||
            out.cur->ne[1] > INT32_MAX || out.cur->ne[2] > INT32_MAX || out.cur->ne[3] > INT32_MAX) {
        return false;
    }
    if (out.cur->ne[1] > 0 && out.cur->ne[2] > INT32_MAX / out.cur->ne[1]) {
        return false;
    }
    const int64_t m12 = out.cur->ne[1] * out.cur->ne[2];
    if (m12 > 0 && out.cur->ne[3] > INT32_MAX / m12) {
        return false;
    }
    const int64_t m_x64 = m12 * out.cur->ne[3];
    if ((uint64_t) m_x64 > SIZE_MAX / (size_t) k / sizeof(float)) {
        return false;
    }
    if (out.ids != nullptr) {
        if (out.ids->ne[0] <= 0 || out.ids->ne[1] < 0 || out.ids->ne[2] != 1 || out.ids->ne[3] != 1 ||
                out.ids->ne[0] > INT32_MAX || out.ids->ne[1] > INT32_MAX) {
            return false;
        }
        if (out.ids->ne[1] > INT32_MAX / out.ids->ne[0]) {
            return false;
        }
        const int64_t m_slots64 = out.ids->ne[0] * out.ids->ne[1];
        if ((uint64_t) m_slots64 > SIZE_MAX / (size_t) n / sizeof(double)) {
            return false;
        }
        if (op->ne[0] != n || op->ne[1] != out.ids->ne[0] || op->ne[2] != out.ids->ne[1] || op->ne[3] != 1) {
            return false;
        }
        if (out.cur->ne[1] <= 0 || out.cur->ne[2] != out.ids->ne[1] || out.cur->ne[3] != 1 || (out.ids->ne[0] % out.cur->ne[1]) != 0) {
            return false;
        }
    } else {
        if ((uint64_t) m_x64 > SIZE_MAX / (size_t) n / sizeof(double)) {
            return false;
        }
        if (op->ne[0] != n || op->ne[1] != out.cur->ne[1] || op->ne[2] != out.cur->ne[2] || op->ne[3] != out.cur->ne[3]) {
            return false;
        }
    }
    if (out.sign_in != nullptr && ggml_nelements(out.sign_in) < (k + 31) / 32) {
        return false;
    }
    if (out.out_signs != nullptr && ggml_nelements(out.out_signs) < E * ((n + 31) / 32)) {
        return false;
    }
    if (fitq2_resolve_a8_block_host((int) k, out.a8_block_size) <= 0) {
        return false;
    }
    if (out.code_idx == -1) {
        if (out.streams->type != GGML_TYPE_I8 || out.streams->ne[0] != k ||
                out.streams->ne[1] != n || out.streams->ne[2] != E || out.streams->ne[3] != 1) {
            return false;
        }
    } else {
        const fitq2_code_dev & cd = FITQ2_HOST_CODES[out.code_idx];
        if (out.streams->type != GGML_TYPE_I32 || out.streams->ne[0] != cd.W ||
                out.streams->ne[1] != n / 16 || out.streams->ne[2] != k / 16 || out.streams->ne[3] != E) {
            return false;
        }
    }
    return true;
}

static void fitq2_run_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool is_id) {
    fitq2_parsed_op p;
    const bool ok = fitq2_parse_op(dst, is_id, p);
    GGML_ASSERT(ok);

    const int k = (int) p.cur->ne[0];
    const int n = (int) p.s_row->ne[0];
    const int E = (int) p.s_row->ne[1];
    const int bsz = fitq2_resolve_a8_block_host(k, p.a8_block_size);
    const int nb = k / bsz;
    const int ne11 = (int) p.cur->ne[1];
    const int m_x = (int) (p.cur->ne[1] * p.cur->ne[2] * p.cur->ne[3]);
    const int n_expert_used = is_id ? (int) p.ids->ne[0] : 1;
    const int m_slots = is_id ? (int) (p.ids->ne[0] * p.ids->ne[1]) : m_x;
    if (m_x == 0 || m_slots == 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const uint32_t gy_x = (uint32_t) std::min<int>(m_x, 65535);
    const uint32_t gy_s = (uint32_t) std::min<int>(m_slots, 65535);

    /* Decode SM saturation: with few slots the packed GEMM only launches ceil(nt_n/4) * m_slots CTAs
     * of 4 warps that each walk nt_k tiles serially. Split the A8-block loop across blockIdx.z so the
     * GPU gets ~8 such CTAs per SM; the partials are reduced deterministically in the finalize kernel. */
    int split_k = 1;
    int nb_per_split = nb;
    if (p.code_idx >= 0 && m_slots <= 4 && nb >= 2) {
        const int  nsm  = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        const int  ctas = ((n / 16 + 3) / 4) * (int) gy_s;
        const int  want = (8 * nsm + ctas - 1) / ctas;
        split_k = std::min(std::min(want, nb), 16);
        nb_per_split = (nb + split_k - 1) / split_k;
        split_k = (nb + nb_per_split - 1) / nb_per_split;
    }
    ggml_cuda_pool_alloc<int8_t>  a_q(ctx.pool(), (size_t) m_x * (size_t) k);
    ggml_cuda_pool_alloc<float>   a_scale(ctx.pool(), (size_t) m_x * (size_t) nb);
    ggml_cuda_pool_alloc<int32_t> a_bsum(ctx.pool(), (size_t) m_x * (size_t) nb);
    ggml_cuda_pool_alloc<double>  w_acc(ctx.pool(), (size_t) split_k * (size_t) m_slots * (size_t) n);
    ggml_cuda_pool_alloc<float>   x_rot(ctx.pool());

    const float * x_for_q = (const float *) p.cur->data;
    if (p.rot_in > 1) {
        x_rot.alloc((size_t) m_x * (size_t) k);
        int nth = p.rot_in / 2;
        if (nth > 256) nth = 256;
        if (nth < 32)  nth = 32;
        fitq2_signs_fwht_f32_kernel<<<dim3(k / p.rot_in, gy_x), nth, (size_t) p.rot_in * sizeof(float), stream>>>(
            (const float *) p.cur->data, (const uint32_t *) p.sign_in->data, x_rot.ptr, m_x, k, p.rot_in);
        CUDA_CHECK(cudaGetLastError());
        x_for_q = x_rot.ptr;
    }

    int q_threads = (bsz + 31) & ~31;
    if (q_threads > 256) q_threads = 256;
    if (q_threads < 32)  q_threads = 32;
    fitq2_quantize_a8_kernel<<<dim3(nb, gy_x), q_threads, 0, stream>>>(
        x_for_q, a_q.ptr, a_scale.ptr, a_bsum.ptr, m_x, k, bsz, nb);
    CUDA_CHECK(cudaGetLastError());

    const int32_t * ids_ptr = is_id ? (const int32_t *) p.ids->data : nullptr;
    double eff_centre = 0.0;
    double unit_d = 1.0;

    if (p.code_idx == -1) {
        const dim3 blk(32, 4);
        const dim3 grd((n + 3) / 4, gy_s);
        fitq2_gemm_plain8_dp4a_kernel<<<grd, blk, 0, stream>>>(
            (const int8_t *) p.streams->data, a_q.ptr, a_scale.ptr, ids_ptr,
            n_expert_used, ne11, E, m_slots, n, k, bsz, nb, w_acc.ptr);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const fitq2_code_dev cd = FITQ2_HOST_CODES[p.code_idx];
        const bool orig_xor_s8 = (cd.centre >= 64.0f);
        eff_centre = orig_xor_s8 ? ((double) cd.centre - 128.0) : (double) cd.centre;
        unit_d = (double) p.unit;
        const int nt_n = n / 16;
        const dim3 blk(32, 4);
        const dim3 grd((nt_n + 3) / 4, gy_s, split_k);
        fitq2_gemm_packed_dp4a_kernel<<<grd, blk, 0, stream>>>(
            (const uint32_t *) p.streams->data, cd, a_q.ptr, a_scale.ptr, a_bsum.ptr, ids_ptr,
            n_expert_used, ne11, E, m_slots, n, k, bsz, nb, split_k, nb_per_split, w_acc.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    const uint32_t * osigns_ptr = p.out_signs ? (const uint32_t *) p.out_signs->data : nullptr;
    if (p.rot_out > 1) {
        int nth = p.rot_out / 2;
        if (nth > 256) nth = 256;
        if (nth < 32)  nth = 32;
        fitq2_finalize_out_kernel<<<dim3(n / p.rot_out, gy_s), nth, (size_t) p.rot_out * sizeof(double), stream>>>(
            w_acc.ptr, (const float *) p.s_row->data, a_scale.ptr, a_bsum.ptr, ids_ptr, osigns_ptr,
            unit_d, eff_centre, n_expert_used, ne11, E, m_slots, n, nb, p.rot_out, split_k, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
    } else {
        fitq2_finalize_out_kernel<<<dim3((n + 255) / 256, gy_s), 256, 0, stream>>>(
            w_acc.ptr, (const float *) p.s_row->data, a_scale.ptr, a_bsum.ptr, ids_ptr, osigns_ptr,
            unit_d, eff_centre, n_expert_used, ne11, E, m_slots, n, nb, 1, split_k, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

bool ggml_cuda_internal_fitq2_mul_mat_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    GGML_UNUSED(op);
    return false;
#else
    fitq2_parsed_op p;
    return fitq2_parse_op(op, false, p);
#endif
}

bool ggml_cuda_internal_fitq2_mul_mat_id_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    GGML_UNUSED(op);
    return false;
#else
    fitq2_parsed_op p;
    return fitq2_parse_op(op, true, p);
#endif
}

void ggml_cuda_internal_fitq2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("FITQ 2.0 CUDA op not supported on HIP/MUSA/HGGC");
#else
    fitq2_run_cuda(ctx, dst, false);
#endif
}

void ggml_cuda_internal_fitq2_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("FITQ 2.0 CUDA op not supported on HIP/MUSA/HGGC");
#else
    fitq2_run_cuda(ctx, dst, true);
#endif
}
