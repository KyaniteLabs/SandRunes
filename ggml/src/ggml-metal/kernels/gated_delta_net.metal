#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    constexpr short S_k = 32 * NSG;
    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_k);

    // input state layout [S_k, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_base = (i23*args.ne21 + i21)*S_v*S_k + i20*S_k;
    device const float * s_ptr = (device const float *) (s) + state_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_k * S_v * H * n_seqs
    const uint state_size_per_snap = S_k * S_v * args.ne21 * args.ne23;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (int t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

// Chunk-16 WY GATED_DELTA_NET prefill using native FP32 8x8x8 simdgroup_float8x8 (V = 16).
// Specialized for non-KDA (G == 1), D = S_k = 128, S_v % 16 == 0, K == 1, !keep.
// Uses direct L1-cached device simdgroup_load for Q/K on full 16-token chunks and native
// 1x FP32 simdgroup_multiply_accumulate (3x fewer MMAs than FP16 SPLIT16 and 13,824 B smem
// <= 16 KiB for 2x threadgroup occupancy on Apple Silicon).
// Threadgroup memory: 16 * 132 * 4 (8,448 B) + 8 * 64 * 4 (2,048 B)
//   + 3 * 256 * 4 (3,072 B) + 4 * 16 * 4 (256 B) = 13,824 B.
kernel void kernel_gated_delta_net_chunk16_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        threadgroup  char * smem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    constexpr uint C    = 16u;
    constexpr uint D    = 128u;
    constexpr uint V    = 16u;
    constexpr uint LDP  = 132u;
    constexpr uint NSUB = 8u;

    const uint S_v      = (uint) FC_gated_delta_net_ne20;
    const uint H        = (uint) args.ne21;
    const uint n_tokens = (uint) args.ne22;
    const uint n_seqs   = (uint) args.ne23;

    const uint lid = tpitg.x;
    const uint sg  = tpitg.y;
    const uint tid = sg * 32u + lid;

    const uint v0  = tgpig.x * V;
    const uint i21 = tgpig.y; // head
    const uint i23 = tgpig.z; // seq

    const uint i01 = i21 % (uint) args.ne01;
    const uint i11 = i21 % (uint) args.ne11;
    const uint i03 = (args.ne03 == args.ne23) ? i23 : (i23 / ((uint) args.ne23 / (uint) args.ne03));
    const uint i13 = (args.ne13 == args.ne23) ? i23 : (i23 / ((uint) args.ne23 / (uint) args.ne13));

    const float scale = 1.0f / sqrt((float) D);

    // Partition 13,824 B threadgroup buffer (every pointer is >= 64-byte aligned).
    threadgroup float * sh_s         = (threadgroup float *) (smem +     0u); // 8,448 B (state mirror; reused for U and U*carry)
    threadgroup float * sh_stage_f32 = (threadgroup float *) (smem +  8448u); // 2,048 B
    threadgroup float * sh_delta_f32 = (threadgroup float *) (smem + 10496u); // 1,024 B
    threadgroup float * sh_lower     = (threadgroup float *) (smem + 11520u); // 1,024 B
    threadgroup float * sh_p         = (threadgroup float *) (smem + 12544u); // 1,024 B
    threadgroup float * sh_prefix    = (threadgroup float *) (smem + 13568u); //    64 B
    threadgroup float * sh_ep        = (threadgroup float *) (smem + 13632u); //    64 B
    threadgroup float * sh_beta      = (threadgroup float *) (smem + 13696u); //    64 B
    threadgroup float * sh_carry     = (threadgroup float *) (smem + 13760u); //    64 B

    threadgroup float * sg_stage = sh_stage_f32 + sg * 64u;

    const uint state_head_off = (i23 * H + i21) * S_v * D;
    device const float * s_head = (device const float *) s + state_head_off;

    const uint r_base = sg * 16u;
    const uint lc = lid & 7u;
    const uint q4 = lid >> 3u;

    // Each simdgroup owns 16 D-rows x 16 V-cols in 2x2 8x8 FP32 tiles.
    simdgroup_float8x8 state[2][2];
    FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
        FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
            simdgroup_load(state[ri][ci], s_head + (v0 + ci * 8u) * D + (r_base + ri * 8u), D, ulong2(0), true);
        }
    }

    // Pending token replay (dispatch guarantees !args.keep for chunk16).
    if (FC_gated_delta_net_rep) {
        const int n_r = clamp(((device const int32_t *) n_rep)[i23], 0, args.n_pend);

        device const char * pk_ptr  = pk  + i23 * args.nb63 + i11 * args.nb61;
        device const char * pv_ptr  = pv  + i23 * args.nb73 + i21 * args.nb71;
        device const char * pgb_ptr = pgb + i23 * args.nb83 + i21 * args.nb81;

        for (int t = 0; t < n_r; ++t) {
            device const float * k_t = (device const float *) (pk_ptr  + (uint64_t) t * args.nb62);
            device const float * v_t = (device const float *) (pv_ptr  + (uint64_t) t * args.nb72);
            const float decay  = exp(*(device const float *) (pgb_ptr + (uint64_t) t * args.nb82));
            const float beta_t = *(device const float *) (pgb_ptr + (uint64_t) (args.n_pend + t) * args.nb82);

            if (tid < D) {
                sh_lower[tid] = k_t[tid];
            }
            if (tid < V) {
                sh_lower[D + tid] = v_t[v0 + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                float ps = 0.0f;
                FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
                    simdgroup_store(state[ri][ci], sg_stage, 8u, ulong2(0), true);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    const uint s_off = lc * 8u + q4 * 2u;
                    const uint k_off = r_base + ri * 8u + q4 * 2u;
                    ps = fma(sg_stage[s_off + 0u] * decay, sh_lower[k_off + 0u], ps);
                    ps = fma(sg_stage[s_off + 1u] * decay, sh_lower[k_off + 1u], ps);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                ps += simd_shuffle_xor(ps, 8u);
                ps += simd_shuffle_xor(ps, 16u);
                if (lid < 8u) {
                    sh_delta_f32[128u + sg * 16u + ci * 8u + lc] = ps;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < V) {
                float dot_v = 0.0f;
                FOR_UNROLL (uint ks = 0u; ks < NSUB; ++ks) {
                    dot_v += sh_delta_f32[128u + ks * 16u + tid];
                }
                sh_delta_f32[tid] = beta_t * (sh_lower[D + tid] - dot_v);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                const float dv = sh_delta_f32[ci * 8u + lc];
                FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
                    simdgroup_store(state[ri][ci], sg_stage, 8u, ulong2(0), true);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    const uint s_off = lc * 8u + q4 * 2u;
                    const uint k_off = r_base + ri * 8u + q4 * 2u;
                    sg_stage[s_off + 0u] = fma(sh_lower[k_off + 0u], dv, sg_stage[s_off + 0u] * decay);
                    sg_stage[s_off + 1u] = fma(sh_lower[k_off + 1u], dv, sg_stage[s_off + 1u] * decay);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    simdgroup_load(state[ri][ci], sg_stage, 8u, ulong2(0), true);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device const float * q_base = (device const float *) (q + i03 * args.nb03 + i01 * args.nb01);
    device const float * k_base = (device const float *) (k + i13 * args.nb13 + i11 * args.nb11);
    device const float * v_base = (device const float *) (v + i23 * args.nb23 + i21 * args.nb21);
    device const float * g_base = (device const float *) g + (i23 * n_tokens * H + i21);
    device const float * b_base = (device const float *) b + (i23 * n_tokens * H + i21);

    device float * dst_attn = (device float *) dst + (i23 * n_tokens * H + i21) * S_v + v0;

    const ulong ns02 = (ulong) args.ns02;
    const ulong ns12 = (ulong) args.ns12;
    const uint full_tokens = (n_tokens / C) * C;

    for (uint t0 = 0u; t0 < full_tokens; t0 += C) {
        device const float * q_chk = q_base + (ulong) t0 * ns02;
        device const float * k_chk = k_base + (ulong) t0 * ns12;

        // Phase 1: Load V, prefix-sum g/beta, and mirror state directly into sh_s (FP32).
        {
            const uint tr = tid / V;
            const uint vc = tid % V;
            sh_delta_f32[tid] = v_base[(int64_t) (t0 + tr) * args.ns22 + v0 + vc];
        }

        if (sg == 0u) {
            const float gv = (lid < C) ? g_base[(t0 + lid) * H] : 0.0f;
            const float bv = (lid < C) ? b_base[(t0 + lid) * H] : 0.0f;
            const float acc = simd_prefix_inclusive_sum(gv);
            const float plast = simd_broadcast(acc, (ushort) (C - 1u));
            if (lid < C) {
                sh_prefix[lid] = acc;
                sh_ep[lid]     = exp(acc);
                sh_beta[lid]   = bv;
                sh_carry[lid]  = exp(plast - acc);
            }
        }

        FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
            FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
                simdgroup_store(state[ri][ci], sh_s + (ci * 8u) * LDP + (r_base + ri * 8u), LDP, ulong2(0), true);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Zero split-K native FP32 GEMMs across all 8 simdgroups.
        simdgroup_float8x8 O_base[2];

        if (sg < 2u) {
            const uint r_o = sg * 8u;
            simdgroup_float8x8 ks[2];
            ks[0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            ks[1] = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (uint kk = 0u; kk < D; kk += 8u) {
                simdgroup_float8x8 kf;
                simdgroup_load(kf, k_chk + (ulong) r_o * ns12 + kk, ns12, ulong2(0), false);
                FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                    simdgroup_float8x8 sb;
                    simdgroup_load(sb, sh_s + (ci * 8u) * LDP + kk, LDP, ulong2(0), true);
                    simdgroup_multiply_accumulate(ks[ci], kf, sb, ks[ci]);
                }
            }

            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                simdgroup_store(ks[ci], sg_stage, 8u, ulong2(0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lid; i < 64u; i += 32u) {
                    const uint tr = r_o + (i >> 3u);
                    const uint vc = ci * 8u + (i & 7u);
                    const uint di = tr * V + vc;
                    sh_delta_f32[di] = sh_beta[tr] * (sh_delta_f32[di] - sh_ep[tr] * sg_stage[i]);
                }
                if (ci == 0u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else if (sg < 4u) {
            const uint r_o = (sg - 2u) * 8u;
            O_base[0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            O_base[1] = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (uint kk = 0u; kk < D; kk += 8u) {
                simdgroup_float8x8 qf;
                simdgroup_load(qf, q_chk + (ulong) r_o * ns02 + kk, ns02, ulong2(0), false);
                FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                    simdgroup_float8x8 sb;
                    simdgroup_load(sb, sh_s + (ci * 8u) * LDP + kk, LDP, ulong2(0), true);
                    simdgroup_multiply_accumulate(O_base[ci], qf, sb, O_base[ci]);
                }
            }

            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                simdgroup_store(O_base[ci], sg_stage, 8u, ulong2(0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lid; i < 64u; i += 32u) {
                    const uint tr = r_o + (i >> 3u);
                    sg_stage[i] *= sh_ep[tr] * scale;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(O_base[ci], sg_stage, 8u, ulong2(0), false);
                if (ci == 0u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else if (sg == 4u) {
            simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (uint kk = 0u; kk < D; kk += 8u) {
                simdgroup_float8x8 k0, k0t;
                simdgroup_load(k0,  k_chk + kk, ns12, ulong2(0), false);
                simdgroup_load(k0t, k_chk + kk, ns12, ulong2(0), true);
                simdgroup_multiply_accumulate(g00, k0, k0t, g00);

                simdgroup_float8x8 k1, k1t;
                simdgroup_load(k1,  k_chk + 8u * ns12 + kk, ns12, ulong2(0), false);
                simdgroup_load(k1t, k_chk + 8u * ns12 + kk, ns12, ulong2(0), true);
                simdgroup_multiply_accumulate(g11, k1, k1t, g11);
            }

            simdgroup_store(g00, sg_stage, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 64u; i += 32u) {
                const uint tr = i >> 3u;
                const uint col = i & 7u;
                float lv = 0.0f;
                if (col < tr) {
                    lv = sg_stage[i] * exp(sh_prefix[tr] - sh_prefix[col]) * sh_beta[tr];
                }
                sh_lower[tr * C + col] = lv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(g11, sg_stage, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 64u; i += 32u) {
                const uint tr = 8u + (i >> 3u);
                const uint col = 8u + (i & 7u);
                float lv = 0.0f;
                if (col < tr) {
                    lv = sg_stage[i] * exp(sh_prefix[tr] - sh_prefix[col]) * sh_beta[tr];
                }
                sh_lower[tr * C + col] = lv;
            }
        } else if (sg == 5u) {
            simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 p10 = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (uint kk = 0u; kk < D; kk += 8u) {
                simdgroup_float8x8 k0t, k1, q1;
                simdgroup_load(k0t, k_chk + kk,             ns12, ulong2(0), true);
                simdgroup_load(k1,  k_chk + 8u * ns12 + kk, ns12, ulong2(0), false);
                simdgroup_multiply_accumulate(g10, k1, k0t, g10);

                simdgroup_load(q1,  q_chk + 8u * ns02 + kk, ns02, ulong2(0), false);
                simdgroup_multiply_accumulate(p10, q1, k0t, p10);
            }

            simdgroup_store(g10, sg_stage, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 64u; i += 32u) {
                const uint tr = 8u + (i >> 3u);
                const uint col = i & 7u;
                sh_lower[tr * C + col] = sg_stage[i] * exp(sh_prefix[tr] - sh_prefix[col]) * sh_beta[tr];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(p10, sg_stage, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 64u; i += 32u) {
                const uint tr = 8u + (i >> 3u);
                const uint col = i & 7u;
                sh_p[tr * C + col] = sg_stage[i] * scale * exp(sh_prefix[tr] - sh_prefix[col]);
            }
        } else if (sg == 6u) {
            simdgroup_float8x8 p00 = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (uint kk = 0u; kk < D; kk += 8u) {
                simdgroup_float8x8 q0, k0t;
                simdgroup_load(q0,  q_chk + kk, ns02, ulong2(0), false);
                simdgroup_load(k0t, k_chk + kk, ns12, ulong2(0), true);
                simdgroup_multiply_accumulate(p00, q0, k0t, p00);
            }

            simdgroup_store(p00, sg_stage, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 64u; i += 32u) {
                const uint tr = i >> 3u;
                const uint col = i & 7u;
                float pv = 0.0f;
                if (col <= tr) {
                    pv = sg_stage[i] * scale * exp(sh_prefix[tr] - sh_prefix[col]);
                }
                sh_p[tr * C + col] = pv;
            }
        } else {
            simdgroup_float8x8 p11 = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (uint kk = 0u; kk < D; kk += 8u) {
                simdgroup_float8x8 q1, k1t;
                simdgroup_load(q1,  q_chk + 8u * ns02 + kk, ns02, ulong2(0), false);
                simdgroup_load(k1t, k_chk + 8u * ns12 + kk, ns12, ulong2(0), true);
                simdgroup_multiply_accumulate(p11, q1, k1t, p11);
            }

            simdgroup_store(p11, sg_stage, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lid; i < 64u; i += 32u) {
                const uint tr = 8u + (i >> 3u);
                const uint col = 8u + (i & 7u);
                float pv = 0.0f;
                if (col <= tr) {
                    pv = sg_stage[i] * scale * exp(sh_prefix[tr] - sh_prefix[col]);
                }
                sh_p[tr * C + col] = pv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Exact FP32 forward substitution across 8 simdgroups (2 cols/sg).
        // Reuse sh_s: U in [0..255], U*carry in [256..511].
        if (lid < 2u) {
            const uint vc = sg * 2u + lid;
            float u[C];
            FOR_UNROLL (uint r = 0u; r < C; ++r) {
                u[r] = sh_delta_f32[r * V + vc];
            }
            FOR_UNROLL (uint r = 1u; r < 8u; ++r) {
                float acc = u[r];
                FOR_UNROLL (uint s_i = 0u; s_i < r; ++s_i) {
                    acc = fma(-sh_lower[r * C + s_i], u[s_i], acc);
                }
                u[r] = acc;
            }
            FOR_UNROLL (uint r = 8u; r < 16u; ++r) {
                float acc = u[r];
                FOR_UNROLL (uint s_i = 0u; s_i < 8u; ++s_i) {
                    acc = fma(-sh_lower[r * C + s_i], u[s_i], acc);
                }
                u[r] = acc;
            }
            FOR_UNROLL (uint r = 9u; r < 16u; ++r) {
                float acc = u[r];
                FOR_UNROLL (uint s_i = 8u; s_i < r; ++s_i) {
                    acc = fma(-sh_lower[r * C + s_i], u[s_i], acc);
                }
                u[r] = acc;
            }
            FOR_UNROLL (uint r = 0u; r < C; ++r) {
                const uint oi = r * V + vc;
                sh_s[oi]         = u[r];
                sh_s[C * V + oi] = u[r] * sh_carry[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: Output O = O_base + P @ U (sg 2..3) overlapped with 8-way state update.
        if (sg == 2u) {
            simdgroup_float8x8 p00;
            simdgroup_load(p00, sh_p, C, ulong2(0), false);
            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                simdgroup_float8x8 u0;
                simdgroup_load(u0, sh_s + ci * 8u, V, ulong2(0), false);
                simdgroup_multiply_accumulate(O_base[ci], p00, u0, O_base[ci]);
                simdgroup_store(O_base[ci], dst_attn + (ulong) t0 * (H * S_v) + ci * 8u, (ulong) (H * S_v), ulong2(0), false);
            }
        } else if (sg == 3u) {
            simdgroup_float8x8 p10, p11;
            simdgroup_load(p10, sh_p + 8u * C,      C, ulong2(0), false);
            simdgroup_load(p11, sh_p + 8u * C + 8u, C, ulong2(0), false);
            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                simdgroup_float8x8 u0, u1;
                simdgroup_load(u0, sh_s + ci * 8u,          V, ulong2(0), false);
                simdgroup_multiply_accumulate(O_base[ci], p10, u0, O_base[ci]);
                simdgroup_load(u1, sh_s + 8u * V + ci * 8u, V, ulong2(0), false);
                simdgroup_multiply_accumulate(O_base[ci], p11, u1, O_base[ci]);
                simdgroup_store(O_base[ci], dst_attn + (ulong) (t0 + 8u) * (H * S_v) + ci * 8u, (ulong) (H * S_v), ulong2(0), false);
            }
        }

        const float cdecay = exp(sh_prefix[C - 1u]);
        FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
            const uint d_off = r_base + ri * 8u;
            simdgroup_float8x8 k0t, k1t;
            simdgroup_load(k0t, k_chk + d_off,             ns12, ulong2(0), true);
            simdgroup_load(k1t, k_chk + 8u * ns12 + d_off, ns12, ulong2(0), true);
            FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
                state[ri][ci].thread_elements()[0] *= cdecay;
                state[ri][ci].thread_elements()[1] *= cdecay;

                simdgroup_float8x8 d0, d1;
                simdgroup_load(d0, sh_s + C * V + ci * 8u,          V, ulong2(0), false);
                simdgroup_multiply_accumulate(state[ri][ci], k0t, d0, state[ri][ci]);
                simdgroup_load(d1, sh_s + C * V + 8u * V + ci * 8u, V, ulong2(0), false);
                simdgroup_multiply_accumulate(state[ri][ci], k1t, d1, state[ri][ci]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Tail (< 16 remaining tokens when n_tokens % 16 != 0).
    for (uint t = full_tokens; t < n_tokens; ++t) {
        device const float * k_t = k_base + (ulong) t * ns12;
        device const float * q_t = q_base + (ulong) t * ns02;
        device const float * v_t = v_base + (int64_t) t * args.ns22;
        const float decay  = exp(g_base[t * H]);
        const float beta_t = b_base[t * H];

        if (tid < D) {
            sh_lower[tid] = k_t[tid];
            sh_p[tid]     = q_t[tid];
        }
        if (tid < V) {
            sh_lower[D + tid] = v_t[v0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
            float ps = 0.0f;
            FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
                simdgroup_store(state[ri][ci], sg_stage, 8u, ulong2(0), true);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint s_off = lc * 8u + q4 * 2u;
                const uint k_off = r_base + ri * 8u + q4 * 2u;
                ps = fma(sg_stage[s_off + 0u] * decay, sh_lower[k_off + 0u], ps);
                ps = fma(sg_stage[s_off + 1u] * decay, sh_lower[k_off + 1u], ps);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            ps += simd_shuffle_xor(ps, 8u);
            ps += simd_shuffle_xor(ps, 16u);
            if (lid < 8u) {
                sh_delta_f32[128u + sg * 16u + ci * 8u + lc] = ps;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < V) {
            float dot_v = 0.0f;
            FOR_UNROLL (uint ks = 0u; ks < NSUB; ++ks) {
                dot_v += sh_delta_f32[128u + ks * 16u + tid];
            }
            sh_delta_f32[tid] = beta_t * (sh_lower[D + tid] - dot_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
            const float dv = sh_delta_f32[ci * 8u + lc];
            float py = 0.0f;
            FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
                simdgroup_store(state[ri][ci], sg_stage, 8u, ulong2(0), true);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint s_off = lc * 8u + q4 * 2u;
                const uint k_off = r_base + ri * 8u + q4 * 2u;
                const float s0 = fma(sh_lower[k_off + 0u], dv, sg_stage[s_off + 0u] * decay);
                const float s1 = fma(sh_lower[k_off + 1u], dv, sg_stage[s_off + 1u] * decay);
                sg_stage[s_off + 0u] = s0;
                sg_stage[s_off + 1u] = s1;
                py = fma(s0, sh_p[k_off + 0u], py);
                py = fma(s1, sh_p[k_off + 1u], py);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_load(state[ri][ci], sg_stage, 8u, ulong2(0), true);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            py += simd_shuffle_xor(py, 8u);
            py += simd_shuffle_xor(py, 16u);
            if (lid < 8u) {
                sh_delta_f32[128u + sg * 16u + ci * 8u + lc] = py;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < V) {
            float y_v = 0.0f;
            FOR_UNROLL (uint ks = 0u; ks < NSUB; ++ks) {
                y_v += sh_delta_f32[128u + ks * 16u + tid];
            }
            dst_attn[(ulong) t * (H * S_v) + tid] = y_v * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final state writeback (supports GGML_METAL_FUSION_GDN_CACHE via args.nb_out / dst_fuse).
    const uint attn_size = n_tokens * H * S_v * n_seqs;
    const bool fused = args.nb_out > 0;
    device float * state_out = (fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + state_head_off;

    FOR_UNROLL (uint ci = 0u; ci < 2u; ++ci) {
        FOR_UNROLL (uint ri = 0u; ri < 2u; ++ri) {
            simdgroup_store(state[ri][ci], state_out + (v0 + ci * 8u) * D + (r_base + ri * 8u), D, ulong2(0), true);
        }
    }
}

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif
