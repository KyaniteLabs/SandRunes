#include "common.h"
#include "dequantize.h"

// Q1_0 dot product: dot = d * (2 * sum(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

constant short FC_mul_mv_nsg    [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg  [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12   [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2     [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3     [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split  [[function_constant(FC_MUL_MV + 5)]];
constant bool  FC_mul_mv_tg_lut [[function_constant(FC_MUL_MV + 6)]];

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    if (FC_mul_mv_nsg == 1) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            const float tot = simd_sum(sumf[row]);
            if (tiisg == 0) {
                dst_f32[r0 + row] = tot;
            }
        }
        return;
    }

    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const char * a_plane = src0 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    float sumf[nr0] = {0.f};

    if (FC_mul_mv_tg_lut) {
        // Cooperative 4-bit FP32 LUT in threadgroup memory: 256 4-element groups (8 Q1_0 blocks)
        // x 17 stride (bank-conflict padded, 17,408 B total). Preserves full FP32 range and precision.
        threadgroup float * lut = (threadgroup float *) shmem;

        const short ix = tiisg >> 2;
        const short iw = (tiisg & 3) * 2;
        const short tid = sgitg * 32 + tiisg;

        threadgroup const float * l0 = lut + (tiisg * 8 + 0) * Q1_0_LUT_STRIDE;
        threadgroup const float * l1 = lut + (tiisg * 8 + 1) * Q1_0_LUT_STRIDE;
        threadgroup const float * l2 = lut + (tiisg * 8 + 2) * Q1_0_LUT_STRIDE;
        threadgroup const float * l3 = lut + (tiisg * 8 + 3) * Q1_0_LUT_STRIDE;
        threadgroup const float * l4 = lut + (tiisg * 8 + 4) * Q1_0_LUT_STRIDE;
        threadgroup const float * l5 = lut + (tiisg * 8 + 5) * Q1_0_LUT_STRIDE;
        threadgroup const float * l6 = lut + (tiisg * 8 + 6) * Q1_0_LUT_STRIDE;
        threadgroup const float * l7 = lut + (tiisg * 8 + 7) * Q1_0_LUT_STRIDE;

        for (int ib_base = 0; ib_base < nb; ib_base += 8) {
            const int n_groups = min(Q1_0_LUT_GROUPS, (nb - ib_base) * 32);
            for (int g = tid; g < n_groups; g += NSG * 32) {
                device const float4 * yg = (device const float4 *)(y + (uint64_t)ib_base * QK1_0) + g;
                const float4 v = *yg;
                const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
                const float s00 = -a0 - a1, s01 = a0 - a1, s10 = -a0 + a1, s11 = a0 + a1;
                const float t00 = -a2 - a3, t01 = a2 - a3, t10 = -a2 + a3, t11 = a2 + a3;
                threadgroup float * dst_l = lut + g * Q1_0_LUT_STRIDE;
                dst_l[ 0] = s00 + t00; dst_l[ 1] = s01 + t00; dst_l[ 2] = s10 + t00; dst_l[ 3] = s11 + t00;
                dst_l[ 4] = s00 + t01; dst_l[ 5] = s01 + t01; dst_l[ 6] = s10 + t01; dst_l[ 7] = s11 + t01;
                dst_l[ 8] = s00 + t10; dst_l[ 9] = s01 + t10; dst_l[10] = s10 + t10; dst_l[11] = s11 + t10;
                dst_l[12] = s00 + t11; dst_l[13] = s01 + t11; dst_l[14] = s10 + t11; dst_l[15] = s11 + t11;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int ib = ib_base + ix;
            if (ib < nb && first_row < args.ne01) {
                // Keep row clamp branchless inside FOR_UNROLL (branching regresses AGX unrolling by ~17%);
                // out-of-range lanes are discarded at the final write.
                FOR_UNROLL (short row = 0; row < nr0; ++row) {
                    const int r = min(first_row + row, args.ne01 - 1);
                    device const block_q1_0 * qb = (device const block_q1_0 *)(a_plane + (uint64_t)r * args.nb01) + ib;
                    device const uint16_t * qs16 = (device const uint16_t *) qb->qs + iw;
                    const uint b0 = qs16[0];
                    const uint b1 = qs16[1];
                    const float acc0 = (l0[b0 & 0xFu] + l1[(b0 >> 4) & 0xFu])
                                     + (l2[(b0 >> 8) & 0xFu] + l3[(b0 >> 12) & 0xFu]);
                    const float acc1 = (l4[b1 & 0xFu] + l5[(b1 >> 4) & 0xFu])
                                     + (l6[(b1 >> 8) & 0xFu] + l7[(b1 >> 12) & 0xFu]);
                    sumf[row] += float(qb->d) * (acc0 + acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (first_row >= args.ne01) {
            return;
        }

        device const block_q1_0 * ax[nr0];
        for (int row = 0; row < nr0; ++row) {
            const int r = min(first_row + row, args.ne01 - 1);
            ax[row] = (device const block_q1_0 *) (a_plane + (uint64_t)r * args.nb01);
        }

        float yl[16];

        const short ix = (tiisg/8);
        const short il = (tiisg%8)*16;

        device const float * yb = y + ix*QK1_0 + il;

        for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
            float sumy = 0.f;

            FOR_UNROLL (short i = 0; i < 16; i++) {
                yl[i] = yb[i];
                sumy += yb[i];
            }

            FOR_UNROLL (short row = 0; row < nr0; row++) {
                sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
            }

            yb += QK1_0 * (N_SIMDWIDTH/8);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem[[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const char * a_plane = src0 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    float sumf[nr0] = {0.f};

    if (FC_mul_mv_tg_lut) {
        // Cooperative 4-bit FP32 LUT in threadgroup memory: 256 2-element pairs (8 Q2_0 blocks)
        // x 17 stride (bank-conflict padded, 17,408 B total). Preserves full FP32 range and precision.
        threadgroup float * lut = (threadgroup float *) shmem;

        const short ix = tiisg >> 2;
        const short iw = (tiisg & 3) * 2;
        const short tid = sgitg * 32 + tiisg;

        threadgroup const float * l0 = lut + (tiisg * 8 + 0) * Q2_0_LUT_STRIDE;
        threadgroup const float * l1 = lut + (tiisg * 8 + 1) * Q2_0_LUT_STRIDE;
        threadgroup const float * l2 = lut + (tiisg * 8 + 2) * Q2_0_LUT_STRIDE;
        threadgroup const float * l3 = lut + (tiisg * 8 + 3) * Q2_0_LUT_STRIDE;
        threadgroup const float * l4 = lut + (tiisg * 8 + 4) * Q2_0_LUT_STRIDE;
        threadgroup const float * l5 = lut + (tiisg * 8 + 5) * Q2_0_LUT_STRIDE;
        threadgroup const float * l6 = lut + (tiisg * 8 + 6) * Q2_0_LUT_STRIDE;
        threadgroup const float * l7 = lut + (tiisg * 8 + 7) * Q2_0_LUT_STRIDE;

        for (int ib_base = 0; ib_base < nb; ib_base += 8) {
            const int n_groups = min(Q2_0_LUT_GROUPS, (nb - ib_base) * 32);
            for (int g = tid; g < n_groups; g += NSG * 32) {
                device const float2 * yg = (device const float2 *)(y + (uint64_t)ib_base * QK2_0) + g;
                const float2 v = *yg;
                const float a0 = v[0], a1 = v[1];
                const float u0 = -a0, u2 = a0, u3 = 2.0f * a0;
                const float v0 = -a1, v2 = a1, v3 = 2.0f * a1;
                threadgroup float * dst_l = lut + g * Q2_0_LUT_STRIDE;
                dst_l[ 0] = u0 + v0; dst_l[ 1] = v0;   dst_l[ 2] = u2 + v0; dst_l[ 3] = u3 + v0;
                dst_l[ 4] = u0;      dst_l[ 5] = 0.0f; dst_l[ 6] = u2;      dst_l[ 7] = u3;
                dst_l[ 8] = u0 + v2; dst_l[ 9] = v2;   dst_l[10] = u2 + v2; dst_l[11] = u3 + v2;
                dst_l[12] = u0 + v3; dst_l[13] = v3;   dst_l[14] = u2 + v3; dst_l[15] = u3 + v3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int ib = ib_base + ix;
            if (ib < nb && first_row < args.ne01) {
                FOR_UNROLL (short row = 0; row < nr0; ++row) {
                    const int r = min(first_row + row, args.ne01 - 1);
                    device const block_q2_0 * qb = (device const block_q2_0 *)(a_plane + (uint64_t)r * args.nb01) + ib;
                    device const uint16_t * qs16 = (device const uint16_t *) qb->qs + iw;
                    const uint b0 = qs16[0];
                    const uint b1 = qs16[1];
                    const float acc0 = (l0[b0 & 0xFu] + l1[(b0 >> 4) & 0xFu])
                                     + (l2[(b0 >> 8) & 0xFu] + l3[(b0 >> 12) & 0xFu]);
                    const float acc1 = (l4[b1 & 0xFu] + l5[(b1 >> 4) & 0xFu])
                                     + (l6[(b1 >> 8) & 0xFu] + l7[(b1 >> 12) & 0xFu]);
                    sumf[row] += float(qb->d) * (acc0 + acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (first_row >= args.ne01) {
            return;
        }

        device const block_q2_0 * ax[nr0];
        for (int row = 0; row < nr0; ++row) {
            const int r = min(first_row + row, args.ne01 - 1);
            ax[row] = (device const block_q2_0 *) (a_plane + (uint64_t)r * args.nb01);
        }

        float yl[16];

        // group 64: 4 sub-blocks of 16 weights per Q2_0 block
        const short ix = (tiisg/4);
        const short il = (tiisg%4)*16;

        device const float * yb = y + ix*QK2_0 + il;

        for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
            float sumy = 0.f;

            FOR_UNROLL (short i = 0; i < 16; i++) {
                yl[i] = yb[i];
                sumy += yb[i];
            }

            FOR_UNROLL (short row = 0; row < nr0; row++) {
                sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
            }

            yb += QK2_0 * (N_SIMDWIDTH/4);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem[[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t plane_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    const short ix  = tiisg/8;        // 0..3: 8 consecutive lanes coalesce on the same block_q3_K
    const short tid = tiisg%8;        // 0..7
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    const int4 qm_v = il == 0 ? int4(0x0003, 0x0300, 0x000c, 0x0c00)
                              : int4(0x0030, 0x3000, 0x00c0, 0xc000);
    const int32_t qm0 = qm_v[0], qm1 = qm_v[1], qm2 = qm_v[2], qm3 = qm_v[3];

    const ushort4 hm = mm[2*ip + il/2];
    const uint16_t hm0 = hm[0], hm1 = hm[1], hm2 = hm[2], hm3 = hm[3];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        for (short row = 0; row < nr0; ++row) {
            const int r = min(first_row + (int)row, (int)args.ne0 - 1);
            device const block_q3_K * xr = (device const block_q3_K *)(src0 + plane_off0 + (uint64_t)r * args.nb01) + i;
            device const uint16_t * q = (device const uint16_t *)(xr->qs + q_offset);
            device const uint16_t * h = (device const uint16_t *)(xr->hmask + l0);
            device const uint16_t * a = (device const uint16_t *)(xr->scales);
            const float d_all = (float)xr->d;

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t  qs = q[l/2];
                const uint16_t hs = h[l/2];
                s1 += yl[l+0] * (qs & qm0);
                s2 += yl[l+1] * (qs & qm1);
                s3 += ((hs & hm0) ? 0.f : yl[l+0]) + ((hs & hm1) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm2);
                s5 += yl[l+17] * (qs & qm3);
                s6 += ((hs & hm2) ? 0.f : yl[l+16]) + ((hs & hm3) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t  qs = q[l/2+8];
                const uint16_t hs = h[l/2+8];
                s1 += yl[l+8] * (qs & qm0);
                s2 += yl[l+9] * (qs & qm1);
                s3 += ((hs & hm0) ? 0.f : yl[l+8]) + ((hs & hm1) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm2);
                s5 += yl[l+25] * (qs & qm3);
                s6 += ((hs & hm2) ? 0.f : yl[l+24]) + ((hs & hm3) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, short RG, typename args_t>
void kernel_mul_mv_q5_K_f32_rg_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = ((r0 * NSG + sgitg) * RG + (tiisg%4)/(4/RG)) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = (tiisg%4)%(4/RG);
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4/RG) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += (4/RG) * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    // sums over the lanes of a row group: lane bits 0-1 select the group of ix, the row group is their high bits
    constexpr ushort RGM = RG == 4 ? 3 : RG == 2 ? 2 : 0;

    for (int row = 0; row < nr0; ++row) {
        float tot = sumf[row];
        if (RG == 1) {
            tot = simd_sum(tot);
        } else {
            FOR_UNROLL (ushort m = 1; m < 32; m <<= 1) {
                if (!(m & RGM)) {
                    tot += simd_shuffle_xor(tot, m);
                }
            }
        }
        if ((tiisg & ~RGM) == 0 && first_row + row < args.ne0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    kernel_mul_mv_q5_K_f32_rg_impl<nr0, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (nb == 1 && (nr0 % 2) == 0) {
        device const float * y = yy + y_offset;
        const float4 y0 = float4(y[ 0], y[ 1], y[ 2], y[ 3]);
        const float4 y1 = float4(y[32], y[33], y[34], y[35]);
        const float4 y2 = float4(y[64], y[65], y[66], y[67]);
        const float4 y3 = float4(y[96], y[97], y[98], y[99]);

        FOR_UNROLL (short rb = 0; rb < nr0; rb += 2) {
            const int row = first_row + rb + ix;
            float s = 0.0f;
            if (row < args.ne0) {
                device const block_q6_K * xr = (device const block_q6_K *)(src0 + offset0 + (uint64_t)(rb + ix) * args.nb01);
                device const uint16_t * q1_16 = (device const uint16_t *)(xr->ql + q_offset_l);
                device const uint16_t * q2_16 = (device const uint16_t *)(xr->ql + q_offset_l + 32);
                device const uint16_t * qh_16 = (device const uint16_t *)(xr->qh + q_offset_h);
                const uint32_t q1w = (uint32_t)q1_16[0] | ((uint32_t)q1_16[1] << 16);
                const uint32_t q2w = (uint32_t)q2_16[0] | ((uint32_t)q2_16[1] << 16);
                const uint32_t qhw = (uint32_t)qh_16[0] | ((uint32_t)qh_16[1] << 16);
                const uchar4 b1 = as_type<uchar4>(q1w);
                const uchar4 b2 = as_type<uchar4>(q2w);
                const uchar4 bh = as_type<uchar4>(qhw);
                const float4 w0 = float4(char4((b1 & uchar4(0x0Fu)) | ((bh & uchar4(kmask1)) << 4)) - char4(32));
                const float4 w1 = float4(char4((b2 & uchar4(0x0Fu)) | ((bh & uchar4(kmask2)) << 2)) - char4(32));
                const float4 w2 = float4(char4((b1 >> 4)            | ((bh & uchar4(kmask3))     )) - char4(32));
                const float4 w3 = float4(char4((b2 >> 4)            | ((bh & uchar4(kmask4)) >> 2)) - char4(32));
                device const int8_t * sc = xr->scales + is;
                s = (float)xr->d * (dot(y0, w0) * (float)sc[0] +
                                    dot(y1, w1) * (float)sc[2] +
                                    dot(y2, w2) * (float)sc[4] +
                                    dot(y3, w3) * (float)sc[6]);
            }
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 8);
            s += simd_shuffle_xor(s, 16);
            if (tiisg < 2 && first_row + rb + tiisg < args.ne0) {
                dst_f32[first_row + rb + tiisg] = s;
            }
        }
        return;
    }

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, bool check_bounds, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    if (FC_mul_mv_tg_lut) {
        threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
        const int tid = 32*sgitg + tiisg;
        const int stride = 32*NSG;
        for (int i = tid; i < 1024; i += stride) svalues[i] = iq2s_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row >= args.ne0) {
        return;
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1 && (!check_bounds || first_row + row < args.ne0); row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            if (FC_mul_mv_tg_lut) {
                threadgroup const uint64_t * svalues = (threadgroup const uint64_t *) shmem;
                for (short l = 0; l < 2; ++l) {
                    const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                    const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                    for (short j = 0; j < 8; ++j) {
                        sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                        sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                    }
                }
            } else {
                for (short l = 0; l < 2; ++l) {
                    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                    for (short j = 0; j < 8; ++j) {
                        sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                        sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                    }
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        if ((uint64_t)(tgpig.x + 1) * (uint64_t)FC_mul_mv_nsg * N_R0_IQ2_S_SPLIT <= (uint64_t)args.ne0) {
            kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, false, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        } else {
            kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, true, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        }
    } else {
        if ((uint64_t)(tgpig.x + 1) * (uint64_t)FC_mul_mv_nsg * N_R0_IQ2_S <= (uint64_t)args.ne0) {
            kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, false, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        } else {
            kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, true, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        }
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, bool check_bounds, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    {
        const int tid = 32*sgitg + tiisg;
        const int stride = 32*NSG;
        for (int i = tid; i < 2048; i += stride) sgrid[i] = iq1s_grid_gpu[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row >= args.ne0) {
        return;
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1 && (!check_bounds || first_row + row < args.ne0); row++) {
            const uint16_t qh0 = qh[0];
            const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(sgrid + (qs[0] | ((qh0 << 8) & 0x700)));
            const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(sgrid + (qs[1] | ((qh0 << 5) & 0x700)));
            const threadgroup uint8_t * grid3 = (const threadgroup uint8_t *)(sgrid + (qs[2] | ((qh0 << 2) & 0x700)));
            const threadgroup uint8_t * grid4 = (const threadgroup uint8_t *)(sgrid + (qs[3] | ((qh0 >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh0 & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh0 >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        if ((uint64_t)(tgpig.x + 1) * (uint64_t)FC_mul_mv_nsg * N_R0_IQ1_S_SPLIT <= (uint64_t)args.ne0) {
            kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, false, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        } else {
            kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, true, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        }
    } else {
        if ((uint64_t)(tgpig.x + 1) * (uint64_t)FC_mul_mv_nsg * N_R0_IQ1_S <= (uint64_t)args.ne0) {
            kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, false, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        } else {
            kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, true, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        }
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, bool check_bounds, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    {
        const int tid = 32*sgitg + tiisg;
        const int stride = 32*NSG;
        for (int i = tid; i < 2048; i += stride) sgrid[i] = iq1s_grid_gpu[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row >= args.ne0) {
        return;
    }

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1 && (!check_bounds || first_row + row < args.ne0); row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            const uint8_t qh0 = qh[0];
            const uint8_t qh1 = qh[1];
            const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(sgrid + (qs[0] | ((qh0 << 8) & 0x700)));
            const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(sgrid + (qs[1] | ((qh0 << 4) & 0x700)));
            const threadgroup uint8_t * grid3 = (const threadgroup uint8_t *)(sgrid + (qs[2] | ((qh1 << 8) & 0x700)));
            const threadgroup uint8_t * grid4 = (const threadgroup uint8_t *)(sgrid + (qs[3] | ((qh1 << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh0 & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh0 & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh1 & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh1 & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        if ((uint64_t)(tgpig.x + 1) * (uint64_t)FC_mul_mv_nsg * N_R0_IQ1_M_SPLIT <= (uint64_t)args.ne0) {
            kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, false, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        } else {
            kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, true, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        }
    } else {
        if ((uint64_t)(tgpig.x + 1) * (uint64_t)FC_mul_mv_nsg * N_R0_IQ1_M <= (uint64_t)args.ne0) {
            kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, false, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        } else {
            kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, true, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
        }
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: a 64-weight block holds four 16-weight sub-blocks, each scaled by its own UE4M3 value.
// a thread handles the two sub-blocks of one half of the block, so 16 blocks per loop iteration
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[8];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_NVFP4 + it*32;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];

            // a block is 36 bytes, so its 16 quant bytes are 4-byte aligned and read as four words
            device const uint32_t * pw = (device const uint32_t *)(xb.qs + 16*it);

            const uint32_t w0 = pw[0];
            const uint32_t w1 = pw[1];
            const uint32_t w2 = pw[2];
            const uint32_t w3 = pw[3];

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            float4 acc5 = yl[4]*e2m1_lo4(w2);
            float4 acc6 = yl[5]*e2m1_hi4(w2);
            float4 acc7 = yl[6]*e2m1_lo4(w3);
            float4 acc8 = yl[7]*e2m1_hi4(w3);

            acc1 = (acc1 + acc3) + (acc2 + acc4);
            acc5 = (acc5 + acc7) + (acc6 + acc8);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += ue4m3_to_fp32(xb.d[2*it + 0])*16384.0f*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3])) +
                         ue4m3_to_fp32(xb.d[2*it + 1])*16384.0f*((acc5[0] + acc5[1]) + (acc5[2] + acc5[3]));
        }

        yb += 16 * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

static inline float tq1_0_dot5_u8(uint8_t b, float y0, float y1, float y2, float y3, float y4, float sumy) {
    uint q = (uint) b;
    uint t0 = q * 3u; float acc = (float)(t0 >> 8) * y0;        q = t0 & 255u;
    uint t1 = q * 3u; acc = fma((float)(t1 >> 8), y1, acc);     q = t1 & 255u;
    uint t2 = q * 3u; acc = fma((float)(t2 >> 8), y2, acc);     q = t2 & 255u;
    uint t3 = q * 3u; acc = fma((float)(t3 >> 8), y3, acc);     q = t3 & 255u;
    uint t4 = q * 3u; acc = fma((float)(t4 >> 8), y4, acc);
    return acc - sumy;
}

static inline float tq1_0_dot4_u8(uint8_t b, float y0, float y1, float y2, float y3, float sumy) {
    uint q = (uint) b;
    uint t0 = q * 3u; float acc = (float)(t0 >> 8) * y0;        q = t0 & 255u;
    uint t1 = q * 3u; acc = fma((float)(t1 >> 8), y1, acc);     q = t1 & 255u;
    uint t2 = q * 3u; acc = fma((float)(t2 >> 8), y2, acc);     q = t2 & 255u;
    uint t3 = q * 3u; acc = fma((float)(t3 >> 8), y3, acc);
    return acc - sumy;
}

template<int nr0, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_tq1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq1_0 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row) * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_tq1_0 *) ((device const char *) src0 + offset0);
    }

    float sumf[nr0] = { 0.0f };

    // 16 lanes per block, 2 blocks per simdgroup, 0 B threadgroup memory.
    const short blk  = tiisg >> 4;
    const short itid = tiisg & 15;

    for (int ib = blk; ib < nb; ib += 2) {
        device const float * yb = y + ib * QK_K;

        const float a0 = yb[itid +   0], a1 = yb[itid +  32], a2 = yb[itid +  64], a3 = yb[itid +  96], a4 = yb[itid + 128];
        const float sa = ((a0 + a1) + (a2 + a3)) + a4;

        const float b0 = yb[itid +  16], b1 = yb[itid +  48], b2 = yb[itid +  80], b3 = yb[itid + 112], b4 = yb[itid + 144];
        const float sb = ((b0 + b1) + (b2 + b3)) + b4;

        const float c0 = yb[itid + 160], c1 = yb[itid + 176], c2 = yb[itid + 192], c3 = yb[itid + 208], c4 = yb[itid + 224];
        const float sc = ((c0 + c1) + (c2 + c3)) + c4;

        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, sh = 0.0f;
        if (itid < 4) {
            h0 = yb[itid + 240]; h1 = yb[itid + 244]; h2 = yb[itid + 248]; h3 = yb[itid + 252];
            sh = (h0 + h1) + (h2 + h3);
        }

        FOR_UNROLL (int row = 0; row < nr0; ++row) {
            if (first_row + row < args.ne01) {
                device const block_tq1_0 & xb = ax[row][ib];
                float acc = tq1_0_dot5_u8(xb.qs[itid],        a0, a1, a2, a3, a4, sa)
                          + tq1_0_dot5_u8(xb.qs[itid + 16],   b0, b1, b2, b3, b4, sb)
                          + tq1_0_dot5_u8(xb.qs[itid + 32],   c0, c1, c2, c3, c4, sc);
                if (itid < 4) {
                    acc += tq1_0_dot4_u8(xb.qh[itid], h0, h1, h2, h3, sh);
                }
                sumf[row] += (float) xb.d * acc;
            }
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq1_0_f32")]]
kernel void kernel_mul_mv_tq1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_tq1_0_f32_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_get_rows_tq1_0")]]
kernel void kernel_get_rows_tq1_0(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg  [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x / args.ne10;
    const int32_t i10 = tgpig.x % args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12 * args.nb12 + i11 * args.nb11 + i10 * args.nb10))[0];

    auto psrc = (device const block_tq1_0 *) ((const device char *) src0 + i12 * args.nb03 + i11 * args.nb02 + r * args.nb01);
    auto pdst = (device      float4x4 *)    ((      device char *) dst  + i12 * args.nb3  + i11 * args.nb2  + i10 * args.nb1);

    const int ind = iw0 * ntg.x + tiitg;
    if (ind < args.ne00t) {
        float4x4 temp;
        dequantize_tq1_0(psrc + ind / QK_NL, ind % QK_NL, temp);
        pdst[ind] = temp;
    }
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    // MO-01: a pruned slot carries a negative sentinel id; any id outside [0, ne02)
    // is a zero-output no-op that must never index src0s.
    if (i02 < 0 || i02 >= args.ne02) {
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32_r4")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl<N_R0_ID_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_ID_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_rg2")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_rg_impl<N_R0_ID_Q5_K, 2>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32_r4")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl<N_R0_ID_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_ID_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;
template [[host_name("kernel_mul_mv_id_tq1_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq1_0_f32_impl  <4>>>;

// Zero-barrier SIMD-dedup + bitwise-exact multi-token weight reuse for IQ3_XXS MUL_MAT_ID (n_slots <= 32, !split).
// Keeps ne21 == 1 kernel_mul_mv_id_iq3_xxs_f32 register count and behavior completely untouched.
template<int nr0, int CNT>
static inline void kernel_mul_mv_iq3_xxs_f32_batch_impl(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_cur,
        device const char * src1,
        device       char * dst,
        threadgroup const uint32_t * svalues,
        threadgroup const uint8_t  * ssigns,
        thread const short (&s_ids)[4],
        int    first_row,
        ushort tiisg) {
    const int nb   = args.ne00 / QK_K;
    const int nb32 = nb * (QK_K / 32);

    device const float * y_ptr[CNT];
    FOR_UNROLL (short c = 0; c < CNT; ++c) {
        const int t_c = s_ids[c] / args.nei0;
        const int s_c = s_ids[c] % args.nei0;
        const int64_t i11_c = s_c % args.ne11;
        y_ptr[c] = (device const float *) (src1 + (uint64_t) i11_c * args.nb11 + (uint64_t) t_c * args.nb12) + 32 * tiisg;
    }

    float sumf[nr0][CNT];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        FOR_UNROLL (short c = 0; c < CNT; ++c) {
            sumf[row][c] = 0.0f;
        }
    }

    for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            const int r = min(first_row + row, args.ne01 - 1);
            device const block_iq3_xxs * xr = (device const block_iq3_xxs *) (src0_cur + (uint64_t) r * args.nb01) + ibl;
            device const uint8_t  * q3  = xr->qs + 8 * ib;
            device const uint16_t * gas = (device const uint16_t *) (xr->qs + QK_K/4) + 2 * ib;
            const float db = xr->d;
            const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum0[CNT];
            float sum1[CNT];
            FOR_UNROLL (short c = 0; c < CNT; ++c) {
                sum0[c] = 0.0f;
                sum1[c] = 0.0f;
            }

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *) (svalues + q3[2*l + 0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *) (svalues + q3[2*l + 1]);
                const uint8_t signs = ssigns[(aux32 >> (7*l)) & 127];

                float w0[4];
                float w1[4];
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const float g1 = (float) grid1[j];
                    const float g2 = (float) grid2[j];
                    w0[j] = (signs & (1u << (j + 0))) ? -g1 : g1;
                    w1[j] = (signs & (1u << (j + 4))) ? -g2 : g2;
                }

                FOR_UNROLL (short c = 0; c < CNT; ++c) {
                    device const float * yc = y_ptr[c] + 8 * l;
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        sum0[c] += yc[j + 0] * w0[j];
                        sum1[c] += yc[j + 4] * w1[j];
                    }
                }
            }

            FOR_UNROLL (short c = 0; c < CNT; ++c) {
                sumf[row][c] += d * (sum0[c] + sum1[c]);
            }
        }

        FOR_UNROLL (short c = 0; c < CNT; ++c) {
            y_ptr[c] += 32 * 32;
        }
    }

    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        if (first_row + row < args.ne0) {
            FOR_UNROLL (short c = 0; c < CNT; ++c) {
                const float sum_all = simd_sum(sumf[row][c]);
                if (tiisg == 0) {
                    const int t_c = s_ids[c] / args.nei0;
                    const int s_c = s_ids[c] % args.nei0;
                    device float * dst_c = (device float *) (dst + ((uint64_t) s_c * args.ne0 + (uint64_t) t_c * args.ne1 * args.ne0) * sizeof(float));
                    dst_c[first_row + row] = sum_all * 0.5f;
                }
            }
        }
    }
}

[[host_name("kernel_mul_mv_id_iq3_xxs_f32_batch")]]
kernel void kernel_mul_mv_id_iq3_xxs_f32_batch(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    constexpr short NSG = N_SG_IQ3_XXS;
    constexpr short NR0 = N_R0_IQ3_XXS;

    const int idx  = (int) tgpig.z;
    const int iid1 = idx / args.nei0;
    const int slot = idx % args.nei0;

    const int32_t i02 = ((device const int32_t *) (ids + (uint64_t) iid1 * args.nbi1))[slot];

    // MO-01: pruned sentinel id or any id outside [0, ne02) is a zero-output no-op.
    if (i02 < 0 || i02 >= args.ne02) {
        device float * dst_f32 = (device float *) (dst + ((uint64_t) slot * args.ne0 + (uint64_t) iid1 * args.ne1 * args.ne0) * sizeof(float));
        const ushort nth = ntg.x * ntg.y * ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    // Threadgroup-uniform expert dedup for n_slots <= 32: the lowest slot index picking
    // expert i02 computes all matching slots; later slots exit before LUT init or DRAM reads.
    const int n_slots = args.nei0 * args.nei1;
    int32_t id_lane = -1;
    if ((int) tiisg < n_slots) {
        const int t_lane = (int) tiisg / args.nei0;
        const int s_lane = (int) tiisg % args.nei0;
        id_lane = ((device const int32_t *) (ids + (uint64_t) t_lane * args.nbi1))[s_lane];
    }
    const uint32_t match_mask = (uint32_t) simd_vote::vote_t(simd_ballot(id_lane == i02));
    const uint32_t earlier_mask = (idx == 0) ? 0u : ((1u << idx) - 1u);
    if ((match_mask & earlier_mask) != 0u) {
        return;
    }

    // Initialize IQ3_XXS grid (1024 B) and signs (128 B) once for all matching slots.
    threadgroup uint32_t * svalues = (threadgroup uint32_t *) (shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *) (svalues + 256);
    {
        const int tid = 32 * sgitg + tiisg;
        const int pos_v = tid * 4;
        for (int i = 0; i < 4; ++i) {
            svalues[pos_v + i] = iq3xxs_grid[pos_v + i];
        }
        const int pos_s = tid * 2;
        for (int i = 0; i < 2; ++i) {
            ssigns[pos_s + i] = ksigns_iq2xs[pos_s + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const char * src0_cur = src0s + (uint64_t) i02 * args.nb02;
    const int first_row = ((int) tgpig.x * NSG + sgitg) * NR0;

    uint32_t rem = match_mask;
    while (rem != 0u) {
        short s_ids[4] = {0, 0, 0, 0};
        short cnt = 0;
        while (rem != 0u && cnt < 4) {
            s_ids[cnt++] = (short) ctz(rem);
            rem &= rem - 1u;
        }
        if (cnt == 4) {
            kernel_mul_mv_iq3_xxs_f32_batch_impl<NR0, 4>(args, src0_cur, src1, dst, svalues, ssigns, s_ids, first_row, tiisg);
        } else if (cnt == 3) {
            kernel_mul_mv_iq3_xxs_f32_batch_impl<NR0, 3>(args, src0_cur, src1, dst, svalues, ssigns, s_ids, first_row, tiisg);
        } else if (cnt == 2) {
            kernel_mul_mv_iq3_xxs_f32_batch_impl<NR0, 2>(args, src0_cur, src1, dst, svalues, ssigns, s_ids, first_row, tiisg);
        } else {
            kernel_mul_mv_iq3_xxs_f32_batch_impl<NR0, 1>(args, src0_cur, src1, dst, svalues, ssigns, s_ids, first_row, tiisg);
        }
    }
}

// Collision-density-gated zero-barrier SIMD expert dedup for MUL_MAT_ID (n_slots <= 128).
// Uses pure scalar 64-bit ballot masks (zero thread-stack arrays) so register occupancy stays maximal.
static inline bool helper_mul_mv_id_dedup_128(
        constant ggml_metal_kargs_mul_mv_id & args,
        device       char * dst,
        device const char * ids,
        int     idx,
        int     first_row_tg,
        int     rows_per_tg,
        ushort  tiitg,
        ushort  tiisg,
        ushort  nth,
        thread int32_t  & i02_out,
        thread uint64_t & mask_lo_out,
        thread uint64_t & mask_hi_out) {
    const int iid1 = idx / args.nei0;
    const int slot = idx % args.nei0;

    const int32_t i02 = ((device const int32_t *) (ids + (uint64_t) iid1 * args.nbi1))[slot];

    // MO-01: pruned sentinel id or any id outside [0, ne02) zeroes this threadgroup's row slice.
    if (i02 < 0 || i02 >= args.ne02) {
        device float * dst_f32 = (device float *) (dst + ((uint64_t) slot * args.ne0 + (uint64_t) iid1 * args.ne1 * args.ne0) * sizeof(float));
        const int row_end = min(first_row_tg + rows_per_tg, args.ne0);
        for (int r = first_row_tg + (int) tiitg; r < row_end; r += (int) nth) {
            dst_f32[r] = 0.0f;
        }
        return false;
    }

    const int n_slots = args.nei0 * args.nei1;
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;

    {
        const int lane = (int) tiisg;
        const int32_t id_l = lane < n_slots
            ? ((device const int32_t *) (ids + (uint64_t) (lane / args.nei0) * args.nbi1))[lane % args.nei0]
            : -1;
        m0 = (uint32_t) simd_vote::vote_t(simd_ballot(id_l == i02));
    }
    if (n_slots > 32) {
        const int lane = 32 + (int) tiisg;
        const int32_t id_l = lane < n_slots
            ? ((device const int32_t *) (ids + (uint64_t) (lane / args.nei0) * args.nbi1))[lane % args.nei0]
            : -1;
        m1 = (uint32_t) simd_vote::vote_t(simd_ballot(id_l == i02));
    }
    if (n_slots > 64) {
        const int lane = 64 + (int) tiisg;
        const int32_t id_l = lane < n_slots
            ? ((device const int32_t *) (ids + (uint64_t) (lane / args.nei0) * args.nbi1))[lane % args.nei0]
            : -1;
        m2 = (uint32_t) simd_vote::vote_t(simd_ballot(id_l == i02));
    }
    if (n_slots > 96) {
        const int lane = 96 + (int) tiisg;
        const int32_t id_l = lane < n_slots
            ? ((device const int32_t *) (ids + (uint64_t) (lane / args.nei0) * args.nbi1))[lane % args.nei0]
            : -1;
        m3 = (uint32_t) simd_vote::vote_t(simd_ballot(id_l == i02));
    }

    const uint64_t lo = (uint64_t) m0 | ((uint64_t) m1 << 32);
    const uint64_t hi = (uint64_t) m2 | ((uint64_t) m3 << 32);

    if (idx < 64) {
        const uint64_t earlier = idx == 0 ? 0ull : ((1ull << idx) - 1ull);
        if ((lo & earlier) != 0ull) {
            return false;
        }
    } else {
        const uint64_t earlier_hi = idx == 64 ? 0ull : ((1ull << (idx - 64)) - 1ull);
        if (lo != 0ull || (hi & earlier_hi) != 0ull) {
            return false;
        }
    }

    i02_out     = i02;
    mask_lo_out = lo;
    mask_hi_out = hi;
    return true;
}

static inline short pop_next_slot_128(thread uint64_t & lo, thread uint64_t & hi) {
    if (lo != 0ull) {
        const short s = (short) ctz(lo);
        lo &= lo - 1ull;
        return s;
    }
    const short s = (short) (64 + (int) ctz(hi));
    hi &= hi - 1ull;
    return s;
}

template<int CNT>
static inline void kernel_mul_mv_iq2_xxs_f32_bn(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_cur,
        device const char * src1,
        device       char * dst,
        threadgroup const uint64_t * svalues,
        threadgroup const uint8_t  * ssigns,
        short  s0, short s1,
        int    first_row,
        ushort tiisg) {
    if (first_row >= args.ne01) {
        return;
    }
    const int nb32 = (args.ne00 / QK_K) * (QK_K / 32);

    const int t0 = s0 / args.nei0, sl0 = s0 % args.nei0;
    const int t1 = s1 / args.nei0, sl1 = s1 % args.nei0;

    device const float * y0_ptr = (device const float *) (src1 + (uint64_t) (sl0 % args.ne11) * args.nb11 + (uint64_t) t0 * args.nb12) + 32 * tiisg;
    device const float * y1_ptr = CNT >= 2 ? (device const float *) (src1 + (uint64_t) (sl1 % args.ne11) * args.nb11 + (uint64_t) t1 * args.nb12) + 32 * tiisg : y0_ptr;

    float sum0_0 = 0.0f, sum0_1 = 0.0f, sum0_2 = 0.0f, sum0_3 = 0.0f;
    float sum1_0 = 0.0f, sum1_1 = 0.0f, sum1_2 = 0.0f, sum1_3 = 0.0f;

    const uint64_t row_step1 = (first_row + 1 < args.ne01) ? args.nb01 : 0;
    const uint64_t row_step2 = (first_row + 2 < args.ne01) ? args.nb01 : 0;
    const uint64_t row_step3 = (first_row + 3 < args.ne01) ? args.nb01 : 0;
    device const char * r0_base = src0_cur + (uint64_t) first_row * args.nb01;

    for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);
        const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xxs);

        device const block_iq2_xxs * xr0 = (device const block_iq2_xxs *) (r0_base + blk_off);
        device const block_iq2_xxs * xr1 = (device const block_iq2_xxs *) ((device const char *) xr0 + row_step1);
        device const block_iq2_xxs * xr2 = (device const block_iq2_xxs *) ((device const char *) xr1 + row_step2);
        device const block_iq2_xxs * xr3 = (device const block_iq2_xxs *) ((device const char *) xr2 + row_step3);

        device const uint16_t * q2_0 = xr0->qs + 4 * ib;
        device const uint16_t * q2_1 = xr1->qs + 4 * ib;
        device const uint16_t * q2_2 = xr2->qs + 4 * ib;
        device const uint16_t * q2_3 = xr3->qs + 4 * ib;

        const uint32_t g4_0 = (uint32_t) q2_0[0] | ((uint32_t) q2_0[1] << 16), a32_0 = (uint32_t) q2_0[2] | ((uint32_t) q2_0[3] << 16);
        const uint32_t g4_1 = (uint32_t) q2_1[0] | ((uint32_t) q2_1[1] << 16), a32_1 = (uint32_t) q2_1[2] | ((uint32_t) q2_1[3] << 16);
        const uint32_t g4_2 = (uint32_t) q2_2[0] | ((uint32_t) q2_2[1] << 16), a32_2 = (uint32_t) q2_2[2] | ((uint32_t) q2_2[3] << 16);
        const uint32_t g4_3 = (uint32_t) q2_3[0] | ((uint32_t) q2_3[1] << 16), a32_3 = (uint32_t) q2_3[2] | ((uint32_t) q2_3[3] << 16);

        const float d0 = (float) xr0->d * (0.5f + (a32_0 >> 28));
        const float d1 = (float) xr1->d * (0.5f + (a32_1 >> 28));
        const float d2 = (float) xr2->d * (0.5f + (a32_2 >> 28));
        const float d3 = (float) xr3->d * (0.5f + (a32_3 >> 28));

        for (short l = 0; l < 4; ++l) {
            const float y0_0 = y0_ptr[8 * l + 0], y0_1 = y0_ptr[8 * l + 1], y0_2 = y0_ptr[8 * l + 2], y0_3 = y0_ptr[8 * l + 3];
            const float y0_4 = y0_ptr[8 * l + 4], y0_5 = y0_ptr[8 * l + 5], y0_6 = y0_ptr[8 * l + 6], y0_7 = y0_ptr[8 * l + 7];

            float y1_0 = 0.0f, y1_1 = 0.0f, y1_2 = 0.0f, y1_3 = 0.0f;
            float y1_4 = 0.0f, y1_5 = 0.0f, y1_6 = 0.0f, y1_7 = 0.0f;
            if (CNT >= 2) {
                y1_0 = y1_ptr[8 * l + 0]; y1_1 = y1_ptr[8 * l + 1]; y1_2 = y1_ptr[8 * l + 2]; y1_3 = y1_ptr[8 * l + 3];
                y1_4 = y1_ptr[8 * l + 4]; y1_5 = y1_ptr[8 * l + 5]; y1_6 = y1_ptr[8 * l + 6]; y1_7 = y1_ptr[8 * l + 7];
            }

            const short sh8 = 8 * l;
            const short sh7 = 7 * l;
            FOR_UNROLL (short row = 0; row < 4; ++row) {
                const uint32_t g4  = row == 0 ? g4_0  : (row == 1 ? g4_1  : (row == 2 ? g4_2  : g4_3));
                const uint32_t a32 = row == 0 ? a32_0 : (row == 1 ? a32_1 : (row == 2 ? a32_2 : a32_3));
                const float    dr  = row == 0 ? d0    : (row == 1 ? d1    : (row == 2 ? d2    : d3));
                threadgroup const uint8_t * grid = (threadgroup const uint8_t *) (svalues + ((g4 >> sh8) & 0xffu));
                const uint8_t signs = ssigns[(a32 >> sh7) & 127u];

                const float w0 = (signs & 0x01u) ? -(float) grid[0] : (float) grid[0];
                const float w1 = (signs & 0x02u) ? -(float) grid[1] : (float) grid[1];
                const float w2 = (signs & 0x04u) ? -(float) grid[2] : (float) grid[2];
                const float w3 = (signs & 0x08u) ? -(float) grid[3] : (float) grid[3];
                const float w4 = (signs & 0x10u) ? -(float) grid[4] : (float) grid[4];
                const float w5 = (signs & 0x20u) ? -(float) grid[5] : (float) grid[5];
                const float w6 = (signs & 0x40u) ? -(float) grid[6] : (float) grid[6];
                const float w7 = (signs & 0x80u) ? -(float) grid[7] : (float) grid[7];

                const float dot0 = y0_0 * w0 + y0_1 * w1 + y0_2 * w2 + y0_3 * w3 +
                                   y0_4 * w4 + y0_5 * w5 + y0_6 * w6 + y0_7 * w7;
                if (row == 0) sum0_0 += dr * dot0;
                if (row == 1) sum0_1 += dr * dot0;
                if (row == 2) sum0_2 += dr * dot0;
                if (row == 3) sum0_3 += dr * dot0;

                if (CNT >= 2) {
                    const float dot1 = y1_0 * w0 + y1_1 * w1 + y1_2 * w2 + y1_3 * w3 +
                                       y1_4 * w4 + y1_5 * w5 + y1_6 * w6 + y1_7 * w7;
                    if (row == 0) sum1_0 += dr * dot1;
                    if (row == 1) sum1_1 += dr * dot1;
                    if (row == 2) sum1_2 += dr * dot1;
                    if (row == 3) sum1_3 += dr * dot1;
                }
            }
        }

        y0_ptr += 32 * 32;
        if (CNT >= 2) {
            y1_ptr += 32 * 32;
        }
    }

    const float tot0_0 = simd_sum(sum0_0), tot0_1 = simd_sum(sum0_1), tot0_2 = simd_sum(sum0_2), tot0_3 = simd_sum(sum0_3);
    if (tiisg == 0) {
        device float * dst0 = (device float *) (dst + ((uint64_t) sl0 * args.ne0 + (uint64_t) t0 * args.ne1 * args.ne0) * sizeof(float));
        if (first_row + 0 < args.ne0) dst0[first_row + 0] = tot0_0 * 0.25f;
        if (first_row + 1 < args.ne0) dst0[first_row + 1] = tot0_1 * 0.25f;
        if (first_row + 2 < args.ne0) dst0[first_row + 2] = tot0_2 * 0.25f;
        if (first_row + 3 < args.ne0) dst0[first_row + 3] = tot0_3 * 0.25f;
    }
    if (CNT >= 2) {
        const float tot1_0 = simd_sum(sum1_0), tot1_1 = simd_sum(sum1_1), tot1_2 = simd_sum(sum1_2), tot1_3 = simd_sum(sum1_3);
        if (tiisg == 0) {
            device float * dst1 = (device float *) (dst + ((uint64_t) sl1 * args.ne0 + (uint64_t) t1 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst1[first_row + 0] = tot1_0 * 0.25f;
            if (first_row + 1 < args.ne0) dst1[first_row + 1] = tot1_1 * 0.25f;
            if (first_row + 2 < args.ne0) dst1[first_row + 2] = tot1_2 * 0.25f;
            if (first_row + 3 < args.ne0) dst1[first_row + 3] = tot1_3 * 0.25f;
        }
    }
}

[[host_name("kernel_mul_mv_id_iq2_xxs_f32_batch")]]
kernel void kernel_mul_mv_id_iq2_xxs_f32_batch(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    constexpr short NSG = N_SG_IQ2_XXS;
    constexpr short NR0 = N_R0_IQ2_XXS;

    int32_t  i02 = -1;
    uint64_t mask_lo = 0ull, mask_hi = 0ull;
    const ushort nth = ntg.x * ntg.y * ntg.z;
    if (!helper_mul_mv_id_dedup_128(args, dst, ids, (int) tgpig.z, (int) tgpig.x * (NSG * NR0), NSG * NR0,
                                    tiitg, tiisg, nth, i02, mask_lo, mask_hi)) {
        return;
    }

    threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *) (svalues + 256);
    {
        const int tid = 32 * sgitg + tiisg;
        const int pos_v = tid * 4;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            svalues[pos_v + i] = iq2xxs_grid[pos_v + i];
        }
        const int pos_s = tid * 2;
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            ssigns[pos_s + i] = ksigns_iq2xs[pos_s + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const char * src0_cur = src0s + (uint64_t) i02 * args.nb02;
    const int first_row = ((int) tgpig.x * NSG + sgitg) * NR0;

    while ((mask_lo | mask_hi) != 0ull) {
        const short s0 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_iq2_xxs_f32_bn<1>(args, src0_cur, src1, dst, svalues, ssigns, s0, 0, first_row, tiisg);
            break;
        }
        const short s1 = pop_next_slot_128(mask_lo, mask_hi);
        kernel_mul_mv_iq2_xxs_f32_bn<2>(args, src0_cur, src1, dst, svalues, ssigns, s0, s1, first_row, tiisg);
    }
}

static inline void q4_0_accum_4rows_8f(
        ushort4 q0, ushort4 q1, ushort4 q2, ushort4 q3,
        float d0, float d1, float d2, float d3,
        device const float * yb,
        thread float & s0, thread float & s1, thread float & s2, thread float & s3) {
    float p0, p1, p2, p3;
    float sumy;
    {
        const float y0 = yb[0], y1 = yb[1] * (1.0f / 256.0f), y2 = yb[2], y3 = yb[3] * (1.0f / 256.0f);
        const float y4 = yb[4], y5 = yb[5] * (1.0f / 256.0f), y6 = yb[6], y7 = yb[7] * (1.0f / 256.0f);
        sumy = yb[0] + yb[1] + yb[2] + yb[3] + yb[4] + yb[5] + yb[6] + yb[7];
        p0 = y0 * (q0.x & 0x000Fu) + y2 * (q0.y & 0x000Fu) + y4 * (q0.z & 0x000Fu) + y6 * (q0.w & 0x000Fu) +
             y1 * (q0.x & 0x0F00u) + y3 * (q0.y & 0x0F00u) + y5 * (q0.z & 0x0F00u) + y7 * (q0.w & 0x0F00u);
        p1 = y0 * (q1.x & 0x000Fu) + y2 * (q1.y & 0x000Fu) + y4 * (q1.z & 0x000Fu) + y6 * (q1.w & 0x000Fu) +
             y1 * (q1.x & 0x0F00u) + y3 * (q1.y & 0x0F00u) + y5 * (q1.z & 0x0F00u) + y7 * (q1.w & 0x0F00u);
        p2 = y0 * (q2.x & 0x000Fu) + y2 * (q2.y & 0x000Fu) + y4 * (q2.z & 0x000Fu) + y6 * (q2.w & 0x000Fu) +
             y1 * (q2.x & 0x0F00u) + y3 * (q2.y & 0x0F00u) + y5 * (q2.z & 0x0F00u) + y7 * (q2.w & 0x0F00u);
        p3 = y0 * (q3.x & 0x000Fu) + y2 * (q3.y & 0x000Fu) + y4 * (q3.z & 0x000Fu) + y6 * (q3.w & 0x000Fu) +
             y1 * (q3.x & 0x0F00u) + y3 * (q3.y & 0x0F00u) + y5 * (q3.z & 0x0F00u) + y7 * (q3.w & 0x0F00u);
    }
    {
        const float y0 = yb[16] * (1.0f / 16.0f), y1 = yb[17] * (1.0f / 4096.0f), y2 = yb[18] * (1.0f / 16.0f), y3 = yb[19] * (1.0f / 4096.0f);
        const float y4 = yb[20] * (1.0f / 16.0f), y5 = yb[21] * (1.0f / 4096.0f), y6 = yb[22] * (1.0f / 16.0f), y7 = yb[23] * (1.0f / 4096.0f);
        sumy = (sumy + yb[16] + yb[17] + yb[18] + yb[19] + yb[20] + yb[21] + yb[22] + yb[23]) * -8.0f;
        p0 += y0 * (q0.x & 0x00F0u) + y2 * (q0.y & 0x00F0u) + y4 * (q0.z & 0x00F0u) + y6 * (q0.w & 0x00F0u) +
              y1 * (q0.x & 0xF000u) + y3 * (q0.y & 0xF000u) + y5 * (q0.z & 0xF000u) + y7 * (q0.w & 0xF000u);
        p1 += y0 * (q1.x & 0x00F0u) + y2 * (q1.y & 0x00F0u) + y4 * (q1.z & 0x00F0u) + y6 * (q1.w & 0x00F0u) +
              y1 * (q1.x & 0xF000u) + y3 * (q1.y & 0xF000u) + y5 * (q1.z & 0xF000u) + y7 * (q1.w & 0xF000u);
        p2 += y0 * (q2.x & 0x00F0u) + y2 * (q2.y & 0x00F0u) + y4 * (q2.z & 0x00F0u) + y6 * (q2.w & 0x00F0u) +
              y1 * (q2.x & 0xF000u) + y3 * (q2.y & 0xF000u) + y5 * (q2.z & 0xF000u) + y7 * (q2.w & 0xF000u);
        p3 += y0 * (q3.x & 0x00F0u) + y2 * (q3.y & 0x00F0u) + y4 * (q3.z & 0x00F0u) + y6 * (q3.w & 0x00F0u) +
              y1 * (q3.x & 0xF000u) + y3 * (q3.y & 0xF000u) + y5 * (q3.z & 0xF000u) + y7 * (q3.w & 0xF000u);
    }
    s0 += d0 * (sumy + p0);
    s1 += d1 * (sumy + p1);
    s2 += d2 * (sumy + p2);
    s3 += d3 * (sumy + p3);
}

template<int CNT>
static inline void kernel_mul_mv_q4_0_f32_bn(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_cur,
        device const char * src1,
        device       char * dst,
        short  s0, short s1,
        int    first_row,
        ushort tiisg) {
    if (first_row >= args.ne01) {
        return;
    }
    const int nb   = args.ne00 / QK4_0;
    const short ix = tiisg / 2;
    const short il = (tiisg % 2) * 8;
    const int y_off = ix * QK4_0 + il;

    const int t0 = s0 / args.nei0, sl0 = s0 % args.nei0;
    const int t1 = s1 / args.nei0, sl1 = s1 % args.nei0;

    device const float * yb0 = (device const float *) (src1 + (uint64_t) (sl0 % args.ne11) * args.nb11 + (uint64_t) t0 * args.nb12) + y_off;
    device const float * yb1 = CNT >= 2 ? (device const float *) (src1 + (uint64_t) (sl1 % args.ne11) * args.nb11 + (uint64_t) t1 * args.nb12) + y_off : yb0;

    float sum0_0 = 0.0f, sum0_1 = 0.0f, sum0_2 = 0.0f, sum0_3 = 0.0f;
    float sum1_0 = 0.0f, sum1_1 = 0.0f, sum1_2 = 0.0f, sum1_3 = 0.0f;

    const int r0 = min(first_row + 0, args.ne01 - 1);
    const int r1 = min(first_row + 1, args.ne01 - 1);
    const int r2 = min(first_row + 2, args.ne01 - 1);
    const int r3 = min(first_row + 3, args.ne01 - 1);
    device const block_q4_0 * ax0 = (device const block_q4_0 *) (src0_cur + (uint64_t) r0 * args.nb01);
    device const block_q4_0 * ax1 = (device const block_q4_0 *) (src0_cur + (uint64_t) r1 * args.nb01);
    device const block_q4_0 * ax2 = (device const block_q4_0 *) (src0_cur + (uint64_t) r2 * args.nb01);
    device const block_q4_0 * ax3 = (device const block_q4_0 *) (src0_cur + (uint64_t) r3 * args.nb01);

    for (int ib = ix; ib < nb; ib += 16) {
        const float d0 = (float) ax0[ib].d, d1 = (float) ax1[ib].d, d2 = (float) ax2[ib].d, d3 = (float) ax3[ib].d;
        device const uint16_t * qs0 = (device const uint16_t *) (ax0 + ib) + 1 + (il >> 1);
        device const uint16_t * qs1 = (device const uint16_t *) (ax1 + ib) + 1 + (il >> 1);
        device const uint16_t * qs2 = (device const uint16_t *) (ax2 + ib) + 1 + (il >> 1);
        device const uint16_t * qs3 = (device const uint16_t *) (ax3 + ib) + 1 + (il >> 1);
        const ushort4 q0 = ushort4(qs0[0], qs0[1], qs0[2], qs0[3]);
        const ushort4 q1 = ushort4(qs1[0], qs1[1], qs1[2], qs1[3]);
        const ushort4 q2 = ushort4(qs2[0], qs2[1], qs2[2], qs2[3]);
        const ushort4 q3 = ushort4(qs3[0], qs3[1], qs3[2], qs3[3]);

        q4_0_accum_4rows_8f(q0, q1, q2, q3, d0, d1, d2, d3, yb0, sum0_0, sum0_1, sum0_2, sum0_3);
        yb0 += 16 * QK4_0;

        if (CNT >= 2) {
            q4_0_accum_4rows_8f(q0, q1, q2, q3, d0, d1, d2, d3, yb1, sum1_0, sum1_1, sum1_2, sum1_3);
            yb1 += 16 * QK4_0;
        }
    }

    const float tot0_0 = simd_sum(sum0_0), tot0_1 = simd_sum(sum0_1), tot0_2 = simd_sum(sum0_2), tot0_3 = simd_sum(sum0_3);
    if (tiisg == 0) {
        device float * dst0 = (device float *) (dst + ((uint64_t) sl0 * args.ne0 + (uint64_t) t0 * args.ne1 * args.ne0) * sizeof(float));
        if (first_row + 0 < args.ne0) dst0[first_row + 0] = tot0_0;
        if (first_row + 1 < args.ne0) dst0[first_row + 1] = tot0_1;
        if (first_row + 2 < args.ne0) dst0[first_row + 2] = tot0_2;
        if (first_row + 3 < args.ne0) dst0[first_row + 3] = tot0_3;
    }
    if (CNT >= 2) {
        const float tot1_0 = simd_sum(sum1_0), tot1_1 = simd_sum(sum1_1), tot1_2 = simd_sum(sum1_2), tot1_3 = simd_sum(sum1_3);
        if (tiisg == 0) {
            device float * dst1 = (device float *) (dst + ((uint64_t) sl1 * args.ne0 + (uint64_t) t1 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst1[first_row + 0] = tot1_0;
            if (first_row + 1 < args.ne0) dst1[first_row + 1] = tot1_1;
            if (first_row + 2 < args.ne0) dst1[first_row + 2] = tot1_2;
            if (first_row + 3 < args.ne0) dst1[first_row + 3] = tot1_3;
        }
    }
}

[[host_name("kernel_mul_mv_id_q4_0_f32_batch")]]
kernel void kernel_mul_mv_id_q4_0_f32_batch(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    constexpr short NSG = N_SG_Q4_0;
    constexpr short NR0 = N_R0_Q4_0;

    int32_t  i02 = -1;
    uint64_t mask_lo = 0ull, mask_hi = 0ull;
    const ushort nth = ntg.x * ntg.y * ntg.z;
    if (!helper_mul_mv_id_dedup_128(args, dst, ids, (int) tgpig.z, (int) tgpig.x * (NSG * NR0), NSG * NR0,
                                    tiitg, tiisg, nth, i02, mask_lo, mask_hi)) {
        return;
    }

    device const char * src0_cur = src0s + (uint64_t) i02 * args.nb02;
    const int first_row = ((int) tgpig.x * NSG + sgitg) * NR0;

    while ((mask_lo | mask_hi) != 0ull) {
        const short s0 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_q4_0_f32_bn<1>(args, src0_cur, src1, dst, s0, 0, first_row, tiisg);
            break;
        }
        const short s1 = pop_next_slot_128(mask_lo, mask_hi);
        kernel_mul_mv_q4_0_f32_bn<2>(args, src0_cur, src1, dst, s0, s1, first_row, tiisg);
    }
}

static inline float q8_0_qtr_dot(char4 q_lo, char4 q_hi, float4 y_lo, float4 y_hi) {
    float s = 0.0f;
    s += (float) q_lo.x * y_lo.x + (float) q_lo.y * y_lo.y + (float) q_lo.z * y_lo.z + (float) q_lo.w * y_lo.w;
    s += (float) q_hi.x * y_hi.x + (float) q_hi.y * y_hi.y + (float) q_hi.z * y_hi.z + (float) q_hi.w * y_hi.w;
    return s;
}

template<int CNT>
static inline void kernel_mul_mv_q8_0_f32_bn(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_cur,
        device const char * src1,
        device       char * dst,
        short  s0, short s1, short s2, short s3,
        int    first_row,
        ushort tiisg) {
    if (first_row >= args.ne01) {
        return;
    }
    const int nb   = args.ne00 / QK8_0;
    const short ix = tiisg / 4;
    const short il = tiisg % 4;
    const int y_off = ix * QK8_0 + il * 8;

    const int t0 = s0 / args.nei0, sl0 = s0 % args.nei0;
    const int t1 = s1 / args.nei0, sl1 = s1 % args.nei0;
    const int t2 = s2 / args.nei0, sl2 = s2 % args.nei0;
    const int t3 = s3 / args.nei0, sl3 = s3 % args.nei0;

    device const float * yb0 = (device const float *) (src1 + (uint64_t) (sl0 % args.ne11) * args.nb11 + (uint64_t) t0 * args.nb12) + y_off;
    device const float * yb1 = CNT >= 2 ? (device const float *) (src1 + (uint64_t) (sl1 % args.ne11) * args.nb11 + (uint64_t) t1 * args.nb12) + y_off : yb0;
    device const float * yb2 = CNT >= 3 ? (device const float *) (src1 + (uint64_t) (sl2 % args.ne11) * args.nb11 + (uint64_t) t2 * args.nb12) + y_off : yb0;
    device const float * yb3 = CNT >= 4 ? (device const float *) (src1 + (uint64_t) (sl3 % args.ne11) * args.nb11 + (uint64_t) t3 * args.nb12) + y_off : yb0;

    float sum0_0 = 0.0f, sum0_1 = 0.0f, sum0_2 = 0.0f, sum0_3 = 0.0f;
    float sum1_0 = 0.0f, sum1_1 = 0.0f, sum1_2 = 0.0f, sum1_3 = 0.0f;
    float sum2_0 = 0.0f, sum2_1 = 0.0f, sum2_2 = 0.0f, sum2_3 = 0.0f;
    float sum3_0 = 0.0f, sum3_1 = 0.0f, sum3_2 = 0.0f, sum3_3 = 0.0f;

    const int r0 = min(first_row + 0, args.ne01 - 1);
    const int r1 = min(first_row + 1, args.ne01 - 1);
    const int r2 = min(first_row + 2, args.ne01 - 1);
    const int r3 = min(first_row + 3, args.ne01 - 1);

    device const block_q8_0 * ax0 = (device const block_q8_0 *) (src0_cur + (uint64_t) r0 * args.nb01);
    device const block_q8_0 * ax1 = (device const block_q8_0 *) (src0_cur + (uint64_t) r1 * args.nb01);
    device const block_q8_0 * ax2 = (device const block_q8_0 *) (src0_cur + (uint64_t) r2 * args.nb01);
    device const block_q8_0 * ax3 = (device const block_q8_0 *) (src0_cur + (uint64_t) r3 * args.nb01);

    for (int ib = ix; ib < nb; ib += 8) {
        const float d0 = (float) ax0[ib].d, d1 = (float) ax1[ib].d, d2 = (float) ax2[ib].d, d3 = (float) ax3[ib].d;
        device const int8_t * qs0 = ax0[ib].qs + il * 8;
        device const int8_t * qs1 = ax1[ib].qs + il * 8;
        device const int8_t * qs2 = ax2[ib].qs + il * 8;
        device const int8_t * qs3 = ax3[ib].qs + il * 8;

        const char4 q0_lo = char4(qs0[0], qs0[1], qs0[2], qs0[3]), q0_hi = char4(qs0[4], qs0[5], qs0[6], qs0[7]);
        const char4 q1_lo = char4(qs1[0], qs1[1], qs1[2], qs1[3]), q1_hi = char4(qs1[4], qs1[5], qs1[6], qs1[7]);
        const char4 q2_lo = char4(qs2[0], qs2[1], qs2[2], qs2[3]), q2_hi = char4(qs2[4], qs2[5], qs2[6], qs2[7]);
        const char4 q3_lo = char4(qs3[0], qs3[1], qs3[2], qs3[3]), q3_hi = char4(qs3[4], qs3[5], qs3[6], qs3[7]);

        {
            const float4 y_lo = float4(yb0[0], yb0[1], yb0[2], yb0[3]);
            const float4 y_hi = float4(yb0[4], yb0[5], yb0[6], yb0[7]);
            sum0_0 += q8_0_qtr_dot(q0_lo, q0_hi, y_lo, y_hi) * d0;
            sum0_1 += q8_0_qtr_dot(q1_lo, q1_hi, y_lo, y_hi) * d1;
            sum0_2 += q8_0_qtr_dot(q2_lo, q2_hi, y_lo, y_hi) * d2;
            sum0_3 += q8_0_qtr_dot(q3_lo, q3_hi, y_lo, y_hi) * d3;
            yb0 += 8 * QK8_0;
        }
        if (CNT >= 2) {
            const float4 y_lo = float4(yb1[0], yb1[1], yb1[2], yb1[3]);
            const float4 y_hi = float4(yb1[4], yb1[5], yb1[6], yb1[7]);
            sum1_0 += q8_0_qtr_dot(q0_lo, q0_hi, y_lo, y_hi) * d0;
            sum1_1 += q8_0_qtr_dot(q1_lo, q1_hi, y_lo, y_hi) * d1;
            sum1_2 += q8_0_qtr_dot(q2_lo, q2_hi, y_lo, y_hi) * d2;
            sum1_3 += q8_0_qtr_dot(q3_lo, q3_hi, y_lo, y_hi) * d3;
            yb1 += 8 * QK8_0;
        }
        if (CNT >= 3) {
            const float4 y_lo = float4(yb2[0], yb2[1], yb2[2], yb2[3]);
            const float4 y_hi = float4(yb2[4], yb2[5], yb2[6], yb2[7]);
            sum2_0 += q8_0_qtr_dot(q0_lo, q0_hi, y_lo, y_hi) * d0;
            sum2_1 += q8_0_qtr_dot(q1_lo, q1_hi, y_lo, y_hi) * d1;
            sum2_2 += q8_0_qtr_dot(q2_lo, q2_hi, y_lo, y_hi) * d2;
            sum2_3 += q8_0_qtr_dot(q3_lo, q3_hi, y_lo, y_hi) * d3;
            yb2 += 8 * QK8_0;
        }
        if (CNT >= 4) {
            const float4 y_lo = float4(yb3[0], yb3[1], yb3[2], yb3[3]);
            const float4 y_hi = float4(yb3[4], yb3[5], yb3[6], yb3[7]);
            sum3_0 += q8_0_qtr_dot(q0_lo, q0_hi, y_lo, y_hi) * d0;
            sum3_1 += q8_0_qtr_dot(q1_lo, q1_hi, y_lo, y_hi) * d1;
            sum3_2 += q8_0_qtr_dot(q2_lo, q2_hi, y_lo, y_hi) * d2;
            sum3_3 += q8_0_qtr_dot(q3_lo, q3_hi, y_lo, y_hi) * d3;
            yb3 += 8 * QK8_0;
        }
    }

    const float tot0_0 = simd_sum(sum0_0), tot0_1 = simd_sum(sum0_1), tot0_2 = simd_sum(sum0_2), tot0_3 = simd_sum(sum0_3);
    if (tiisg == 0) {
        device float * dst0 = (device float *) (dst + ((uint64_t) sl0 * args.ne0 + (uint64_t) t0 * args.ne1 * args.ne0) * sizeof(float));
        if (first_row + 0 < args.ne0) dst0[first_row + 0] = tot0_0;
        if (first_row + 1 < args.ne0) dst0[first_row + 1] = tot0_1;
        if (first_row + 2 < args.ne0) dst0[first_row + 2] = tot0_2;
        if (first_row + 3 < args.ne0) dst0[first_row + 3] = tot0_3;
    }
    if (CNT >= 2) {
        const float tot1_0 = simd_sum(sum1_0), tot1_1 = simd_sum(sum1_1), tot1_2 = simd_sum(sum1_2), tot1_3 = simd_sum(sum1_3);
        if (tiisg == 0) {
            device float * dst1 = (device float *) (dst + ((uint64_t) sl1 * args.ne0 + (uint64_t) t1 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst1[first_row + 0] = tot1_0;
            if (first_row + 1 < args.ne0) dst1[first_row + 1] = tot1_1;
            if (first_row + 2 < args.ne0) dst1[first_row + 2] = tot1_2;
            if (first_row + 3 < args.ne0) dst1[first_row + 3] = tot1_3;
        }
    }
    if (CNT >= 3) {
        const float tot2_0 = simd_sum(sum2_0), tot2_1 = simd_sum(sum2_1), tot2_2 = simd_sum(sum2_2), tot2_3 = simd_sum(sum2_3);
        if (tiisg == 0) {
            device float * dst2 = (device float *) (dst + ((uint64_t) sl2 * args.ne0 + (uint64_t) t2 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst2[first_row + 0] = tot2_0;
            if (first_row + 1 < args.ne0) dst2[first_row + 1] = tot2_1;
            if (first_row + 2 < args.ne0) dst2[first_row + 2] = tot2_2;
            if (first_row + 3 < args.ne0) dst2[first_row + 3] = tot2_3;
        }
    }
    if (CNT >= 4) {
        const float tot3_0 = simd_sum(sum3_0), tot3_1 = simd_sum(sum3_1), tot3_2 = simd_sum(sum3_2), tot3_3 = simd_sum(sum3_3);
        if (tiisg == 0) {
            device float * dst3 = (device float *) (dst + ((uint64_t) sl3 * args.ne0 + (uint64_t) t3 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst3[first_row + 0] = tot3_0;
            if (first_row + 1 < args.ne0) dst3[first_row + 1] = tot3_1;
            if (first_row + 2 < args.ne0) dst3[first_row + 2] = tot3_2;
            if (first_row + 3 < args.ne0) dst3[first_row + 3] = tot3_3;
        }
    }
}

[[host_name("kernel_mul_mv_id_q8_0_f32_batch")]]
kernel void kernel_mul_mv_id_q8_0_f32_batch(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    constexpr short NSG = 2;
    constexpr short NR0 = 4;

    int32_t  i02 = -1;
    uint64_t mask_lo = 0ull, mask_hi = 0ull;
    const ushort nth = ntg.x * ntg.y * ntg.z;
    if (!helper_mul_mv_id_dedup_128(args, dst, ids, (int) tgpig.z, (int) tgpig.x * (NSG * NR0), NSG * NR0,
                                    tiitg, tiisg, nth, i02, mask_lo, mask_hi)) {
        return;
    }

    device const char * src0_cur = src0s + (uint64_t) i02 * args.nb02;
    const int first_row = ((int) tgpig.x * NSG + sgitg) * NR0;

    while ((mask_lo | mask_hi) != 0ull) {
        const short s0 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_q8_0_f32_bn<1>(args, src0_cur, src1, dst, s0, 0, 0, 0, first_row, tiisg);
            break;
        }
        const short s1 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_q8_0_f32_bn<2>(args, src0_cur, src1, dst, s0, s1, 0, 0, first_row, tiisg);
            break;
        }
        const short s2 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_q8_0_f32_bn<3>(args, src0_cur, src1, dst, s0, s1, s2, 0, first_row, tiisg);
            break;
        }
        const short s3 = pop_next_slot_128(mask_lo, mask_hi);
        kernel_mul_mv_q8_0_f32_bn<4>(args, src0_cur, src1, dst, s0, s1, s2, s3, first_row, tiisg);
    }
}

template<int CNT>
static inline void kernel_mul_mv_q4_K_f32_bn(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_cur,
        device const char * src1,
        device       char * dst,
        short  s0, short s1, short s2,
        int    first_row,
        ushort tiisg) {
    if (first_row >= args.ne01) {
        return;
    }
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int   nb = args.ne00 / QK_K;
    const int   y_off = ix * QK_K + 64 * iq + 8 * ir;

    const int t0 = s0 / args.nei0, sl0 = s0 % args.nei0;
    const int t1 = s1 / args.nei0, sl1 = s1 % args.nei0;
    const int t2 = s2 / args.nei0, sl2 = s2 % args.nei0;

    device const float * y4_0 = (device const float *) (src1 + (uint64_t) (sl0 % args.ne11) * args.nb11 + (uint64_t) t0 * args.nb12) + y_off;
    device const float * y4_1 = CNT >= 2 ? (device const float *) (src1 + (uint64_t) (sl1 % args.ne11) * args.nb11 + (uint64_t) t1 * args.nb12) + y_off : y4_0;
    device const float * y4_2 = CNT >= 3 ? (device const float *) (src1 + (uint64_t) (sl2 % args.ne11) * args.nb11 + (uint64_t) t2 * args.nb12) + y_off : y4_0;

    float sum0_0 = 0.0f, sum0_1 = 0.0f;
    float sum1_0 = 0.0f, sum1_1 = 0.0f;
    float sum2_0 = 0.0f, sum2_1 = 0.0f;

    const uint64_t row_step1 = (first_row + 1 < args.ne01) ? args.nb01 : 0;
    device const char * r0_base = src0_cur + (uint64_t) first_row * args.nb01;

    if (CNT == 1) {
        float yl[16];
        float yh[16];
        for (int ib = ix; ib < nb; ib += 4) {
            float4 sumy = {0.0f, 0.0f, 0.0f, 0.0f};
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4_0[i +   0]; sumy.x += yl[i + 0];
                yl[i + 8] = y4_0[i +  32]; sumy.y += yl[i + 8];
                yh[i + 0] = y4_0[i + 128]; sumy.z += yh[i + 0];
                yh[i + 8] = y4_0[i + 160]; sumy.w += yh[i + 8];
            }
            device const block_q4_K * bx = (device const block_q4_K *) (r0_base + (uint64_t) ib * sizeof(block_q4_K));
            FOR_UNROLL (short row = 0; row < 2; ++row) {
                device const uint16_t * sc = (device const uint16_t *) bx->scales + iq;
                device const uint16_t * q1 = (device const uint16_t *) bx->qs + 16 * iq + 4 * ir;
                device const uint16_t * q2 = q1 + 32;
                device const half     * dh = &bx->d;
                const uint16_t sc16_0 = sc[0] & kmask1;
                const uint16_t sc16_1 = sc[2] & kmask1;
                const uint16_t sc16_2 = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                const uint16_t sc16_3 = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    acc1.x += yl[2 * i + 0] * (q1[i] & 0x000Fu);
                    acc1.y += yl[2 * i + 1] * (q1[i] & 0x0F00u);
                    acc1.z += yl[2 * i + 8] * (q1[i] & 0x00F0u);
                    acc1.w += yl[2 * i + 9] * (q1[i] & 0xF000u);
                    acc2.x += yh[2 * i + 0] * (q2[i] & 0x000Fu);
                    acc2.y += yh[2 * i + 1] * (q2[i] & 0x0F00u);
                    acc2.z += yh[2 * i + 8] * (q2[i] & 0x00F0u);
                    acc2.w += yh[2 * i + 9] * (q2[i] & 0xF000u);
                }
                const float val = (float) dh[0] * ((acc1.x + (1.0f / 256.0f) * acc1.y) * (float) (sc16_0 & 0xffu) +
                                                   (acc1.z + (1.0f / 256.0f) * acc1.w) * (float) (sc16_0 >> 8) * (1.0f / 16.0f) +
                                                   (acc2.x + (1.0f / 256.0f) * acc2.y) * (float) (sc16_2 & 0xffu) +
                                                   (acc2.z + (1.0f / 256.0f) * acc2.w) * (float) (sc16_2 >> 8) * (1.0f / 16.0f)) -
                                  (float) dh[1] * (sumy.x * (float) (sc16_1 & 0xffu) + sumy.y * (float) (sc16_1 >> 8) +
                                                   sumy.z * (float) (sc16_3 & 0xffu) + sumy.w * (float) (sc16_3 >> 8));
                if (row == 0) sum0_0 += val; else sum0_1 += val;
                bx = (device const block_q4_K *) ((device const char *) bx + row_step1);
            }
            y4_0 += 4 * QK_K;
        }
    } else {
        for (int ib = ix; ib < nb; ib += 4) {
            device const block_q4_K * bx0 = (device const block_q4_K *) (r0_base + (uint64_t) ib * sizeof(block_q4_K));
            device const block_q4_K * bx1 = (device const block_q4_K *) ((device const char *) bx0 + row_step1);

            device const uint16_t * sc0 = (device const uint16_t *) bx0->scales + iq;
            device const uint16_t * q0  = (device const uint16_t *) bx0->qs + 16 * iq + 4 * ir;
            device const half     * dh0 = &bx0->d;
            const float d0_0 = (float) dh0[0], d1_0 = (float) dh0[1];
            const uint32_t sc0_lo = (uint32_t) (sc0[0] & kmask1) | ((uint32_t) (sc0[2] & kmask1) << 16);
            const uint32_t sc0_hi = (uint32_t) (((sc0[4] >> 0) & kmask2) | ((sc0[0] & kmask3) >> 2)) |
                                    ((uint32_t) (((sc0[4] >> 4) & kmask2) | ((sc0[2] & kmask3) >> 2)) << 16);
            const ushort4 v1_0 = ushort4(q0[0], q0[1], q0[2], q0[3]);
            const ushort4 v2_0 = ushort4(q0[32], q0[33], q0[34], q0[35]);

            device const uint16_t * sc1 = (device const uint16_t *) bx1->scales + iq;
            device const uint16_t * q1  = (device const uint16_t *) bx1->qs + 16 * iq + 4 * ir;
            device const half     * dh1 = &bx1->d;
            const float d0_1 = (float) dh1[0], d1_1 = (float) dh1[1];
            const uint32_t sc1_lo = (uint32_t) (sc1[0] & kmask1) | ((uint32_t) (sc1[2] & kmask1) << 16);
            const uint32_t sc1_hi = (uint32_t) (((sc1[4] >> 0) & kmask2) | ((sc1[0] & kmask3) >> 2)) |
                                    ((uint32_t) (((sc1[4] >> 4) & kmask2) | ((sc1[2] & kmask3) >> 2)) << 16);
            const ushort4 v1_1 = ushort4(q1[0], q1[1], q1[2], q1[3]);
            const ushort4 v2_1 = ushort4(q1[32], q1[33], q1[34], q1[35]);

            #pragma clang loop unroll(disable)
            for (short qtr = 0; qtr < 4; ++qtr) {
                const int q_off = (qtr & 2) * 64 + (qtr & 1) * 32;
                const ushort4 u0 = (qtr < 2) ? v1_0 : v2_0;
                const ushort4 u1 = (qtr < 2) ? v1_1 : v2_1;
                const uint16_t m_lo = (qtr & 1) ? 0x00F0u : 0x000Fu;
                const uint16_t m_hi = (qtr & 1) ? 0xF000u : 0x0F00u;
                const float k_lo = (qtr & 1) ? (1.0f / 16.0f) : 1.0f;
                const float k_hi = (qtr & 1) ? (1.0f / 4096.0f) : (1.0f / 256.0f);
                const uint32_t sw0 = (qtr < 2) ? sc0_lo : sc0_hi;
                const uint32_t sw1 = (qtr < 2) ? sc1_lo : sc1_hi;
                const short sh = (qtr & 1) * 8;
                const float ps0 = d0_0 * (float) ((sw0 >> sh) & 0xffu);
                const float ms0 = d1_0 * (float) ((sw0 >> (sh + 16)) & 0xffu);
                const float ps1 = d0_1 * (float) ((sw1 >> sh) & 0xffu);
                const float ms1 = d1_1 * (float) ((sw1 >> (sh + 16)) & 0xffu);

                const float w0_0 = (float) (u0.x & m_lo) * k_lo, w0_1 = (float) (u0.x & m_hi) * k_hi;
                const float w0_2 = (float) (u0.y & m_lo) * k_lo, w0_3 = (float) (u0.y & m_hi) * k_hi;
                const float w0_4 = (float) (u0.z & m_lo) * k_lo, w0_5 = (float) (u0.z & m_hi) * k_hi;
                const float w0_6 = (float) (u0.w & m_lo) * k_lo, w0_7 = (float) (u0.w & m_hi) * k_hi;

                const float w1_0 = (float) (u1.x & m_lo) * k_lo, w1_1 = (float) (u1.x & m_hi) * k_hi;
                const float w1_2 = (float) (u1.y & m_lo) * k_lo, w1_3 = (float) (u1.y & m_hi) * k_hi;
                const float w1_4 = (float) (u1.z & m_lo) * k_lo, w1_5 = (float) (u1.z & m_hi) * k_hi;
                const float w1_6 = (float) (u1.w & m_lo) * k_lo, w1_7 = (float) (u1.w & m_hi) * k_hi;

                {
                    device const float * yp = y4_0 + q_off;
                    const float y0 = yp[0], y1 = yp[1], y2 = yp[2], y3 = yp[3];
                    const float y4 = yp[4], y5 = yp[5], y6 = yp[6], y7 = yp[7];
                    const float sy = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7;
                    sum0_0 += ps0 * (y0 * w0_0 + y1 * w0_1 + y2 * w0_2 + y3 * w0_3 + y4 * w0_4 + y5 * w0_5 + y6 * w0_6 + y7 * w0_7) - ms0 * sy;
                    sum0_1 += ps1 * (y0 * w1_0 + y1 * w1_1 + y2 * w1_2 + y3 * w1_3 + y4 * w1_4 + y5 * w1_5 + y6 * w1_6 + y7 * w1_7) - ms1 * sy;
                }
                if (CNT >= 2) {
                    device const float * yp = y4_1 + q_off;
                    const float y0 = yp[0], y1 = yp[1], y2 = yp[2], y3 = yp[3];
                    const float y4 = yp[4], y5 = yp[5], y6 = yp[6], y7 = yp[7];
                    const float sy = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7;
                    sum1_0 += ps0 * (y0 * w0_0 + y1 * w0_1 + y2 * w0_2 + y3 * w0_3 + y4 * w0_4 + y5 * w0_5 + y6 * w0_6 + y7 * w0_7) - ms0 * sy;
                    sum1_1 += ps1 * (y0 * w1_0 + y1 * w1_1 + y2 * w1_2 + y3 * w1_3 + y4 * w1_4 + y5 * w1_5 + y6 * w1_6 + y7 * w1_7) - ms1 * sy;
                }
                if (CNT >= 3) {
                    device const float * yp = y4_2 + q_off;
                    const float y0 = yp[0], y1 = yp[1], y2 = yp[2], y3 = yp[3];
                    const float y4 = yp[4], y5 = yp[5], y6 = yp[6], y7 = yp[7];
                    const float sy = y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7;
                    sum2_0 += ps0 * (y0 * w0_0 + y1 * w0_1 + y2 * w0_2 + y3 * w0_3 + y4 * w0_4 + y5 * w0_5 + y6 * w0_6 + y7 * w0_7) - ms0 * sy;
                    sum2_1 += ps1 * (y0 * w1_0 + y1 * w1_1 + y2 * w1_2 + y3 * w1_3 + y4 * w1_4 + y5 * w1_5 + y6 * w1_6 + y7 * w1_7) - ms1 * sy;
                }
            }

            y4_0 += 4 * QK_K;
            if (CNT >= 2) {
                y4_1 += 4 * QK_K;
            }
            if (CNT >= 3) {
                y4_2 += 4 * QK_K;
            }
        }
    }

    const float tot0_0 = simd_sum(sum0_0), tot0_1 = simd_sum(sum0_1);
    if (tiisg == 0) {
        device float * dst0 = (device float *) (dst + ((uint64_t) sl0 * args.ne0 + (uint64_t) t0 * args.ne1 * args.ne0) * sizeof(float));
        if (first_row + 0 < args.ne0) dst0[first_row + 0] = tot0_0;
        if (first_row + 1 < args.ne0) dst0[first_row + 1] = tot0_1;
    }
    if (CNT >= 2) {
        const float tot1_0 = simd_sum(sum1_0), tot1_1 = simd_sum(sum1_1);
        if (tiisg == 0) {
            device float * dst1 = (device float *) (dst + ((uint64_t) sl1 * args.ne0 + (uint64_t) t1 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst1[first_row + 0] = tot1_0;
            if (first_row + 1 < args.ne0) dst1[first_row + 1] = tot1_1;
        }
    }
    if (CNT >= 3) {
        const float tot2_0 = simd_sum(sum2_0), tot2_1 = simd_sum(sum2_1);
        if (tiisg == 0) {
            device float * dst2 = (device float *) (dst + ((uint64_t) sl2 * args.ne0 + (uint64_t) t2 * args.ne1 * args.ne0) * sizeof(float));
            if (first_row + 0 < args.ne0) dst2[first_row + 0] = tot2_0;
            if (first_row + 1 < args.ne0) dst2[first_row + 1] = tot2_1;
        }
    }
}

[[host_name("kernel_mul_mv_id_q4_K_f32_batch")]]
kernel void kernel_mul_mv_id_q4_K_f32_batch(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    constexpr short NSG = N_SG_Q4_K;
    constexpr short NR0 = N_R0_Q4_K;

    int32_t  i02 = -1;
    uint64_t mask_lo = 0ull, mask_hi = 0ull;
    const ushort nth = ntg.x * ntg.y * ntg.z;
    if (!helper_mul_mv_id_dedup_128(args, dst, ids, (int) tgpig.z, (int) tgpig.x * (NSG * NR0), NSG * NR0,
                                    tiitg, tiisg, nth, i02, mask_lo, mask_hi)) {
        return;
    }

    device const char * src0_cur = src0s + (uint64_t) i02 * args.nb02;
    const int first_row = ((int) tgpig.x * NSG + sgitg) * NR0;

    while ((mask_lo | mask_hi) != 0ull) {
        const short s0 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_q4_K_f32_bn<1>(args, src0_cur, src1, dst, s0, 0, 0, first_row, tiisg);
            break;
        }
        const short s1 = pop_next_slot_128(mask_lo, mask_hi);
        if ((mask_lo | mask_hi) == 0ull) {
            kernel_mul_mv_q4_K_f32_bn<2>(args, src0_cur, src1, dst, s0, s1, 0, first_row, tiisg);
            break;
        }
        const short s2 = pop_next_slot_128(mask_lo, mask_hi);
        kernel_mul_mv_q4_K_f32_bn<3>(args, src0_cur, src1, dst, s0, s1, s2, first_row, tiisg);
    }
}
