#include "ggml-fitq2.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

static const uint32_t FITQ2_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t FITQ2_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

static const struct ggml_fitq2_code FITQ2_CODES[GGML_FITQ2_NUM_CODES] = {
    { "fq0p5",  GGML_FITQ2_FAM_V16_LIN,  16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u },
    { "fq0p75", GGML_FITQ2_FAM_V16_TERN, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u },
    { "fq1",    GGML_FITQ2_FAM_U4_V8,     8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au },
    { "fq1p25", GGML_FITQ2_FAM_Q2,        8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u },
    { "fq1p5",  GGML_FITQ2_FAM_Q2,        8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u },
    { "fq1p75", GGML_FITQ2_FAM_Q2,        4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu },
    { "fq2",    GGML_FITQ2_FAM_Q3,        4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u },
    { "fq2p5",  GGML_FITQ2_FAM_Q3,        4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au },
    { "fq3",    GGML_FITQ2_FAM_Q2,        4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu },
    { "fq3p5",  GGML_FITQ2_FAM_Q2,        4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u },
    { "fq4",    GGML_FITQ2_FAM_Q3,        4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu },
    { "fq4p5",  GGML_FITQ2_FAM_Q3,        4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u },
    { "fq5",    GGML_FITQ2_FAM_Q3,        4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u },
    { "fq5p5",  GGML_FITQ2_FAM_Q3,        4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu },
    { "fq6",    GGML_FITQ2_FAM_Q4,        4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u },
};

static inline bool fitq2_is_pow2(int v) {
    return v > 0 && (v & (v - 1)) == 0;
}

static inline void fitq2_store_u32_le(uint8_t * dst, uint32_t v) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    memcpy(dst, &v, 4);
#else
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
#endif
}

static inline float fitq2_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h & 0x7C00u) >> 10;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

const struct ggml_fitq2_code * ggml_fitq2_codes(void) {
    return FITQ2_CODES;
}

const struct ggml_fitq2_code * ggml_fitq2_code_by_name(const char * name) {
    if (!name || name[0] == '\0') {
        return NULL;
    }
    for (int i = 0; i < GGML_FITQ2_NUM_CODES; i++) {
        if (strcmp(FITQ2_CODES[i].name, name) == 0) {
            return &FITQ2_CODES[i];
        }
    }
    return NULL;
}

float ggml_fitq2_code_default_unit(const struct ggml_fitq2_code * c) {
    if (!c) {
        return 0.0f;
    }
    float f;
    memcpy(&f, &c->unit_u32, 4);
    return f;
}

void ggml_fitq2_ring_word_counts(const struct ggml_fitq2_code * c, int n_steps, int * w_c, int * w_f) {
    if (!c || n_steps <= 0) {
        if (w_c) { *w_c = 0; }
        if (w_f) { *w_f = 0; }
        return;
    }
    int wc = (n_steps * c->kS_c + 31) / 32;
    int wf = 0;
    if (c->f_bits == 1)      { wf = (n_steps + 7) / 8; }
    else if (c->f_bits == 2) { wf = n_steps / 4; }
    else if (c->f_bits == 3) { wf = (3 * n_steps + 7) / 8; }
    else if (c->f_bits == 4) { wf = n_steps / 2; }
    if (w_c) { *w_c = wc; }
    if (w_f) { *w_f = wf; }
}

int ggml_fitq2_row_words(const struct ggml_fitq2_code * c, int d_cols) {
    if (!c || d_cols <= 0 || (d_cols % 32) != 0) {
        return -1;
    }
    if (c->V == 16 && (d_cols % 64) != 0) {
        return -1;
    }
    int nfull = d_cols / 256;
    int rem   = d_cols % 256;
    if (rem == 0) {
        return nfull * c->W;
    }
    int ns = rem / c->V;
    if (ns * c->kS_c < c->L || (ns % 4) != 0) {
        return -1;
    }
    int wc = 0, wf = 0;
    ggml_fitq2_ring_word_counts(c, ns, &wc, &wf);
    return nfull * c->W + wc + wf;
}

int ggml_fitq2_check_pad_bits(const struct ggml_fitq2_code * c, const uint32_t * w, int ring_vals) {
    if (!c || !w || ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) {
        return -1;
    }
    if (c->V == 16 && (ring_vals % 64) != 0) {
        return -1;
    }
    int ns = ring_vals / c->V;
    if (ns * c->kS_c < c->L || (ns % 4) != 0) {
        return -1;
    }
    int wc = 0, wf = 0;
    ggml_fitq2_ring_word_counts(c, ns, &wc, &wf);
    int cpad = 32 * wc - ns * c->kS_c;
    if (cpad > 0 && (w[wc - 1] & ((1u << cpad) - 1u)) != 0u) {
        return -2;
    }
    if (c->f_bits == 1 && (ns % 8) == 4) {
        if ((w[wc + wf - 1] & 0xF0F0F0F0u) != 0u) {
            return -3;
        }
    } else if (c->f_bits == 3 && (ns % 8) == 4) {
        if (((w[wc + wf - 2] | w[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) {
            return -3;
        }
    }
    return 0;
}

static void fitq2_unpack_fine(const uint32_t * pw, int ns, int f_bits, uint32_t fw[64]) {
    if (f_bits == 1) {
        int ng = ns / 8;
        for (int g = 0; g < ng; g++) {
            uint32_t u = pw[g];
            for (int s = 0; s < 8; s++) { fw[8 * g + s] = (u >> s) & 0x01010101u; }
        }
        if ((ns & 7) == 4) {
            uint32_t u = pw[ng];
            for (int s = 0; s < 4; s++) { fw[8 * ng + s] = (u >> s) & 0x01010101u; }
        }
    } else if (f_bits == 2) {
        for (int g = 0; g < ns / 4; g++) {
            uint32_t u = pw[g];
            fw[4 * g + 0] = u & 0x03030303u;
            fw[4 * g + 1] = (u >> 2) & 0x03030303u;
            fw[4 * g + 2] = (u >> 4) & 0x03030303u;
            fw[4 * g + 3] = (u >> 6) & 0x03030303u;
        }
    } else if (f_bits == 3) {
        int ng = ns / 8;
        for (int g = 0; g < ng; g++) {
            uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
            fw[8 * g + 0] = u0 & 0x07070707u;
            fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
            fw[8 * g + 2] = u1 & 0x07070707u;
            fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
            fw[8 * g + 4] = u2 & 0x07070707u;
            fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
            fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
        if ((ns & 7) == 4) {
            uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
            fw[8 * ng + 0] = u0 & 0x07070707u;
            fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
            fw[8 * ng + 2] = u1 & 0x07070707u;
            fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
        }
    } else if (f_bits == 4) {
        for (int g = 0; g < ns / 2; g++) {
            uint32_t u = pw[g];
            fw[2 * g + 0] = u & 0x0F0F0F0Fu;
            fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
        }
    }
}

static inline uint32_t fitq2_extract_state(const uint32_t * w, int wc, int B, int L, int kS_c, int t, bool fast_bb) {
    int end_bit = (t + 1) * kS_c;
    if (fast_bb) {
        int s0 = end_bit - L;
        if (s0 < 0) { s0 += B; }
        int j   = s0 >> 5;
        int off = s0 & 31;
        uint64_t comb = ((uint64_t)w[j] << 32) | (uint64_t)w[(j + 1 == wc) ? 0 : (j + 1)];
        uint64_t mask = (L == 32) ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
        return (uint32_t)((comb >> (64 - off - L)) & mask);
    }
    uint32_t st = 0u;
    for (int i = 0; i < L; i++) {
        int pos = (end_bit - L + i) % B;
        if (pos < 0) { pos += B; }
        st = (st << 1) | ((w[pos >> 5] >> (31 - (pos & 31))) & 1u);
    }
    return st;
}

int ggml_fitq2_decode_ring_u8(const struct ggml_fitq2_code * c, const uint32_t * w, int ring_vals, uint8_t * out_q) {
    if (!c || !w || !out_q || ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) {
        return -1;
    }
    if (c->V == 16 && (ring_vals % 64) != 0) {
        return -1;
    }
    int ns = ring_vals / c->V;
    if (ns * c->kS_c < c->L || (ns % 4) != 0) {
        return -1;
    }
    int wc = 0, wf = 0;
    ggml_fitq2_ring_word_counts(c, ns, &wc, &wf);
    int B = ns * c->kS_c;
    bool fast_bb = (B == 32 * wc);

    uint32_t fw[64];
    if (c->f_bits > 0) {
        fitq2_unpack_fine(w + wc, ns, c->f_bits, fw);
    }

    int fam = c->family;
    int V   = c->V;
    int L   = c->L;
    int kSc = c->kS_c;
    uint32_t sc = (uint32_t)c->sc;
    uint32_t dl = (uint32_t)c->delta;

    if (fam == GGML_FITQ2_FAM_V16_LIN) {
        for (int t = 0; t < ns; t++) {
            uint32_t A = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb) * FITQ2_K0[t & 3];
            uint8_t * dst = out_q + t * 16;
            fitq2_store_u32_le(dst +  0, (A >> 0) & 0x03030303u);
            fitq2_store_u32_le(dst +  4, (A >> 2) & 0x03030303u);
            fitq2_store_u32_le(dst +  8, (A >> 4) & 0x03030303u);
            fitq2_store_u32_le(dst + 12, (A >> 6) & 0x03030303u);
        }
    } else if (fam == GGML_FITQ2_FAM_V16_TERN) {
        for (int t = 0; t < ns; t++) {
            uint32_t A = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb) * FITQ2_K0[t & 3];
            uint32_t S = A - ((A >> 1) & 0x55555555u);
            uint8_t * dst = out_q + t * 16;
            fitq2_store_u32_le(dst +  0, (S >> 0) & 0x03030303u);
            fitq2_store_u32_le(dst +  4, (S >> 2) & 0x03030303u);
            fitq2_store_u32_le(dst +  8, (S >> 4) & 0x03030303u);
            fitq2_store_u32_le(dst + 12, (S >> 6) & 0x03030303u);
        }
    } else if (fam == GGML_FITQ2_FAM_U4_V8) {
        for (int t = 0; t < ns; t++) {
            uint32_t A = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb) * FITQ2_K0[t & 3];
            uint8_t * dst = out_q + t * 8;
            fitq2_store_u32_le(dst + 0, A & 0x0F0F0F0Fu);
            fitq2_store_u32_le(dst + 4, (A >> 4) & 0x0F0F0F0Fu);
        }
    } else if (fam == GGML_FITQ2_FAM_Q2) {
        if (V == 8) {
            for (int t = 0; t < ns; t++) {
                uint32_t st = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb);
                uint32_t A  = st * FITQ2_K0[t & 3];
                uint32_t Bw = st * FITQ2_K1[t & 3];
                uint8_t * dst = out_q + t * 8;
                fitq2_store_u32_le(dst + 0, A  - 15u * ((A  >> 4) & 0x0F0F0F0Fu));
                fitq2_store_u32_le(dst + 4, Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            }
        } else {
            for (int t = 0; t < ns; t++) {
                uint32_t A  = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb) * FITQ2_K0[t & 3];
                uint32_t cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                if (c->f_bits > 0) { cw = sc * cw + dl * fw[t]; }
                fitq2_store_u32_le(out_q + t * 4, cw);
            }
        }
    } else if (fam == GGML_FITQ2_FAM_Q3) {
        for (int t = 0; t < ns; t++) {
            uint32_t st = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb);
            uint32_t A  = st * FITQ2_K0[t & 3];
            uint32_t Bw = st * FITQ2_K1[t & 3];
            uint32_t cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            if (c->f_bits > 0) { cw = sc * cw + dl * fw[t]; }
            fitq2_store_u32_le(out_q + t * 4, cw);
        }
    } else if (fam == GGML_FITQ2_FAM_Q4) {
        for (int t = 0; t < ns; t++) {
            uint32_t st = fitq2_extract_state(w, wc, B, L, kSc, t, fast_bb);
            uint32_t A  = st * FITQ2_K0[t & 3];
            uint32_t Bw = st * FITQ2_K1[t & 3];
            uint32_t cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            if (c->f_bits > 0) { cw = sc * cw + dl * fw[t]; }
            fitq2_store_u32_le(out_q + t * 4, cw);
        }
    } else {
        return -1;
    }
    return 0;
}

int ggml_fitq2_decode_packed_u8(const struct ggml_fitq2_code * c, const uint32_t * streams, int n_rows, int k_cols, uint8_t * out_q) {
    if (!c || !streams || !out_q || n_rows <= 0 || k_cols <= 0 || (n_rows % 16) != 0 || (k_cols % 16) != 0) {
        return -1;
    }
    int nt_n = n_rows / 16;
    int nt_k = k_cols / 16;
    uint8_t tile[256];
    for (int tk = 0; tk < nt_k; tk++) {
        for (int tn = 0; tn < nt_n; tn++) {
            const uint32_t * tw = streams + ((size_t)tk * (size_t)nt_n + (size_t)tn) * (size_t)c->W;
            if (ggml_fitq2_decode_ring_u8(c, tw, 256, tile) != 0) {
                return -1;
            }
            for (int r = 0; r < 16; r++) {
                memcpy(out_q + (size_t)(tn * 16 + r) * (size_t)k_cols + (size_t)(tk * 16), tile + r * 16, 16);
            }
        }
    }
    return 0;
}

int ggml_fitq2_decode_packedrow_f32(const struct ggml_fitq2_code * c, const uint32_t * streams, const uint16_t * scales_f16, float unit, int n_rows, int d_cols, float * out_w) {
    if (!c || !streams || !scales_f16 || !out_w || n_rows <= 0) {
        return -1;
    }
    int rw = ggml_fitq2_row_words(c, d_cols);
    if (rw <= 0) {
        return -1;
    }
    int nfull = d_cols / 256;
    int rem   = d_cols % 256;
    uint8_t qbuf[256];
    for (int r = 0; r < n_rows; r++) {
        float sr = fitq2_f16_to_f32(scales_f16[r]);
        const uint32_t * row_w = streams + (size_t)r * (size_t)rw;
        float * dst = out_w + (size_t)r * (size_t)d_cols;
        for (int p = 0; p < nfull; p++) {
            if (ggml_fitq2_decode_ring_u8(c, row_w + (size_t)p * (size_t)c->W, 256, qbuf) != 0) {
                return -1;
            }
            float * pd = dst + (size_t)p * 256u;
            for (int i = 0; i < 256; i++) {
                pd[i] = (((float)qbuf[i] - c->centre) * unit) * sr;
            }
        }
        if (rem > 0) {
            const uint32_t * tw = row_w + (size_t)nfull * (size_t)c->W;
            if (ggml_fitq2_check_pad_bits(c, tw, rem) != 0) {
                return -2;
            }
            if (ggml_fitq2_decode_ring_u8(c, tw, rem, qbuf) != 0) {
                return -1;
            }
            float * pd = dst + (size_t)nfull * 256u;
            for (int i = 0; i < rem; i++) {
                pd[i] = (((float)qbuf[i] - c->centre) * unit) * sr;
            }
        }
    }
    return 0;
}

int ggml_fitq2_apply_signs_f32(float * x, int n, const uint32_t * sign_bits) {
    if (!x || !sign_bits || n <= 0) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if ((sign_bits[i >> 5] >> (i & 31)) & 1u) {
            x[i] = -x[i];
        }
    }
    return 0;
}

int ggml_fitq2_apply_signs_f64(double * x, int n, const uint32_t * sign_bits) {
    if (!x || !sign_bits || n <= 0) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if ((sign_bits[i >> 5] >> (i & 31)) & 1u) {
            x[i] = -x[i];
        }
    }
    return 0;
}

int ggml_fitq2_fwht_f32(float * x, int n, int block) {
    if (!x || n <= 0 || !fitq2_is_pow2(block) || (n % block) != 0) {
        return -1;
    }
    if (block == 1) {
        return 0;
    }
    float inv = (float)(1.0 / sqrt((double)block));
    for (int base = 0; base < n; base += block) {
        float * p = x + base;
        for (int h = 1; h < block; h <<= 1) {
            for (int i = 0; i < block; i += (h << 1)) {
                for (int j = 0; j < h; j++) {
                    float a = p[i + j];
                    float b = p[i + j + h];
                    p[i + j]     = a + b;
                    p[i + j + h] = a - b;
                }
            }
        }
        for (int i = 0; i < block; i++) {
            p[i] *= inv;
        }
    }
    return 0;
}

int ggml_fitq2_fwht_f64(double * x, int n, int block) {
    if (!x || n <= 0 || !fitq2_is_pow2(block) || (n % block) != 0) {
        return -1;
    }
    if (block == 1) {
        return 0;
    }
    double scale = sqrt((double)block);
    for (int base = 0; base < n; base += block) {
        double * p = x + base;
        for (int h = 1; h < block; h <<= 1) {
            for (int i = 0; i < block; i += (h << 1)) {
                for (int j = 0; j < h; j++) {
                    double a = p[i + j];
                    double b = p[i + j + h];
                    p[i + j]     = a + b;
                    p[i + j + h] = a - b;
                }
            }
        }
        for (int i = 0; i < block; i++) {
            p[i] /= scale;
        }
    }
    return 0;
}

static inline int32_t fitq2_rne_clamp_i8(float v) {
    if (!(v == v)) { return 0; }
    if (v >= 127.0f) { return 127; }
    if (v <= -127.0f) { return -127; }
    float fl = floorf(v);
    float d  = v - fl;
    int32_t r = (int32_t)fl;
    if (d > 0.5f || (d == 0.5f && (((uint32_t)r & 1u) != 0u))) {
        r += 1;
    }
    return r;
}

static int fitq2_resolve_a8_block(int k, int block_size) {
    if (k <= 0) {
        return -1;
    }
    if (block_size <= 0) {
        return k;
    }
    if (block_size < 16 || !fitq2_is_pow2(block_size)) {
        return -1;
    }
    int lp2 = k & -k;
    int b = (block_size < lp2) ? block_size : lp2;
    return (k % b == 0) ? b : -1;
}

int ggml_fitq2_quantize_a8_block(const float * x_rot, int m, int k, int block_size, int8_t * out_q, float * out_scale, int32_t * out_block_sum) {
    if (!x_rot || !out_q || !out_scale || m <= 0 || k <= 0) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, block_size);
    if (bsz <= 0) {
        return -1;
    }
    int nb = k / bsz;
    for (int ti = 0; ti < m; ti++) {
        const float * xr = x_rot + (size_t)ti * (size_t)k;
        int8_t * qr = out_q + (size_t)ti * (size_t)k;
        for (int b = 0; b < nb; b++) {
            const float * xb = xr + (size_t)b * (size_t)bsz;
            int8_t * qb = qr + (size_t)b * (size_t)bsz;
            float amax = 0.0f;
            for (int i = 0; i < bsz; i++) {
                float av = fabsf(xb[i]);
                if (av > amax) { amax = av; }
            }
            if (amax < 1e-8f) { amax = 1e-8f; }
            float s_inv = 127.0f / amax;
            out_scale[(size_t)ti * (size_t)nb + (size_t)b] = amax / 127.0f;
            int32_t bsum = 0;
            for (int i = 0; i < bsz; i++) {
                int32_t qv = fitq2_rne_clamp_i8(xb[i] * s_inv);
                qb[i] = (int8_t)qv;
                bsum += qv;
            }
            if (out_block_sum) {
                out_block_sum[(size_t)ti * (size_t)nb + (size_t)b] = bsum;
            }
        }
    }
    return 0;
}

static inline void fitq2_tile16_dot_acc(const uint8_t tile[256], const int8_t a16[16], int32_t * acc, bool xor_s8) {
    int32_t bias = 0;
    if (!xor_s8) {
        for (int j = 0; j < 16; j++) { bias += (int32_t)a16[j]; }
        bias *= 128;
    }
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t va    = vld1q_s8(a16);
    uint8x16_t vxor = vdupq_n_u8(0x80u);
    int32x4_t vzero = vdupq_n_s32(0);
    int32x4_t vbias = vdupq_n_s32(bias);
    for (int r = 0; r < 16; r += 4) {
        int8x16_t q0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(tile + (r + 0) * 16), vxor));
        int8x16_t q1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(tile + (r + 1) * 16), vxor));
        int8x16_t q2 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(tile + (r + 2) * 16), vxor));
        int8x16_t q3 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(tile + (r + 3) * 16), vxor));
        int32x4_t d0 = vdotq_s32(vzero, q0, va);
        int32x4_t d1 = vdotq_s32(vzero, q1, va);
        int32x4_t d2 = vdotq_s32(vzero, q2, va);
        int32x4_t d3 = vdotq_s32(vzero, q3, va);
        int32x4_t s4 = vaddq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), vbias);
        vst1q_s32(acc + r, vaddq_s32(vld1q_s32(acc + r), s4));
    }
#elif defined(__AVX2__)
    __m256i va16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a16));
    __m128i vxor = _mm_set1_epi8((char)0x80u);
    for (int r = 0; r < 16; r++) {
        __m128i q8  = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(tile + r * 16)), vxor);
        __m256i p32 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q8), va16);
        __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
        s4 = _mm_hadd_epi32(s4, s4);
        s4 = _mm_hadd_epi32(s4, s4);
        acc[r] += _mm_cvtsi128_si32(s4) + bias;
    }
#else
    for (int r = 0; r < 16; r++) {
        const uint8_t * qr = tile + r * 16;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) { s += (int32_t)(int8_t)(qr[j] ^ 0x80u) * (int32_t)a16[j]; }
        acc[r] += s + bias;
    }
#endif
}

static inline int32_t fitq2_dot16_u8_s8_xor(const uint8_t * q, const int8_t * a) {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t qs = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q), vdupq_n_u8(0x80u)));
    int32x4_t d  = vdotq_s32(vdupq_n_s32(0), qs, vld1q_s8(a));
    return vaddvq_s32(d);
#elif defined(__AVX2__)
    __m128i q8 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)q), _mm_set1_epi8((char)0x80u));
    __m256i p32 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q8), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a)));
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    s4 = _mm_hadd_epi32(s4, s4);
    s4 = _mm_hadd_epi32(s4, s4);
    return _mm_cvtsi128_si32(s4);
#else
    int32_t s = 0;
    for (int j = 0; j < 16; j++) { s += (int32_t)(int8_t)(q[j] ^ 0x80u) * (int32_t)a[j]; }
    return s;
#endif
}

int ggml_fitq2_dot_packed_a8_blocks(const struct ggml_fitq2_code * c, const uint32_t * streams, const int8_t * a_q, int m, int n, int k, int block_size, int32_t * out_dot, bool signed_i8) {
    if (!c || !streams || !a_q || !out_dot || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    bool xor_s8 = signed_i8 && (c->centre >= 64.0f);
    int nb   = k / bsz;
    int nt_n = n / 16;
    int nt_k = k / 16;
    memset(out_dot, 0, (size_t)m * (size_t)n * (size_t)nb * sizeof(int32_t));
    uint8_t tile[256];
    int32_t tacc[16];
    for (int tk = 0; tk < nt_k; tk++) {
        int b = (tk * 16) / bsz;
        for (int tn = 0; tn < nt_n; tn++) {
            const uint32_t * tw = streams + ((size_t)tk * (size_t)nt_n + (size_t)tn) * (size_t)c->W;
            if (ggml_fitq2_decode_ring_u8(c, tw, 256, tile) != 0) {
                return -1;
            }
            for (int ti = 0; ti < m; ti++) {
                memset(tacc, 0, sizeof(tacc));
                fitq2_tile16_dot_acc(tile, a_q + (size_t)ti * (size_t)k + (size_t)(tk * 16), tacc, xor_s8);
                for (int r = 0; r < 16; r++) {
                    out_dot[((size_t)ti * (size_t)n + (size_t)(tn * 16 + r)) * (size_t)nb + (size_t)b] += tacc[r];
                }
            }
        }
    }
    return 0;
}

static int fitq2_prepare_input_a8(const float * x, int m, int k, const uint32_t * sign_in, int rot_in, int bsz, int8_t * a_q, float * a_scale, int32_t * a_bsum) {
    float * x_rot = (float *)malloc((size_t)m * (size_t)k * sizeof(float));
    if (!x_rot) {
        return -1;
    }
    memcpy(x_rot, x, (size_t)m * (size_t)k * sizeof(float));
    if (rot_in > 1) {
        if (!sign_in) {
            free(x_rot);
            return -1;
        }
        for (int ti = 0; ti < m; ti++) {
            float * xr = x_rot + (size_t)ti * (size_t)k;
            if (ggml_fitq2_apply_signs_f32(xr, k, sign_in) != 0 ||
                ggml_fitq2_fwht_f32(xr, k, rot_in) != 0) {
                free(x_rot);
                return -1;
            }
        }
    }
    int rc = ggml_fitq2_quantize_a8_block(x_rot, m, k, bsz, a_q, a_scale, a_bsum);
    free(x_rot);
    return rc;
}

static int fitq2_finalize_output(const double * w_acc, const float * s_row, double unit, double eff_centre, const float * a_scale, const int32_t * a_bsum, int m, int n, int nb, const uint32_t * out_signs, int rot_out, float * out_y) {
    double * yd = (rot_out > 1) ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    if (rot_out > 1 && !yd) {
        return -1;
    }
    for (int ti = 0; ti < m; ti++) {
        double w_sum_a = 0.0;
        for (int b = 0; b < nb; b++) {
            w_sum_a += (double)a_bsum[(size_t)ti * (size_t)nb + (size_t)b] * (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b];
        }
        const double * wa = w_acc + (size_t)ti * (size_t)n;
        float * yr = out_y + (size_t)ti * (size_t)n;
        if (rot_out > 1) {
            for (int r = 0; r < n; r++) {
                float y_rot = (float)((double)s_row[r] * unit * (wa[r] - eff_centre * w_sum_a));
                yd[r] = (double)y_rot;
            }
            if (ggml_fitq2_fwht_f64(yd, n, rot_out) != 0 ||
                ggml_fitq2_apply_signs_f64(yd, n, out_signs) != 0) {
                free(yd);
                return -1;
            }
            for (int r = 0; r < n; r++) { yr[r] = (float)yd[r]; }
        } else {
            for (int r = 0; r < n; r++) {
                yr[r] = (float)((double)s_row[r] * unit * (wa[r] - eff_centre * w_sum_a));
            }
        }
    }
    free(yd);
    return 0;
}

int ggml_fitq2_mul_mat_a8(const struct ggml_fitq2_code * c, const uint32_t * streams, const float * s_row, float unit, const uint32_t * sign_in, const uint32_t * out_signs, int rot_in, int rot_out, int a8_block_size, const float * x, int m, int n, int k, float * out_y) {
    if (!c || !streams || !s_row || !x || !out_y || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
        return -1;
    }
    if (!fitq2_is_pow2(rot_in) || (k % rot_in) != 0 || !fitq2_is_pow2(rot_out) || (n % rot_out) != 0) {
        return -1;
    }
    if ((rot_in > 1 && !sign_in) || (rot_out > 1 && !out_signs)) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, a8_block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    int nb = k / bsz;
    int8_t  * a_q     = (int8_t *)malloc((size_t)m * (size_t)k);
    float   * a_scale = (float *)malloc((size_t)m * (size_t)nb * sizeof(float));
    int32_t * a_bsum  = (int32_t *)malloc((size_t)m * (size_t)nb * sizeof(int32_t));
    int32_t * acc_blk = (int32_t *)malloc((size_t)m * (size_t)n * sizeof(int32_t));
    double  * w_acc   = (double *)calloc((size_t)m * (size_t)n, sizeof(double));
    if (!a_q || !a_scale || !a_bsum || !acc_blk || !w_acc) {
        free(a_q); free(a_scale); free(a_bsum); free(acc_blk); free(w_acc);
        return -1;
    }
    int rc = fitq2_prepare_input_a8(x, m, k, sign_in, rot_in, bsz, a_q, a_scale, a_bsum);
    if (rc == 0) {
        bool xor_s8 = (c->centre >= 64.0f);
        double eff_centre = xor_s8 ? ((double)c->centre - 128.0) : (double)c->centre;
        int nt_n = n / 16;
        int tk_per_blk = bsz / 16;
        uint8_t tile[256];
        for (int b = 0; b < nb && rc == 0; b++) {
            memset(acc_blk, 0, (size_t)m * (size_t)n * sizeof(int32_t));
            int tk0 = b * tk_per_blk;
            for (int tk = tk0; tk < tk0 + tk_per_blk; tk++) {
                const uint32_t * row_streams = streams + (size_t)tk * (size_t)nt_n * (size_t)c->W;
                for (int tn = 0; tn < nt_n; tn++) {
                    if (ggml_fitq2_decode_ring_u8(c, row_streams + (size_t)tn * (size_t)c->W, 256, tile) != 0) {
                        rc = -1;
                        break;
                    }
                    for (int ti = 0; ti < m; ti++) {
                        fitq2_tile16_dot_acc(tile, a_q + (size_t)ti * (size_t)k + (size_t)(tk * 16), acc_blk + (size_t)ti * (size_t)n + (size_t)(tn * 16), xor_s8);
                    }
                }
            }
            if (rc == 0) {
                for (int ti = 0; ti < m; ti++) {
                    double sc = (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b];
                    const int32_t * ab = acc_blk + (size_t)ti * (size_t)n;
                    double * wa = w_acc + (size_t)ti * (size_t)n;
                    for (int r = 0; r < n; r++) { wa[r] += sc * (double)ab[r]; }
                }
            }
        }
        if (rc == 0) {
            rc = fitq2_finalize_output(w_acc, s_row, (double)unit, eff_centre, a_scale, a_bsum, m, n, nb, out_signs, rot_out, out_y);
        }
    }
    free(a_q); free(a_scale); free(a_bsum); free(acc_blk); free(w_acc);
    return rc;
}

int ggml_fitq2_mul_mat_plain8_a8(const uint8_t * q_u8, const float * s_row, const uint32_t * sign_in, const uint32_t * out_signs, int rot_in, int rot_out, int a8_block_size, const float * x, int m, int n, int k, float * out_y) {
    if (!q_u8 || !s_row || !x || !out_y || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
        return -1;
    }
    if (!fitq2_is_pow2(rot_in) || (k % rot_in) != 0 || !fitq2_is_pow2(rot_out) || (n % rot_out) != 0) {
        return -1;
    }
    if ((rot_in > 1 && !sign_in) || (rot_out > 1 && !out_signs)) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, a8_block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    int nb = k / bsz;
    int8_t  * a_q     = (int8_t *)malloc((size_t)m * (size_t)k);
    float   * a_scale = (float *)malloc((size_t)m * (size_t)nb * sizeof(float));
    int32_t * a_bsum  = (int32_t *)malloc((size_t)m * (size_t)nb * sizeof(int32_t));
    double  * w_acc   = (double *)calloc((size_t)m * (size_t)n, sizeof(double));
    if (!a_q || !a_scale || !a_bsum || !w_acc) {
        free(a_q); free(a_scale); free(a_bsum); free(w_acc);
        return -1;
    }
    int rc = fitq2_prepare_input_a8(x, m, k, sign_in, rot_in, bsz, a_q, a_scale, a_bsum);
    if (rc == 0) {
        for (int ti = 0; ti < m; ti++) {
            const int8_t * aq_row = a_q + (size_t)ti * (size_t)k;
            double * wa = w_acc + (size_t)ti * (size_t)n;
            for (int r = 0; r < n; r++) {
                const uint8_t * qr = q_u8 + (size_t)r * (size_t)k;
                double acc = 0.0;
                for (int b = 0; b < nb; b++) {
                    int32_t s = 0;
                    for (int j = 0; j < bsz; j += 16) {
                        s += fitq2_dot16_u8_s8_xor(qr + (size_t)b * (size_t)bsz + (size_t)j, aq_row + (size_t)b * (size_t)bsz + (size_t)j);
                    }
                    acc += (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b] * (double)s;
                }
                wa[r] = acc;
            }
        }
        rc = fitq2_finalize_output(w_acc, s_row, 1.0, 0.0, a_scale, a_bsum, m, n, nb, out_signs, rot_out, out_y);
    }
    free(a_q); free(a_scale); free(a_bsum); free(w_acc);
    return rc;
}

static inline uint32_t fitq2_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void fitq2_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4 * i + 0] << 24) | ((uint32_t)blk[4 * i + 1] << 16) |
               ((uint32_t)blk[4 * i + 2] <<  8) |  (uint32_t)blk[4 * i + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = fitq2_rotr32(w[i - 15], 7u) ^ fitq2_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = fitq2_rotr32(w[i -  2], 17u) ^ fitq2_rotr32(w[i -  2], 19u) ^ (w[i -  2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = fitq2_rotr32(e, 6u) ^ fitq2_rotr32(e, 11u) ^ fitq2_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = fitq2_rotr32(a, 2u) ^ fitq2_rotr32(a, 13u) ^ fitq2_rotr32(a, 22u);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

void ggml_fitq2_sha256(const void * data, size_t len, uint8_t out32[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint8_t * p = (const uint8_t *)data;
    size_t off = 0;
    while (len - off >= 64u) {
        fitq2_sha256_block(st, p + off);
        off += 64u;
    }
    uint8_t tail[64];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem > 0 && p) { memcpy(tail, p + off, rem); }
    tail[rem] = 0x80u;
    if (rem >= 56u) {
        fitq2_sha256_block(st, tail);
        memset(tail, 0, sizeof(tail));
    }
    uint64_t bits = (uint64_t)len * 8ull;
    for (int i = 0; i < 8; i++) { tail[56 + i] = (uint8_t)(bits >> (56 - 8 * i)); }
    fitq2_sha256_block(st, tail);
    for (int i = 0; i < 8; i++) {
        out32[4 * i + 0] = (uint8_t)(st[i] >> 24);
        out32[4 * i + 1] = (uint8_t)(st[i] >> 16);
        out32[4 * i + 2] = (uint8_t)(st[i] >>  8);
        out32[4 * i + 3] = (uint8_t)(st[i]);
    }
}

void ggml_fitq2_sha256_hex(const void * data, size_t len, char out65[65]) {
    static const char HEX[16] = "0123456789abcdef";
    uint8_t d[32];
    ggml_fitq2_sha256(data, len, d);
    for (int i = 0; i < 32; i++) {
        out65[2 * i + 0] = HEX[d[i] >> 4];
        out65[2 * i + 1] = HEX[d[i] & 0x0Fu];
    }
    out65[64] = '\0';
}

void ggml_fitq2_unit_to_be_hex(float unit, char out9[9]) {
    static const char HEX[16] = "0123456789abcdef";
    uint32_t u = 0u;
    memcpy(&u, &unit, 4);
    for (int i = 0; i < 8; i++) {
        out9[i] = HEX[(u >> (28 - 4 * i)) & 0x0Fu];
    }
    out9[8] = '\0';
}

bool ggml_fitq2_check_safetensors_alignment(uint64_t header_len, uint64_t file_size, uint64_t data_offset, uint64_t data_len, bool require_256) {
    if (header_len == 0ull || header_len > UINT64_MAX - 8ull) {
        return false;
    }
    uint64_t base_off = 8ull + header_len;
    if (base_off > file_size || (base_off % 256ull) != 0ull || (file_size % 16384ull) != 0ull) {
        return false;
    }
    uint64_t avail = file_size - base_off;
    if (data_offset > avail || data_len > avail - data_offset) {
        return false;
    }
    if ((require_256 || data_len >= 256ull) && (data_offset % 256ull) != 0ull) {
        return false;
    }
    return true;
}
