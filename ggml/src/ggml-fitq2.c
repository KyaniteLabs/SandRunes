#include "ggml-fitq2.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* This translation unit is compiled into ggml-base with baseline ISA flags, so on x86-64 the
 * AVX2 hot paths (ring decode, tile dot products) are reached through function-level
 * target("avx2") + __builtin_cpu_supports runtime dispatch (GCC/Clang). MSVC has no
 * function-level targeting and keeps compile-time gating via a TU-wide /arch:AVX2. */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__AVX2__)
#define FITQ2_AVX2_TU 1
#elif defined(__GNUC__) || defined(__clang__)
#define FITQ2_AVX2_RT 1
#endif
#endif

#if defined(FITQ2_AVX2_RT) && (defined(__GNUC__) || defined(__clang__))
#define FITQ2_TARGET_AVX2 __attribute__((target("avx2")))
#else
#define FITQ2_TARGET_AVX2
#endif
#if defined(FITQ2_AVX2_TU) || defined(FITQ2_AVX2_RT)
#define FITQ2_AVX2_ANY 1
#endif

#if defined(_MSC_VER)
#define FITQ2_TLS __declspec(thread)
#define FITQ2_ALIGN64 __declspec(align(64))
#else
#define FITQ2_TLS _Thread_local
#define FITQ2_ALIGN64 _Alignas(64)
#endif

static FITQ2_TLS uint8_t * g_fitq2_tls_raw = NULL;
static FITQ2_TLS size_t    g_fitq2_tls_cap = 0;

static inline size_t fitq2_align_up(size_t x, size_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

static uint8_t * fitq2_tls_scratch(size_t need) {
    if (need > g_fitq2_tls_cap) {
        size_t new_cap = g_fitq2_tls_cap ? g_fitq2_tls_cap : 65536u;
        while (new_cap < need) {
            if (new_cap > (SIZE_MAX >> 1)) {
                new_cap = need;
                break;
            }
            new_cap <<= 1;
        }
        if (new_cap > SIZE_MAX - 64u) {
            return NULL;
        }
        uint8_t * p = (uint8_t *)realloc(g_fitq2_tls_raw, new_cap + 64u);
        if (!p) {
            return NULL;
        }
        g_fitq2_tls_raw = p;
        g_fitq2_tls_cap = new_cap;
    }
    uintptr_t aligned = ((uintptr_t)g_fitq2_tls_raw + 63u) & ~(uintptr_t)63u;
    return (uint8_t *)aligned;
}

static inline uint32_t fitq2_bswap32_le(uint32_t v) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#else
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) <<  8) |
           ((v & 0x00FF0000u) >>  8) |
           ((v & 0xFF000000u) >> 24);
#endif
#else
    return v;
#endif
}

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

static inline uint32_t fitq2_extract_state_padded(const uint32_t * w_pad, int B, int L, int kS_c, int t) {
    int s0 = (t + 1) * kS_c - L;
    if (s0 < 0) { s0 += B; }
    int j   = s0 >> 5;
    int off = s0 & 31;
    uint64_t comb = ((uint64_t)w_pad[j] << 32) | (uint64_t)w_pad[j + 1];
    uint64_t mask = (L == 32) ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
    return (uint32_t)((comb >> (64 - off - L)) & mask);
}

static inline uint32_t fitq2_extract_state_byte32(const uint8_t * wb, int t) {
    uint32_t raw;
    memcpy(&raw, wb + t, 4);
    return fitq2_bswap32_le(raw);
}

static inline uint32_t fitq2_extract_state_slow(const uint32_t * w, int B, int L, int kS_c, int t) {
    int end_bit = (t + 1) * kS_c;
    uint32_t st = 0u;
    for (int i = 0; i < L; i++) {
        int pos = (end_bit - L + i) % B;
        if (pos < 0) { pos += B; }
        st = (st << 1) | ((w[pos >> 5] >> (31 - (pos & 31))) & 1u);
    }
    return st;
}

static inline int fitq2_decode_ring_mode(
        const struct ggml_fitq2_code * c,
        const uint32_t * w,
        const uint32_t * w_pad,
        const uint8_t * wb,
        const uint32_t fw[64],
        int ns, int B, int mode, uint8_t * out_q) {
    int fam = c->family;
    int V   = c->V;
    int L   = c->L;
    int kSc = c->kS_c;
    uint32_t sc = (uint32_t)c->sc;
    uint32_t dl = (uint32_t)c->delta;

#define FITQ2_NEXT_ST(t_idx) \
    (mode == 0 ? fitq2_extract_state_byte32(wb, (t_idx)) : \
     mode == 1 ? fitq2_extract_state_padded(w_pad, B, L, kSc, (t_idx)) : \
                 fitq2_extract_state_slow(w, B, L, kSc, (t_idx)))

    if (fam == GGML_FITQ2_FAM_V16_LIN) {
        for (int t = 0; t < ns; t++) {
            uint32_t A = FITQ2_NEXT_ST(t) * FITQ2_K0[t & 3];
            uint8_t * dst = out_q + t * 16;
            fitq2_store_u32_le(dst +  0, (A >> 0) & 0x03030303u);
            fitq2_store_u32_le(dst +  4, (A >> 2) & 0x03030303u);
            fitq2_store_u32_le(dst +  8, (A >> 4) & 0x03030303u);
            fitq2_store_u32_le(dst + 12, (A >> 6) & 0x03030303u);
        }
    } else if (fam == GGML_FITQ2_FAM_V16_TERN) {
        for (int t = 0; t < ns; t++) {
            uint32_t A = FITQ2_NEXT_ST(t) * FITQ2_K0[t & 3];
            uint32_t S = A - ((A >> 1) & 0x55555555u);
            uint8_t * dst = out_q + t * 16;
            fitq2_store_u32_le(dst +  0, (S >> 0) & 0x03030303u);
            fitq2_store_u32_le(dst +  4, (S >> 2) & 0x03030303u);
            fitq2_store_u32_le(dst +  8, (S >> 4) & 0x03030303u);
            fitq2_store_u32_le(dst + 12, (S >> 6) & 0x03030303u);
        }
    } else if (fam == GGML_FITQ2_FAM_U4_V8) {
        for (int t = 0; t < ns; t++) {
            uint32_t A = FITQ2_NEXT_ST(t) * FITQ2_K0[t & 3];
            uint8_t * dst = out_q + t * 8;
            fitq2_store_u32_le(dst + 0, A & 0x0F0F0F0Fu);
            fitq2_store_u32_le(dst + 4, (A >> 4) & 0x0F0F0F0Fu);
        }
    } else if (fam == GGML_FITQ2_FAM_Q2) {
        if (V == 8) {
            for (int t = 0; t < ns; t++) {
                uint32_t st = FITQ2_NEXT_ST(t);
                uint32_t A  = st * FITQ2_K0[t & 3];
                uint32_t Bw = st * FITQ2_K1[t & 3];
                uint8_t * dst = out_q + t * 8;
                fitq2_store_u32_le(dst + 0, A  - 15u * ((A  >> 4) & 0x0F0F0F0Fu));
                fitq2_store_u32_le(dst + 4, Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            }
        } else if (c->f_bits > 0) {
            for (int t = 0; t < ns; t++) {
                uint32_t A  = FITQ2_NEXT_ST(t) * FITQ2_K0[t & 3];
                uint32_t cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                fitq2_store_u32_le(out_q + t * 4, sc * cw + dl * fw[t]);
            }
        } else {
            for (int t = 0; t < ns; t++) {
                uint32_t A  = FITQ2_NEXT_ST(t) * FITQ2_K0[t & 3];
                fitq2_store_u32_le(out_q + t * 4, A - 15u * ((A >> 4) & 0x0F0F0F0Fu));
            }
        }
    } else if (fam == GGML_FITQ2_FAM_Q3) {
        if (c->f_bits > 0) {
            for (int t = 0; t < ns; t++) {
                uint32_t st = FITQ2_NEXT_ST(t);
                uint32_t A  = st * FITQ2_K0[t & 3];
                uint32_t Bw = st * FITQ2_K1[t & 3];
                uint32_t cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                fitq2_store_u32_le(out_q + t * 4, sc * cw + dl * fw[t]);
            }
        } else {
            for (int t = 0; t < ns; t++) {
                uint32_t st = FITQ2_NEXT_ST(t);
                uint32_t A  = st * FITQ2_K0[t & 3];
                uint32_t Bw = st * FITQ2_K1[t & 3];
                fitq2_store_u32_le(out_q + t * 4, (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu));
            }
        }
    } else if (fam == GGML_FITQ2_FAM_Q4) {
        if (c->f_bits > 0) {
            for (int t = 0; t < ns; t++) {
                uint32_t st = FITQ2_NEXT_ST(t);
                uint32_t A  = st * FITQ2_K0[t & 3];
                uint32_t Bw = st * FITQ2_K1[t & 3];
                uint32_t cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
                fitq2_store_u32_le(out_q + t * 4, sc * cw + dl * fw[t]);
            }
        } else {
            for (int t = 0; t < ns; t++) {
                uint32_t st = FITQ2_NEXT_ST(t);
                uint32_t A  = st * FITQ2_K0[t & 3];
                uint32_t Bw = st * FITQ2_K1[t & 3];
                fitq2_store_u32_le(out_q + t * 4, (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu)));
            }
        }
    } else {
        return -1;
    }
#undef FITQ2_NEXT_ST
    return 0;
}

/* ---- Vectorized mode-0 (L == 32 && kS_c == 8) ring decode ----
 * st[t] is a big-endian 32-bit window over wb[t .. t+3], so 8 consecutive sliding states come
 * from one overlapping 128-bit lane pair + pshufb (AVX2) or one vqtbl1q per 4 states (NEON).
 * The per-byte nibble sum A - 15*((A >> 4) & 0x0F0F0F0F) collapses to
 * (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F): 16*hi + lo - 15*hi == hi + lo <= 30, so no
 * cross-byte carry/borrow occurs in either direction (verified exhaustively over all 2^32).
 * Every mode-0 code's sc*cw + dl*fw is byte-carry-free too (max 240 for fq6), so the
 * full-width mullo_epi32 is bit-identical to the scalar decode. */
#if defined(FITQ2_AVX2_ANY)
static FITQ2_TARGET_AVX2 void fitq2_build_wb_avx2(const uint32_t * w, int wc, int ns, uint8_t * wb) {
    const __m256i bs256 = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                                           3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m128i bs128 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    int j = 0;
    for (; j + 8 <= wc; j += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(w + j));
        _mm256_storeu_si256((__m256i *)(wb + 3 + 4 * j), _mm256_shuffle_epi8(v, bs256));
    }
    for (; j + 4 <= wc; j += 4) {
        __m128i v = _mm_loadu_si128((const __m128i *)(w + j));
        _mm_storeu_si128((__m128i *)(wb + 3 + 4 * j), _mm_shuffle_epi8(v, bs128));
    }
    for (; j < wc; j++) {
        uint32_t be = fitq2_bswap32_le(w[j]);
        memcpy(wb + 3 + 4 * j, &be, 4);
    }
    wb[0] = wb[ns];
    wb[1] = wb[ns + 1];
    wb[2] = wb[ns + 2];
}

static FITQ2_TARGET_AVX2 void fitq2_unpack_fine8_avx2(const uint32_t * pw, int f_bits, int ns, uint32_t fw[64]) {
    /* ns is a multiple of 8 here: 8 fine words per iteration. */
    if (f_bits == 1) {
        const __m256i sh = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i mk = _mm256_set1_epi32((int)0x01010101u);
        for (int t = 0; t < ns; t += 8) {
            const __m256i fwv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)pw[t >> 3]), sh), mk);
            _mm256_storeu_si256((__m256i *)(fw + t), fwv);
        }
    } else if (f_bits == 2) {
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        const __m256i mk = _mm256_set1_epi32((int)0x03030303u);
        for (int t = 0; t < ns; t += 8) {
            /* [u0 x4 | u1 x4] via two broadcasts + lane permute (avoids a stack round-trip). */
            const __m256i b0 = _mm256_broadcastd_epi32(_mm_cvtsi32_si128((int) pw[t >> 2]));
            const __m256i b1 = _mm256_broadcastd_epi32(_mm_cvtsi32_si128((int) pw[(t >> 2) + 1]));
            const __m256i u  = _mm256_permute2f128_si256(b0, b1, 0x20);
            _mm256_storeu_si256((__m256i *)(fw + t), _mm256_and_si256(_mm256_srlv_epi32(u, sh), mk));
        }
    } else if (f_bits == 3) {
        const __m256i idx  = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1);
        const __m256i idx2 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 2);
        const __m256i sh   = _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7);
        const __m256i mk   = _mm256_setr_epi32((int)0x07070707u, (int)0x07070707u, (int)0x07070707u, (int)0x07070707u,
                                               (int)0x07070707u, (int)0x07070707u, (int)0x03030303u, (int)0x01010101u);
        const __m256i mk2  = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, (int)0x04040404u, (int)0x06060606u);
        const __m256i sh2  = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5);
        for (int t = 0; t < ns; t += 8) {
            /* A group owns exactly 3 fine words (12 bytes); load exactly those (2 + 1 words) so the
             * last group never reads one word past the ring buffer. Lane 3 is never selected by idx. */
            const uint32_t * pg = pw + 3 * (t >> 3);
            __m128i p = _mm_loadl_epi64((const __m128i *)(pg));
            p = _mm_insert_epi32(p, (int) pg[2], 2);
            const __m256i u = _mm256_broadcastsi128_si256(p);
            /* s < 6: 3-bit field of u_{s/2}; s = 6: (u0>>6)&3 | (u1>>4)&4; s = 7: (u1>>7)&1 | (u2>>5)&6. */
            __m256i fwv = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u, idx), sh), mk);
            fwv = _mm256_or_si256(fwv, _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u, idx2), sh2), mk2));
            _mm256_storeu_si256((__m256i *)(fw + t), fwv);
        }
    } else {
        const __m128i mk = _mm_set1_epi32((int)0x0F0F0F0Fu);
        for (int t = 0; t < ns; t += 8) {
            const __m128i p  = _mm_loadu_si128((const __m128i *)(pw + (t >> 1)));
            const __m128i lo = _mm_and_si128(p, mk);
            const __m128i hi = _mm_and_si128(_mm_srli_epi32(p, 4), mk);
            _mm256_storeu_si256((__m256i *)(fw + t), _mm256_set_m128i(_mm_unpackhi_epi32(lo, hi), _mm_unpacklo_epi32(lo, hi)));
        }
    }
}

static FITQ2_TARGET_AVX2 int fitq2_decode_mode0_avx2(
        const struct ggml_fitq2_code * c,
        const uint32_t * w,
        const uint8_t * wb,
        int            ns,
        int            wc,
        uint32_t *     fw,
        uint8_t *      out_q) {
    const __m256i sh_st = _mm256_setr_epi8(3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3,
                                           3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3);
    const __m256i k0v = _mm256_setr_epi32((int)FITQ2_K0[0], (int)FITQ2_K0[1], (int)FITQ2_K0[2], (int)FITQ2_K0[3],
                                          (int)FITQ2_K0[0], (int)FITQ2_K0[1], (int)FITQ2_K0[2], (int)FITQ2_K0[3]);
    const __m256i k1v = _mm256_setr_epi32((int)FITQ2_K1[0], (int)FITQ2_K1[1], (int)FITQ2_K1[2], (int)FITQ2_K1[3],
                                          (int)FITQ2_K1[0], (int)FITQ2_K1[1], (int)FITQ2_K1[2], (int)FITQ2_K1[3]);
    const __m256i m0f = _mm256_set1_epi32((int)0x0F0F0F0Fu);
    const __m256i m03 = _mm256_set1_epi32((int)0x03030303u);
    const int fam = c->family;
    const int f_bits = c->f_bits;
    const __m256i scv = _mm256_set1_epi32(c->sc);
    const __m256i dlv = _mm256_set1_epi32(c->delta);

    if (f_bits > 0) {
        fitq2_unpack_fine8_avx2(w + wc, f_bits, ns, fw);
    }

    for (int t = 0; t < ns; t += 8) {
        const __m128i lo = _mm_loadu_si128((const __m128i *)(wb + t));
        const __m128i hi = _mm_loadu_si128((const __m128i *)(wb + t + 4));
        const __m256i st = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), sh_st);
        const __m256i A  = _mm256_mullo_epi32(st, k0v);
        if (fam == GGML_FITQ2_FAM_V16_LIN) {
            const __m256i q0 = _mm256_and_si256(A, m03);
            const __m256i q1 = _mm256_and_si256(_mm256_srli_epi32(A, 2), m03);
            const __m256i q2 = _mm256_and_si256(_mm256_srli_epi32(A, 4), m03);
            const __m256i q3 = _mm256_and_si256(_mm256_srli_epi32(A, 6), m03);
            const __m256i a01lo = _mm256_unpacklo_epi32(q0, q1);
            const __m256i a01hi = _mm256_unpackhi_epi32(q0, q1);
            const __m256i a23lo = _mm256_unpacklo_epi32(q2, q3);
            const __m256i a23hi = _mm256_unpackhi_epi32(q2, q3);
            /* Low lane holds step t+0..t+3, high lane step t+4..t+7. */
            const __m256i e = _mm256_unpacklo_epi64(a01lo, a23lo);
            const __m256i f = _mm256_unpackhi_epi64(a01lo, a23lo);
            const __m256i g = _mm256_unpacklo_epi64(a01hi, a23hi);
            const __m256i h = _mm256_unpackhi_epi64(a01hi, a23hi);
            uint8_t * o = out_q + (size_t)t * 16u;
            _mm256_storeu2_m128i((__m128i *)(o + 64), (__m128i *)(o +  0), e);
            _mm256_storeu2_m128i((__m128i *)(o + 80), (__m128i *)(o + 16), f);
            _mm256_storeu2_m128i((__m128i *)(o + 96), (__m128i *)(o + 32), g);
            _mm256_storeu2_m128i((__m128i *)(o + 112), (__m128i *)(o + 48), h);
        } else if (fam == GGML_FITQ2_FAM_U4_V8) {
            const __m256i q0  = _mm256_and_si256(A, m0f);
            const __m256i q1  = _mm256_and_si256(_mm256_srli_epi32(A, 4), m0f);
            const __m256i ilo = _mm256_unpacklo_epi32(q0, q1);
            const __m256i ihi = _mm256_unpackhi_epi32(q0, q1);
            uint8_t * o = out_q + (size_t)t * 8u;
            _mm256_storeu_si256((__m256i *)(o +  0), _mm256_permute2f128_si256(ilo, ihi, 0x20));
            _mm256_storeu_si256((__m256i *)(o + 32), _mm256_permute2f128_si256(ilo, ihi, 0x31));
        } else {
            __m256i cw = _mm256_add_epi32(_mm256_and_si256(A, m0f), _mm256_and_si256(_mm256_srli_epi32(A, 4), m0f));
            if (fam != GGML_FITQ2_FAM_Q2) {
                const __m256i Bw = _mm256_mullo_epi32(st, k1v);
                __m256i bpart = _mm256_and_si256(Bw, m0f);
                if (fam == GGML_FITQ2_FAM_Q4) {
                    bpart = _mm256_add_epi32(bpart, _mm256_and_si256(_mm256_srli_epi32(Bw, 4), m0f));
                }
                cw = _mm256_add_epi32(cw, bpart);
            }
            if (f_bits > 0) {
                const __m256i fwv = _mm256_loadu_si256((const __m256i *)(fw + t));
                cw = _mm256_add_epi32(_mm256_mullo_epi32(cw, scv), _mm256_mullo_epi32(fwv, dlv));
            }
            _mm256_storeu_si256((__m256i *)(out_q + (size_t)t * 4u), cw);
        }
    }
    return 0;
}

static bool fitq2_mode0_simd_ok(const struct ggml_fitq2_code * c, int ns) {
    if ((ns & 7) != 0) {
        return false;
    }
    const int fam = c->family;
    return fam == GGML_FITQ2_FAM_Q2 || fam == GGML_FITQ2_FAM_Q3 || fam == GGML_FITQ2_FAM_Q4 ||
           fam == GGML_FITQ2_FAM_U4_V8 || fam == GGML_FITQ2_FAM_V16_LIN;
}
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
static void fitq2_build_wb_neon(const uint32_t * w, int wc, int ns, uint8_t * wb) {
    int j = 0;
    for (; j + 4 <= wc; j += 4) {
        vst1q_u8(wb + 3 + 4 * j, vrev32q_u8(vreinterpretq_u8_u32(vld1q_u32(w + j))));
    }
    for (; j < wc; j++) {
        uint32_t be = fitq2_bswap32_le(w[j]);
        memcpy(wb + 3 + 4 * j, &be, 4);
    }
    wb[0] = wb[ns];
    wb[1] = wb[ns + 1];
    wb[2] = wb[ns + 2];
}

static void fitq2_unpack_fine8_neon(const uint32_t * pw, int f_bits, int ns, uint32_t fw[64]) {
    /* ns is a multiple of 8 here: 2 x 4 fine words per iteration. */
    if (f_bits == 1) {
        const uint32x4_t mk  = vdupq_n_u32(0x01010101u);
        const int32x4_t   sh0 = (int32x4_t) { 0, -1, -2, -3 };
        const int32x4_t   sh1 = (int32x4_t) { -4, -5, -6, -7 };
        for (int t = 0; t < ns; t += 8) {
            const uint32x4_t bu = vdupq_n_u32(pw[t >> 3]);
            vst1q_u32(fw + t,     vandq_u32(vshlq_u32(bu, sh0), mk));
            vst1q_u32(fw + t + 4, vandq_u32(vshlq_u32(bu, sh1), mk));
        }
    } else if (f_bits == 2) {
        const uint32x4_t mk  = vdupq_n_u32(0x03030303u);
        const int32x4_t   sh = (int32x4_t) { 0, -2, -4, -6 };
        for (int t = 0; t < ns; t += 8) {
            vst1q_u32(fw + t,     vandq_u32(vshlq_u32(vdupq_n_u32(pw[t >> 2]), sh), mk));
            vst1q_u32(fw + t + 4, vandq_u32(vshlq_u32(vdupq_n_u32(pw[(t >> 2) + 1]), sh), mk));
        }
    } else if (f_bits == 3) {
        const uint32x4_t mk  = vdupq_n_u32(0x07070707u);
        const uint32x4_t mk1 = (uint32x4_t) { 0x07070707u, 0x07070707u, 0x03030303u, 0x01010101u };
        const uint32x4_t mk2 = (uint32x4_t) { 0u, 0u, 0x04040404u, 0x06060606u };
        const int32x4_t   sh0 = (int32x4_t) { 0, -3, 0, -3 };
        const int32x4_t   sh1 = (int32x4_t) { 0, -3, -6, -7 };
        const int32x4_t   sh2 = (int32x4_t) { 0, 0, -4, -5 };
        for (int t = 0; t < ns; t += 8) {
            const uint32_t u0 = pw[3 * (t >> 3) + 0], u1 = pw[3 * (t >> 3) + 1], u2 = pw[3 * (t >> 3) + 2];
            const uint32x4_t b0 = (uint32x4_t) { u0, u0, u1, u1 };
            const uint32x4_t b1 = (uint32x4_t) { u2, u2, u0, u1 };
            const uint32x4_t b2 = (uint32x4_t) { 0u, 0u, u1, u2 };
            vst1q_u32(fw + t,     vandq_u32(vshlq_u32(b0, sh0), mk));
            vst1q_u32(fw + t + 4, vorrq_u32(vandq_u32(vshlq_u32(b1, sh1), mk1), vandq_u32(vshlq_u32(b2, sh2), mk2)));
        }
    } else {
        const uint32x4_t m = vdupq_n_u32(0x0F0F0F0Fu);
        for (int t = 0; t < ns; t += 8) {
            const uint32x4_t   p  = (uint32x4_t) { pw[t >> 1], pw[(t >> 1) + 1], pw[(t >> 1) + 2], pw[(t >> 1) + 3] };
            const uint32x4_t   lo = vandq_u32(p, m);
            const uint32x4_t   hi = vandq_u32(vshrq_n_u32(p, 4), m);
            const uint32x4x2_t z  = vzipq_u32(lo, hi);
            vst1q_u32(fw + t,     z.val[0]);
            vst1q_u32(fw + t + 4, z.val[1]);
        }
    }
}

static int fitq2_decode_mode0_neon(
        const struct ggml_fitq2_code * c,
        const uint32_t * w,
        const uint8_t * wb,
        int            ns,
        int            wc,
        uint32_t *     fw,
        uint8_t *      out_q) {
    const uint8x16_t sh_st = { 3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3 };
    const uint32x4_t k0v = { FITQ2_K0[0], FITQ2_K0[1], FITQ2_K0[2], FITQ2_K0[3] };
    const uint32x4_t k1v = { FITQ2_K1[0], FITQ2_K1[1], FITQ2_K1[2], FITQ2_K1[3] };
    const uint32x4_t m0f = vdupq_n_u32(0x0F0F0F0Fu);
    const uint32x4_t m03 = vdupq_n_u32(0x03030303u);
    const int fam = c->family;
    const int f_bits = c->f_bits;
    const uint32x4_t scv = vdupq_n_u32((uint32_t) c->sc);
    const uint32x4_t dlv = vdupq_n_u32((uint32_t) c->delta);

    if (f_bits > 0) {
        fitq2_unpack_fine8_neon(w + wc, f_bits, ns, fw);
    }

    for (int t = 0; t < ns; t += 8) {
        for (int half = 0; half < 2; half++) {
            const int t4 = t + 4 * half;
            const uint32x4_t st = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(wb + t4), sh_st));
            const uint32x4_t A  = vmulq_u32(st, k0v);
            if (fam == GGML_FITQ2_FAM_V16_LIN) {
                const uint32x4_t q0 = vandq_u32(A, m03);
                const uint32x4_t q1 = vandq_u32(vshrq_n_u32(A, 2), m03);
                const uint32x4_t q2 = vandq_u32(vshrq_n_u32(A, 4), m03);
                const uint32x4_t q3 = vandq_u32(vshrq_n_u32(A, 6), m03);
                const uint64x2_t t0 = vreinterpretq_u64_u32(vzip1q_u32(q0, q1));   /* q0_0 q1_0 q0_1 q1_1 */
                const uint64x2_t t1 = vreinterpretq_u64_u32(vzip2q_u32(q0, q1));   /* q0_2 q1_2 q0_3 q1_3 */
                const uint64x2_t t2 = vreinterpretq_u64_u32(vzip1q_u32(q2, q3));   /* q2_0 q3_0 q2_1 q3_1 */
                const uint64x2_t t3 = vreinterpretq_u64_u32(vzip2q_u32(q2, q3));   /* q2_2 q3_2 q2_3 q3_3 */
                uint64_t * o = (uint64_t *)(out_q + (size_t)t4 * 16u);
                vst1q_u64(o + 0, vzip1q_u64(t0, t2));   /* q0_0 q1_0 q2_0 q3_0 */
                vst1q_u64(o + 2, vzip2q_u64(t0, t2));   /* q0_1 q1_1 q2_1 q3_1 */
                vst1q_u64(o + 4, vzip1q_u64(t1, t3));   /* q0_2 q1_2 q2_2 q3_2 */
                vst1q_u64(o + 6, vzip2q_u64(t1, t3));   /* q0_3 q1_3 q2_3 q3_3 */
            } else if (fam == GGML_FITQ2_FAM_U4_V8) {
                const uint32x4_t q0 = vandq_u32(A, m0f);
                const uint32x4_t q1 = vandq_u32(vshrq_n_u32(A, 4), m0f);
                const uint32x4x2_t z = vzipq_u32(q0, q1);
                uint32_t * o = (uint32_t *)(out_q + (size_t)t4 * 8u);
                vst1q_u32(o + 0, z.val[0]);
                vst1q_u32(o + 4, z.val[1]);
            } else {
                uint32x4_t cw = vaddq_u32(vandq_u32(A, m0f), vandq_u32(vshrq_n_u32(A, 4), m0f));
                if (fam != GGML_FITQ2_FAM_Q2) {
                    const uint32x4_t Bw = vmulq_u32(st, k1v);
                    uint32x4_t bpart = vandq_u32(Bw, m0f);
                    if (fam == GGML_FITQ2_FAM_Q4) {
                        bpart = vaddq_u32(bpart, vandq_u32(vshrq_n_u32(Bw, 4), m0f));
                    }
                    cw = vaddq_u32(cw, bpart);
                }
                if (f_bits > 0) {
                    const uint32x4_t fwv = vld1q_u32(fw + t4);
                    cw = vaddq_u32(vmulq_u32(cw, scv), vmulq_u32(fwv, dlv));
                }
                vst1q_u32((uint32_t *)(out_q + (size_t)t4 * 4u), cw);
            }
        }
    }
    return 0;
}

static bool fitq2_mode0_simd_ok(const struct ggml_fitq2_code * c, int ns) {
    if ((ns & 7) != 0) {
        return false;
    }
    const int fam = c->family;
    return fam == GGML_FITQ2_FAM_Q2 || fam == GGML_FITQ2_FAM_Q3 || fam == GGML_FITQ2_FAM_Q4 ||
           fam == GGML_FITQ2_FAM_U4_V8 || fam == GGML_FITQ2_FAM_V16_LIN;
}
#endif

#if defined(FITQ2_AVX2_RT)
static bool fitq2_cpu_avx2(void) {
    return __builtin_cpu_supports("avx2");
}
#elif defined(FITQ2_AVX2_TU)
static bool fitq2_cpu_avx2(void) {
    return true;
}
#endif

#if defined(FITQ2_AVX2_ANY)
#define FITQ2_MODE0_SIMD_OK(c, ns) (fitq2_mode0_simd_ok(c, ns) && fitq2_cpu_avx2())
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
#define FITQ2_MODE0_SIMD_OK(c, ns) fitq2_mode0_simd_ok(c, ns)
#endif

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
    bool fast_bb = (B == 32 * wc) && (wc <= 32);

#ifdef FITQ2_MODE0_SIMD_OK
    if (fast_bb && c->L == 32 && c->kS_c == 8 && FITQ2_MODE0_SIMD_OK(c, ns)) {
        uint8_t wb[131];
        uint32_t fw[64];
        /* The overlapping lane reads for t = ns - 8 reach wb[ns + 11]; zero the slack. */
        memset(wb + ns + 3, 0, 16);
#if defined(FITQ2_AVX2_ANY)
        fitq2_build_wb_avx2(w, wc, ns, wb);
        return fitq2_decode_mode0_avx2(c, w, wb, ns, wc, fw, out_q);
#else
        fitq2_build_wb_neon(w, wc, ns, wb);
        return fitq2_decode_mode0_neon(c, w, wb, ns, wc, fw, out_q);
#endif
    }
#endif

    uint32_t fw[64];
    if (c->f_bits > 0) {
        fitq2_unpack_fine(w + wc, ns, c->f_bits, fw);
    }

    if (fast_bb) {
        if (c->L == 32 && c->kS_c == 8) {
            uint8_t wb[131];
            for (int j = 0; j < wc; j++) {
                uint32_t be = fitq2_bswap32_le(w[j]);
                memcpy(wb + 3 + 4 * j, &be, 4);
            }
            wb[0] = wb[ns];
            wb[1] = wb[ns + 1];
            wb[2] = wb[ns + 2];
            return fitq2_decode_ring_mode(c, w, NULL, wb, fw, ns, B, 0, out_q);
        }
        uint32_t w_pad[33];
        memcpy(w_pad, w, (size_t)wc * sizeof(uint32_t));
        w_pad[wc] = w[0];
        return fitq2_decode_ring_mode(c, w, w_pad, NULL, fw, ns, B, 1, out_q);
    }
    return fitq2_decode_ring_mode(c, w, NULL, NULL, fw, ns, B, 2, out_q);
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
            {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (int i = 0; i < 256; i++) {
                    float w0 = ((float)qbuf[i] - c->centre) * unit;
                    pd[i] = w0 * sr;
                }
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
            {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (int i = 0; i < rem; i++) {
                    float w0 = ((float)qbuf[i] - c->centre) * unit;
                    pd[i] = w0 * sr;
                }
            }
        }
    }
    return 0;
}

int ggml_fitq2_apply_signs_f32(float * x, int n, const uint32_t * sign_bits) {
    if (!x || !sign_bits || n <= 0) {
        return -1;
    }
    int i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const uint32x4_t bmask = { 1u, 2u, 4u, 8u };
    const uint32x4_t sbit  = vdupq_n_u32(0x80000000u);
    for (; i + 32 <= n; i += 32) {
        uint32_t bits = sign_bits[i >> 5];
        for (int j = 0; j < 32; j += 4) {
            uint32x4_t m = vandq_u32(vtstq_u32(vdupq_n_u32(bits >> j), bmask), sbit);
            uint32x4_t v = vld1q_u32((const uint32_t *)(x + i + j));
            vst1q_u32((uint32_t *)(x + i + j), veorq_u32(v, m));
        }
    }
#elif defined(__AVX2__)
    const __m256i sh0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i sh1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
    const __m256i sh2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10,  9,  8);
    const __m256i sh3 = _mm256_setr_epi32( 7,  6,  5,  4,  3,  2,  1,  0);
    const __m256i sbit = _mm256_set1_epi32((int)0x80000000u);
    for (; i + 32 <= n; i += 32) {
        __m256i vb = _mm256_set1_epi32((int)sign_bits[i >> 5]);
        __m256 m0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vb, sh0), sbit));
        __m256 m1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vb, sh1), sbit));
        __m256 m2 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vb, sh2), sbit));
        __m256 m3 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vb, sh3), sbit));
        _mm256_storeu_ps(x + i +  0, _mm256_xor_ps(_mm256_loadu_ps(x + i +  0), m0));
        _mm256_storeu_ps(x + i +  8, _mm256_xor_ps(_mm256_loadu_ps(x + i +  8), m1));
        _mm256_storeu_ps(x + i + 16, _mm256_xor_ps(_mm256_loadu_ps(x + i + 16), m2));
        _mm256_storeu_ps(x + i + 24, _mm256_xor_ps(_mm256_loadu_ps(x + i + 24), m3));
    }
#endif
    for (; i < n; i++) {
        uint32_t m = ((sign_bits[i >> 5] >> (i & 31)) & 1u) << 31;
        uint32_t u;
        memcpy(&u, &x[i], 4);
        u ^= m;
        memcpy(&x[i], &u, 4);
    }
    return 0;
}

int ggml_fitq2_apply_signs_f64(double * x, int n, const uint32_t * sign_bits) {
    if (!x || !sign_bits || n <= 0) {
        return -1;
    }
    int i = 0;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
    const uint64x2_t bmask = { 1ull, 2ull };
    const uint64x2_t sbit  = vdupq_n_u64(0x8000000000000000ull);
    for (; i + 32 <= n; i += 32) {
        uint32_t bits = sign_bits[i >> 5];
        for (int j = 0; j < 32; j += 2) {
            uint64x2_t m = vandq_u64(vtstq_u64(vdupq_n_u64((uint64_t)(bits >> j)), bmask), sbit);
            uint64x2_t v = vld1q_u64((const uint64_t *)(x + i + j));
            vst1q_u64((uint64_t *)(x + i + j), veorq_u64(v, m));
        }
    }
#elif defined(__AVX2__)
    const __m256i sh_base = _mm256_setr_epi64x(63, 62, 61, 60);
    const __m256i sbit    = _mm256_set1_epi64x((long long)0x8000000000000000ull);
    for (; i + 32 <= n; i += 32) {
        uint32_t bits = sign_bits[i >> 5];
        for (int j = 0; j < 32; j += 4) {
            __m256i vb = _mm256_set1_epi64x((long long)(uint64_t)(bits >> j));
            __m256d m  = _mm256_castsi256_pd(_mm256_and_si256(_mm256_sllv_epi64(vb, sh_base), sbit));
            _mm256_storeu_pd(x + i + j, _mm256_xor_pd(_mm256_loadu_pd(x + i + j), m));
        }
    }
#endif
    for (; i < n; i++) {
        uint64_t m = ((uint64_t)((sign_bits[i >> 5] >> (i & 31)) & 1u)) << 63;
        uint64_t u;
        memcpy(&u, &x[i], 8);
        u ^= m;
        memcpy(&x[i], &u, 8);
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
        int h = 1;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        if (block >= 8) {
            /* Fused h=1, h=2, h=4 preserving exact IEEE-754 add/sub pairing. */
            for (int i = 0; i < block; i += 8) {
                float32x4_t r0 = vld1q_f32(p + i);
                float32x4_t r1 = vld1q_f32(p + i + 4);
                float32x4_t ev = vuzp1q_f32(r0, r1);
                float32x4_t od = vuzp2q_f32(r0, r1);
                float32x4_t a  = vaddq_f32(ev, od);
                float32x4_t b  = vsubq_f32(ev, od);
                float32x4_t t0 = vtrn1q_f32(a, b);
                float32x4_t t1 = vtrn2q_f32(a, b);
                float32x4_t yl = vaddq_f32(t0, t1);
                float32x4_t yh = vsubq_f32(t0, t1);
                float32x4_t q0 = vcombine_f32(vget_low_f32(yl), vget_low_f32(yh));
                float32x4_t q1 = vcombine_f32(vget_high_f32(yl), vget_high_f32(yh));
                vst1q_f32(p + i,     vaddq_f32(q0, q1));
                vst1q_f32(p + i + 4, vsubq_f32(q0, q1));
            }
            h = 8;
        }
        for (; h < block; h <<= 1) {
            for (int i = 0; i < block; i += (h << 1)) {
                for (int j = 0; j < h; j += 4) {
                    float32x4_t a = vld1q_f32(p + i + j);
                    float32x4_t b = vld1q_f32(p + i + j + h);
                    vst1q_f32(p + i + j,     vaddq_f32(a, b));
                    vst1q_f32(p + i + j + h, vsubq_f32(a, b));
                }
            }
        }
        if (block >= 4) {
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int i = 0; i < block; i += 4) {
                vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), vinv));
            }
            continue;
        }
#elif defined(__AVX2__)
        if (block >= 8) {
            /* Fused h=1, h=2, h=4 preserving exact IEEE-754 add/sub pairing. */
            for (int i = 0; i < block; i += 8) {
                __m256 r = _mm256_loadu_ps(p + i);
                __m256 ev = _mm256_shuffle_ps(r, r, _MM_SHUFFLE(2, 0, 2, 0));
                __m256 od = _mm256_shuffle_ps(r, r, _MM_SHUFFLE(3, 1, 3, 1));
                __m256 a  = _mm256_add_ps(ev, od);
                __m256 b  = _mm256_sub_ps(ev, od);
                __m256 t0 = _mm256_unpacklo_ps(a, b);
                __m256 s0 = _mm256_shuffle_ps(t0, t0, _MM_SHUFFLE(1, 0, 1, 0));
                __m256 s1 = _mm256_shuffle_ps(t0, t0, _MM_SHUFFLE(3, 2, 3, 2));
                __m256 y0 = _mm256_add_ps(s0, s1);
                __m256 y1 = _mm256_sub_ps(s0, s1);
                __m256 y  = _mm256_blend_ps(y0, y1, 0xCC);
                __m256 lo = _mm256_permute2f128_ps(y, y, 0x00);
                __m256 hi = _mm256_permute2f128_ps(y, y, 0x11);
                __m256 z  = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xF0);
                _mm256_storeu_ps(p + i, z);
            }
            h = 8;
        }
        for (; h < block; h <<= 1) {
            for (int i = 0; i < block; i += (h << 1)) {
                for (int j = 0; j < h; j += 8) {
                    __m256 a = _mm256_loadu_ps(p + i + j);
                    __m256 b = _mm256_loadu_ps(p + i + j + h);
                    _mm256_storeu_ps(p + i + j,     _mm256_add_ps(a, b));
                    _mm256_storeu_ps(p + i + j + h, _mm256_sub_ps(a, b));
                }
            }
        }
        if (block >= 8) {
            __m256 vinv = _mm256_set1_ps(inv);
            for (int i = 0; i < block; i += 8) {
                _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_loadu_ps(p + i), vinv));
            }
            continue;
        }
#endif
        for (; h < block; h <<= 1) {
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
        int h = 1;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
        if (block >= 4) {
            /* Fused h=1, h=2 preserving exact IEEE-754 add/sub pairing. */
            for (int i = 0; i < block; i += 4) {
                float64x2_t r0 = vld1q_f64(p + i);
                float64x2_t r1 = vld1q_f64(p + i + 2);
                float64x2_t ev = vuzp1q_f64(r0, r1);
                float64x2_t od = vuzp2q_f64(r0, r1);
                float64x2_t a  = vaddq_f64(ev, od);
                float64x2_t b  = vsubq_f64(ev, od);
                float64x2_t t0 = vtrn1q_f64(a, b);
                float64x2_t t1 = vtrn2q_f64(a, b);
                vst1q_f64(p + i,     vaddq_f64(t0, t1));
                vst1q_f64(p + i + 2, vsubq_f64(t0, t1));
            }
            h = 4;
        }
        for (; h < block; h <<= 1) {
            for (int i = 0; i < block; i += (h << 1)) {
                for (int j = 0; j < h; j += 2) {
                    float64x2_t a = vld1q_f64(p + i + j);
                    float64x2_t b = vld1q_f64(p + i + j + h);
                    vst1q_f64(p + i + j,     vaddq_f64(a, b));
                    vst1q_f64(p + i + j + h, vsubq_f64(a, b));
                }
            }
        }
        if (block >= 2) {
            float64x2_t vscale = vdupq_n_f64(scale);
            for (int i = 0; i < block; i += 2) {
                vst1q_f64(p + i, vdivq_f64(vld1q_f64(p + i), vscale));
            }
            continue;
        }
#elif defined(__AVX2__)
        if (block >= 4) {
            for (int i = 0; i < block; i += 4) {
                __m256d r  = _mm256_loadu_pd(p + i);
                __m256d ev = _mm256_unpacklo_pd(r, r);
                __m256d od = _mm256_unpackhi_pd(r, r);
                __m256d h1 = _mm256_blend_pd(_mm256_add_pd(ev, od), _mm256_sub_pd(ev, od), 0x0A);
                __m256d lo = _mm256_permute2f128_pd(h1, h1, 0x00);
                __m256d hi = _mm256_permute2f128_pd(h1, h1, 0x11);
                __m256d y  = _mm256_blend_pd(_mm256_add_pd(lo, hi), _mm256_sub_pd(lo, hi), 0x0C);
                _mm256_storeu_pd(p + i, y);
            }
            h = 4;
        }
        for (; h < block; h <<= 1) {
            for (int i = 0; i < block; i += (h << 1)) {
                for (int j = 0; j < h; j += 4) {
                    __m256d a = _mm256_loadu_pd(p + i + j);
                    __m256d b = _mm256_loadu_pd(p + i + j + h);
                    _mm256_storeu_pd(p + i + j,     _mm256_add_pd(a, b));
                    _mm256_storeu_pd(p + i + j + h, _mm256_sub_pd(a, b));
                }
            }
        }
        if (block >= 4) {
            __m256d vscale = _mm256_set1_pd(scale);
            for (int i = 0; i < block; i += 4) {
                _mm256_storeu_pd(p + i, _mm256_div_pd(_mm256_loadu_pd(p + i), vscale));
            }
            continue;
        }
#endif
        for (; h < block; h <<= 1) {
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

static int fitq2_quantize_a8_resolved(const float * x_rot, int m, int k, int bsz, int8_t * out_q, float * out_scale, int32_t * out_block_sum) {
    if (bsz <= 0 || (k % bsz) != 0) {
        return -1;
    }
    int nb = k / bsz;
    for (int ti = 0; ti < m; ti++) {
        const float * xr = x_rot + (size_t)ti * (size_t)k;
        int8_t * qr = out_q + (size_t)ti * (size_t)k;
        for (int b = 0; b < nb; b++) {
            const float * xb = xr + (size_t)b * (size_t)bsz;
            int8_t * qb = qr + (size_t)b * (size_t)bsz;
            float amax = 1e-8f;
            int i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            float32x4_t vamax = vdupq_n_f32(1e-8f);
            for (; i + 4 <= bsz; i += 4) {
                vamax = vmaxnmq_f32(vamax, vabsq_f32(vld1q_f32(xb + i)));
            }
            amax = vmaxnmvq_f32(vamax);
#elif defined(__AVX2__)
            __m256 vmax = _mm256_set1_ps(1e-8f);
            const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            for (; i + 8 <= bsz; i += 8) {
                __m256 vabs = _mm256_and_ps(_mm256_loadu_ps(xb + i), absmask);
                /* Put vmax second so x86 MAXPS ignores NaNs identically to scalar. */
                vmax = _mm256_max_ps(vabs, vmax);
            }
            __m128 v4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            v4 = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
            v4 = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
            amax = _mm_cvtss_f32(v4);
#endif
            for (; i < bsz; i++) {
                float av = fabsf(xb[i]);
                if (av > amax) { amax = av; }
            }
            if (amax < 1e-8f) { amax = 1e-8f; }
            float s_inv = 127.0f / amax;
            out_scale[(size_t)ti * (size_t)nb + (size_t)b] = amax / 127.0f;
            int32_t bsum = 0;
            i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const float32x4_t vsinv = vdupq_n_f32(s_inv);
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            const float32x4_t vminv = vdupq_n_f32(-127.0f);
            const float32x4_t vmaxv = vdupq_n_f32(127.0f);
            int32x4_t vbsum = vdupq_n_s32(0);
            for (; i + 8 <= bsz; i += 8) {
                float32x4_t v0 = vmulq_f32(vld1q_f32(xb + i), vsinv);
                float32x4_t v1 = vmulq_f32(vld1q_f32(xb + i + 4), vsinv);
                v0 = vbslq_f32(vceqq_f32(v0, v0), v0, vzero);
                v1 = vbslq_f32(vceqq_f32(v1, v1), v1, vzero);
                v0 = vmaxq_f32(vminv, vminq_f32(vmaxv, v0));
                v1 = vmaxq_f32(vminv, vminq_f32(vmaxv, v1));
                int32x4_t q0 = vcvtnq_s32_f32(v0);
                int32x4_t q1 = vcvtnq_s32_f32(v1);
                vbsum = vaddq_s32(vbsum, vaddq_s32(q0, q1));
                int16x8_t q16 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                vst1_s8(qb + i, vmovn_s16(q16));
            }
            bsum = vaddvq_s32(vbsum);
#elif defined(__AVX2__)
            const __m256 vsinv = _mm256_set1_ps(s_inv);
            const __m256 vminv = _mm256_set1_ps(-127.0f);
            const __m256 vmaxv = _mm256_set1_ps(127.0f);
            __m256i vbsum = _mm256_setzero_si256();
            for (; i + 8 <= bsz; i += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xb + i), vsinv);
                v = _mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q));
                v = _mm256_max_ps(vminv, _mm256_min_ps(vmaxv, v));
                v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256i qi = _mm256_cvtps_epi32(v);
                vbsum = _mm256_add_epi32(vbsum, qi);
                __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                __m128i p8  = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64((__m128i *)(qb + i), p8);
            }
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vbsum), _mm256_extracti128_si256(vbsum, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
            bsum = _mm_cvtsi128_si32(s4);
#endif
            for (; i < bsz; i++) {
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

int ggml_fitq2_quantize_a8_block(const float * x_rot, int m, int k, int block_size, int8_t * out_q, float * out_scale, int32_t * out_block_sum) {
    if (!x_rot || !out_q || !out_scale || m <= 0 || k <= 0) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, block_size);
    if (bsz <= 0) {
        return -1;
    }
    return fitq2_quantize_a8_resolved(x_rot, m, k, bsz, out_q, out_scale, out_block_sum);
}

#if defined(FITQ2_AVX2_ANY)
/* Body identical to the former TU-wide __AVX2__ path; reached via target("avx2") dispatch. */
static FITQ2_TARGET_AVX2 void fitq2_tile16_dot_acc_avx2(const uint8_t tile[256], const int8_t a16[16], int32_t * acc, int32_t bias) {
    __m256i va16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a16));
    __m128i vxor = _mm_set1_epi8((char)0x80u);
    __m128i vbias = _mm_set1_epi32(bias);
    for (int r = 0; r < 16; r += 4) {
        __m128i q0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(tile + (r + 0) * 16)), vxor);
        __m128i q1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(tile + (r + 1) * 16)), vxor);
        __m128i q2 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(tile + (r + 2) * 16)), vxor);
        __m128i q3 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(tile + (r + 3) * 16)), vxor);
        __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q0), va16);
        __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q1), va16);
        __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q2), va16);
        __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q3), va16);
        __m256i h01   = _mm256_hadd_epi32(p0, p1);
        __m256i h23   = _mm256_hadd_epi32(p2, p3);
        __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        s4 = _mm_add_epi32(s4, vbias);
        _mm_storeu_si128((__m128i *)(acc + r), _mm_add_epi32(_mm_loadu_si128((const __m128i *)(acc + r)), s4));
    }
}
#endif

static void fitq2_tile16_dot_acc_scalar(const uint8_t tile[256], const int8_t a16[16], int32_t * acc, int32_t bias) {
    for (int r = 0; r < 16; r++) {
        const uint8_t * qr = tile + r * 16;
        int32_t s = 0;
        for (int j = 0; j < 16; j++) { s += (int32_t)(int8_t)(qr[j] ^ 0x80u) * (int32_t)a16[j]; }
        acc[r] += s + bias;
    }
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
#elif defined(FITQ2_AVX2_ANY)
    if (fitq2_cpu_avx2()) {
        fitq2_tile16_dot_acc_avx2(tile, a16, acc, bias);
    } else {
        fitq2_tile16_dot_acc_scalar(tile, a16, acc, bias);
    }
#else
    fitq2_tile16_dot_acc_scalar(tile, a16, acc, bias);
#endif
}

#if defined(FITQ2_AVX2_ANY)
static FITQ2_TARGET_AVX2 int32_t fitq2_dot16_u8_s8_xor_avx2(const uint8_t * q, const int8_t * a) {
    __m128i q8 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)q), _mm_set1_epi8((char)0x80u));
    __m256i p32 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q8), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a)));
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    s4 = _mm_hadd_epi32(s4, s4);
    s4 = _mm_hadd_epi32(s4, s4);
    return _mm_cvtsi128_si32(s4);
}

static FITQ2_TARGET_AVX2 int32_t fitq2_dot16_s8_s8_avx2(const int8_t * q, const int8_t * a) {
    __m256i p32 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)q)), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a)));
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    s4 = _mm_hadd_epi32(s4, s4);
    s4 = _mm_hadd_epi32(s4, s4);
    return _mm_cvtsi128_si32(s4);
}
#endif

static inline int32_t fitq2_dot16_u8_s8_xor(const uint8_t * q, const int8_t * a) {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t qs = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q), vdupq_n_u8(0x80u)));
    int32x4_t d  = vdotq_s32(vdupq_n_s32(0), qs, vld1q_s8(a));
    return vaddvq_s32(d);
#elif defined(FITQ2_AVX2_ANY)
    if (fitq2_cpu_avx2()) {
        return fitq2_dot16_u8_s8_xor_avx2(q, a);
    }
    int32_t s = 0;
    for (int j = 0; j < 16; j++) { s += (int32_t)(int8_t)(q[j] ^ 0x80u) * (int32_t)a[j]; }
    return s;
#else
    int32_t s = 0;
    for (int j = 0; j < 16; j++) { s += (int32_t)(int8_t)(q[j] ^ 0x80u) * (int32_t)a[j]; }
    return s;
#endif
}

static inline int32_t fitq2_dot16_s8_s8(const int8_t * q, const int8_t * a) {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t d = vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), vld1q_s8(a));
    return vaddvq_s32(d);
#elif defined(FITQ2_AVX2_ANY)
    if (fitq2_cpu_avx2()) {
        return fitq2_dot16_s8_s8_avx2(q, a);
    }
    int32_t s = 0;
    for (int j = 0; j < 16; j++) { s += (int32_t)q[j] * (int32_t)a[j]; }
    return s;
#else
    int32_t s = 0;
    for (int j = 0; j < 16; j++) { s += (int32_t)q[j] * (int32_t)a[j]; }
    return s;
#endif
}

/* Fused per-(A8 block, tn) tile loop for the 256-value mode-0 codes (fq0p5 fq1 fq2 fq3 fq4 fq5 fq6):
 * ring decode + tile dot live in one SIMD function so the per-tile API validation, call overhead and
 * constant setup of ggml_fitq2_decode_ring_u8 are paid once per block instead of once per tile. */
#if defined(FITQ2_AVX2_ANY)
static FITQ2_TARGET_AVX2 void fitq2_mul_mat_tiles_avx2(
        const struct ggml_fitq2_code * c,
        const uint32_t * streams,
        int            nt_n,
        int            tn,
        int            tk0,
        int            tk_per_blk,
        const int8_t * a_q,
        int            m,
        int            k,
        int32_t *      acc) { /* [m][16] */
    const int ns = 256 / c->V;
    const int wc = (ns * c->kS_c + 31) / 32;
    uint8_t tile[256];
    uint32_t fw[64];
    uint8_t wb[131];
    memset(wb + ns + 3, 0, 16);
    for (int tk = tk0; tk < tk0 + tk_per_blk; tk++) {
        const uint32_t * tw = streams + ((size_t)tk * (size_t)nt_n + (size_t)tn) * (size_t)c->W;
        fitq2_build_wb_avx2(tw, wc, ns, wb);
        fitq2_decode_mode0_avx2(c, tw, wb, ns, wc, fw, tile);
        for (int ti = 0; ti < m; ti++) {
            fitq2_tile16_dot_acc_avx2(tile, a_q + (size_t)ti * (size_t)k + (size_t)(tk * 16), acc + (size_t)ti * 16u, 0);
        }
    }
}
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
static void fitq2_mul_mat_tiles_neon(
        const struct ggml_fitq2_code * c,
        const uint32_t * streams,
        int            nt_n,
        int            tn,
        int            tk0,
        int            tk_per_blk,
        const int8_t * a_q,
        int            m,
        int            k,
        int32_t *      acc) { /* [m][16] */
    const int ns = 256 / c->V;
    const int wc = (ns * c->kS_c + 31) / 32;
    uint8_t tile[256];
    uint32_t fw[64];
    uint8_t wb[131];
    memset(wb + ns + 3, 0, 16);
    for (int tk = tk0; tk < tk0 + tk_per_blk; tk++) {
        const uint32_t * tw = streams + ((size_t)tk * (size_t)nt_n + (size_t)tn) * (size_t)c->W;
        fitq2_build_wb_neon(tw, wc, ns, wb);
        fitq2_decode_mode0_neon(c, tw, wb, ns, wc, fw, tile);
        for (int ti = 0; ti < m; ti++) {
            fitq2_tile16_dot_acc(tile, a_q + (size_t)ti * (size_t)k + (size_t)(tk * 16), acc + (size_t)ti * 16u, true);
        }
    }
}
#endif

#if defined(FITQ2_AVX2_ANY)
#define FITQ2_MUL_MAT_TILES_SIMD 1
#define FITQ2_MUL_MAT_TILES_FITQ2(c, streams, nt_n, tn, tk0, tk_per_blk, a_q, m, k, acc) \
    fitq2_mul_mat_tiles_avx2(c, streams, nt_n, tn, tk0, tk_per_blk, a_q, m, k, acc)
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
#define FITQ2_MUL_MAT_TILES_SIMD 1
#define FITQ2_MUL_MAT_TILES_FITQ2(c, streams, nt_n, tn, tk0, tk_per_blk, a_q, m, k, acc) \
    fitq2_mul_mat_tiles_neon(c, streams, nt_n, tn, tk0, tk_per_blk, a_q, m, k, acc)
#endif

/* The fused loop is valid exactly for the 256-value rings handled by the SIMD mode-0 decoder. */
static bool fitq2_mul_mat_tiles_simd_ok(const struct ggml_fitq2_code * c) {
#ifdef FITQ2_MODE0_SIMD_OK
    const int ns = 256 / c->V;
    return c->L == 32 && c->kS_c == 8 && ns * c->kS_c == 32 * ((ns * c->kS_c + 31) / 32) &&
           FITQ2_MODE0_SIMD_OK(c, ns);
#else
    (void) c;
    return false;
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

static int fitq2_prepare_input_a8(const float * x, int m, int k, const uint32_t * sign_in, int rot_in, int bsz, float * x_rot, int8_t * a_q, float * a_scale, int32_t * a_bsum) {
    if (rot_in > 1) {
        if (!sign_in || !x_rot) {
            return -1;
        }
        memcpy(x_rot, x, (size_t)m * (size_t)k * sizeof(float));
        for (int ti = 0; ti < m; ti++) {
            float * xr = x_rot + (size_t)ti * (size_t)k;
            if (ggml_fitq2_apply_signs_f32(xr, k, sign_in) != 0 ||
                ggml_fitq2_fwht_f32(xr, k, rot_in) != 0) {
                return -1;
            }
        }
        return fitq2_quantize_a8_resolved(x_rot, m, k, bsz, a_q, a_scale, a_bsum);
    }
    return fitq2_quantize_a8_resolved(x, m, k, bsz, a_q, a_scale, a_bsum);
}

int ggml_fitq2_prepare_a8(const float * x, int m, int k, const uint32_t * sign_in, int rot_in, int a8_block_size, float * x_rot_scratch, int8_t * out_aq, float * out_ascale, int32_t * out_absum) {
    if (!x || !out_aq || !out_ascale || !out_absum || m <= 0 || k <= 0 || (k % 16) != 0) {
        return -1;
    }
    if (!fitq2_is_pow2(rot_in) || (k % rot_in) != 0 || (rot_in > 1 && !sign_in)) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, a8_block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    float * x_rot = x_rot_scratch;
    if (rot_in > 1 && !x_rot) {
        size_t sz_xrot = fitq2_align_up((size_t)m * (size_t)k * sizeof(float), 64u);
        x_rot = (float *)fitq2_tls_scratch(sz_xrot);
        if (!x_rot) {
            return -1;
        }
    }
    return fitq2_prepare_input_a8(x, m, k, sign_in, rot_in, bsz, x_rot, out_aq, out_ascale, out_absum);
}

int ggml_fitq2_finalize_output_ith(double * w_acc, const float * s_row, double unit, double eff_centre, const float * a_scale, const int32_t * a_bsum, int m, int n, int nb, const uint32_t * out_signs, int rot_out, float * out_y, int ith, int nth) {
    if (!w_acc || !s_row || !a_scale || !a_bsum || !out_y || m <= 0 || n <= 0 || nb <= 0) {
        return -1;
    }
    if (!fitq2_is_pow2(rot_out) || (n % rot_out) != 0 || (rot_out > 1 && !out_signs)) {
        return -1;
    }
    if (nth <= 0) {
        nth = 1;
    }
    if (ith < 0 || ith >= nth) {
        return 0;
    }
    if (rot_out > 1) {
        int n_blk = n / rot_out;
        int64_t total = (int64_t)m * (int64_t)n_blk;
        int64_t i0 = total * ith / nth;
        int64_t i1 = total * (ith + 1) / nth;
        int last_ti = -1;
        double w_sum_a = 0.0;
        for (int64_t idx = i0; idx < i1; idx++) {
            int ti  = (int)(idx / n_blk);
            int blk = (int)(idx % n_blk);
            int r0  = blk * rot_out;
            if (ti != last_ti) {
                w_sum_a = 0.0;
                for (int b = 0; b < nb; b++) {
                    w_sum_a += (double)a_bsum[(size_t)ti * (size_t)nb + (size_t)b] * (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b];
                }
                last_ti = ti;
            }
            double * yd = w_acc + (size_t)ti * (size_t)n + (size_t)r0;
            float  * yr = out_y + (size_t)ti * (size_t)n + (size_t)r0;
            for (int j = 0; j < rot_out; j++) {
                float y_rot = (float)((double)s_row[r0 + j] * unit * (yd[j] - eff_centre * w_sum_a));
                yd[j] = (double)y_rot;
            }
            if (ggml_fitq2_fwht_f64(yd, rot_out, rot_out) != 0) {
                return -1;
            }
            for (int j = 0; j < rot_out; j++) {
                int r = r0 + j;
                double v = yd[j];
                if ((out_signs[r >> 5] >> (r & 31)) & 1u) {
                    v = -v;
                }
                yr[j] = (float)v;
            }
        }
    } else {
        int64_t r0 = (int64_t)n * ith / nth;
        int64_t r1 = (int64_t)n * (ith + 1) / nth;
        if (r0 >= r1) {
            return 0;
        }
        for (int ti = 0; ti < m; ti++) {
            double w_sum_a = 0.0;
            for (int b = 0; b < nb; b++) {
                w_sum_a += (double)a_bsum[(size_t)ti * (size_t)nb + (size_t)b] * (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b];
            }
            const double * wa = w_acc + (size_t)ti * (size_t)n;
            float * yr = out_y + (size_t)ti * (size_t)n;
            for (int64_t r = r0; r < r1; r++) {
                yr[r] = (float)((double)s_row[r] * unit * (wa[r] - eff_centre * w_sum_a));
            }
        }
    }
    return 0;
}

int ggml_fitq2_mul_mat_a8_prepared_ith(const struct ggml_fitq2_code * c, const uint32_t * streams, const float * s_row, float unit, const int8_t * a_q, const float * a_scale, const int32_t * a_bsum, int m, int n, int k, int a8_block_size, double * out_w_acc, int ith, int nth) {
    (void)s_row;
    (void)unit;
    if (!c || !streams || !a_q || !a_scale || !a_bsum || !out_w_acc || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, a8_block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    if (nth <= 0) {
        nth = 1;
    }
    if (ith < 0 || ith >= nth) {
        return 0;
    }
    int nt_n = n / 16;
    int tn0 = (int)((int64_t)nt_n * ith / nth);
    int tn1 = (int)((int64_t)nt_n * (ith + 1) / nth);
    if (tn0 >= tn1) {
        return 0;
    }
    int nb = k / bsz;
    int tk_per_blk = bsz / 16;
    bool orig_xor_s8 = (c->centre >= 64.0f);
    const bool simd_tiles = fitq2_mul_mat_tiles_simd_ok(c);
    for (int ti = 0; ti < m; ti++) {
        memset(out_w_acc + (size_t)ti * (size_t)n + (size_t)(tn0 * 16), 0, (size_t)(tn1 - tn0) * 16u * sizeof(double));
    }
    uint8_t tile[256];
    int rc = 0;
    if (m <= 4) {
        for (int b = 0; b < nb && rc == 0; b++) {
            int tk0 = b * tk_per_blk;
            double sc[4];
            int32_t bias[4];
            for (int ti = 0; ti < m; ti++) {
                sc[ti]   = (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b];
                bias[ti] = orig_xor_s8 ? 0 : (128 * a_bsum[(size_t)ti * (size_t)nb + (size_t)b]);
            }
            for (int tn = tn0; tn < tn1; tn++) {
                int32_t acc[4][16];
                for (int ti = 0; ti < m; ti++) {
                    memset(acc[ti], 0, sizeof(acc[ti]));
                }
#ifdef FITQ2_MUL_MAT_TILES_SIMD
                if (simd_tiles) {
                    FITQ2_MUL_MAT_TILES_FITQ2(c, streams, nt_n, tn, tk0, tk_per_blk, a_q, m, k, &acc[0][0]);
                } else
#endif
                {
                    for (int tk = tk0; tk < tk0 + tk_per_blk; tk++) {
                        const uint32_t * tw = streams + ((size_t)tk * (size_t)nt_n + (size_t)tn) * (size_t)c->W;
                        if (ggml_fitq2_decode_ring_u8(c, tw, 256, tile) != 0) {
                            rc = -1;
                            break;
                        }
                        for (int ti = 0; ti < m; ti++) {
                            fitq2_tile16_dot_acc(tile, a_q + (size_t)ti * (size_t)k + (size_t)(tk * 16), acc[ti], true);
                        }
                    }
                }
                if (rc != 0) {
                    break;
                }
                for (int ti = 0; ti < m; ti++) {
                    double * wa = out_w_acc + (size_t)ti * (size_t)n + (size_t)(tn * 16);
                    for (int r = 0; r < 16; r++) {
                        wa[r] += sc[ti] * (double)(acc[ti][r] + bias[ti]);
                    }
                }
            }
        }
    } else {
        FITQ2_ALIGN64 int32_t acc_blk[64 * 16];
        for (int ti0 = 0; ti0 < m && rc == 0; ti0 += 64) {
            int mc = (m - ti0 < 64) ? (m - ti0) : 64;
            for (int b = 0; b < nb && rc == 0; b++) {
                int tk0 = b * tk_per_blk;
                for (int tn = tn0; tn < tn1 && rc == 0; tn++) {
                    memset(acc_blk, 0, (size_t)mc * 16u * sizeof(int32_t));
#ifdef FITQ2_MUL_MAT_TILES_SIMD
                    if (simd_tiles) {
                        FITQ2_MUL_MAT_TILES_FITQ2(c, streams, nt_n, tn, tk0, tk_per_blk, a_q + (size_t)ti0 * (size_t)k, mc, k, acc_blk);
                    } else
#endif
                    {
                        for (int tk = tk0; tk < tk0 + tk_per_blk; tk++) {
                            const uint32_t * tw = streams + ((size_t)tk * (size_t)nt_n + (size_t)tn) * (size_t)c->W;
                            if (ggml_fitq2_decode_ring_u8(c, tw, 256, tile) != 0) {
                                rc = -1;
                                break;
                            }
                            for (int ti = 0; ti < mc; ti++) {
                                fitq2_tile16_dot_acc(tile, a_q + (size_t)(ti0 + ti) * (size_t)k + (size_t)(tk * 16), acc_blk + (size_t)ti * 16u, true);
                            }
                        }
                    }
                    if (rc == 0) {
                        for (int ti = 0; ti < mc; ti++) {
                            int t_abs = ti0 + ti;
                            double sc = (double)a_scale[(size_t)t_abs * (size_t)nb + (size_t)b];
                            int32_t bias = orig_xor_s8 ? 0 : (128 * a_bsum[(size_t)t_abs * (size_t)nb + (size_t)b]);
                            const int32_t * ab = acc_blk + (size_t)ti * 16u;
                            double * wa = out_w_acc + (size_t)t_abs * (size_t)n + (size_t)(tn * 16);
                            for (int r = 0; r < 16; r++) {
                                wa[r] += sc * (double)(ab[r] + bias);
                            }
                        }
                    }
                }
            }
        }
    }
    return rc;
}

int ggml_fitq2_mul_mat_plain8_a8_prepared_ith(const uint8_t * q_u8, const float * s_row, const int8_t * a_q, const float * a_scale, const int32_t * a_bsum, int m, int n, int k, int a8_block_size, double * out_w_acc, int ith, int nth) {
    (void)s_row;
    (void)a_bsum;
    if (!q_u8 || !a_q || !a_scale || !out_w_acc || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, a8_block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    if (nth <= 0) {
        nth = 1;
    }
    if (ith < 0 || ith >= nth) {
        return 0;
    }
    int nt_n = n / 16;
    int r0 = (int)((int64_t)nt_n * ith / nth) * 16;
    int r1 = (int)((int64_t)nt_n * (ith + 1) / nth) * 16;
    if (r0 >= r1) {
        return 0;
    }
    int nb = k / bsz;
    for (int r = r0; r < r1; r++) {
        const uint8_t * qr = q_u8 + (size_t)r * (size_t)k;
        for (int ti = 0; ti < m; ti++) {
            const int8_t * aq_row = a_q + (size_t)ti * (size_t)k;
            double acc = 0.0;
            for (int b = 0; b < nb; b++) {
                int32_t s = 0;
                for (int j = 0; j < bsz; j += 16) {
                    s += fitq2_dot16_u8_s8_xor(qr + (size_t)b * (size_t)bsz + (size_t)j, aq_row + (size_t)b * (size_t)bsz + (size_t)j);
                }
                acc += (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b] * (double)s;
            }
            out_w_acc[(size_t)ti * (size_t)n + (size_t)r] = acc;
        }
    }
    return 0;
}

int ggml_fitq2_mul_mat_plain8_i8_a8_prepared_ith(const int8_t * q_i8, const float * s_row, const int8_t * a_q, const float * a_scale, const int32_t * a_bsum, int m, int n, int k, int a8_block_size, double * out_w_acc, int ith, int nth) {
    (void)s_row;
    (void)a_bsum;
    if (!q_i8 || !a_q || !a_scale || !out_w_acc || m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
        return -1;
    }
    int bsz = fitq2_resolve_a8_block(k, a8_block_size);
    if (bsz <= 0 || (bsz % 16) != 0) {
        return -1;
    }
    if (nth <= 0) {
        nth = 1;
    }
    if (ith < 0 || ith >= nth) {
        return 0;
    }
    int nt_n = n / 16;
    int r0 = (int)((int64_t)nt_n * ith / nth) * 16;
    int r1 = (int)((int64_t)nt_n * (ith + 1) / nth) * 16;
    if (r0 >= r1) {
        return 0;
    }
    int nb = k / bsz;
    for (int r = r0; r < r1; r++) {
        const int8_t * qr = q_i8 + (size_t)r * (size_t)k;
        for (int ti = 0; ti < m; ti++) {
            const int8_t * aq_row = a_q + (size_t)ti * (size_t)k;
            double acc = 0.0;
            for (int b = 0; b < nb; b++) {
                int32_t s = 0;
                for (int j = 0; j < bsz; j += 16) {
                    s += fitq2_dot16_s8_s8(qr + (size_t)b * (size_t)bsz + (size_t)j, aq_row + (size_t)b * (size_t)bsz + (size_t)j);
                }
                acc += (double)a_scale[(size_t)ti * (size_t)nb + (size_t)b] * (double)s;
            }
            out_w_acc[(size_t)ti * (size_t)n + (size_t)r] = acc;
        }
    }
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
    size_t sz_aq    = fitq2_align_up((size_t)m * (size_t)k, 64u);
    size_t sz_asc   = fitq2_align_up((size_t)m * (size_t)nb * sizeof(float), 64u);
    size_t sz_abs   = fitq2_align_up((size_t)m * (size_t)nb * sizeof(int32_t), 64u);
    size_t sz_wacc  = fitq2_align_up((size_t)m * (size_t)n * sizeof(double), 64u);
    size_t sz_xrot  = (rot_in > 1) ? fitq2_align_up((size_t)m * (size_t)k * sizeof(float), 64u) : 0u;
    size_t total    = sz_aq + sz_asc + sz_abs + sz_wacc + sz_xrot;

    FITQ2_ALIGN64 uint8_t stack_buf[65536];
    uint8_t * scratch = (total <= sizeof(stack_buf)) ? stack_buf : fitq2_tls_scratch(total);
    if (!scratch) {
        return -1;
    }
    size_t off = 0u;
    int8_t  * a_q     = (int8_t *)(scratch + off);  off += sz_aq;
    float   * a_scale = (float *)(scratch + off);   off += sz_asc;
    int32_t * a_bsum  = (int32_t *)(scratch + off); off += sz_abs;
    double  * w_acc   = (double *)(scratch + off);  off += sz_wacc;
    float   * x_rot   = (sz_xrot > 0u) ? (float *)(scratch + off) : NULL;

    int rc = ggml_fitq2_prepare_a8(x, m, k, sign_in, rot_in, a8_block_size, x_rot, a_q, a_scale, a_bsum);
    if (rc == 0) {
        bool orig_xor_s8 = (c->centre >= 64.0f);
        double eff_centre = orig_xor_s8 ? ((double)c->centre - 128.0) : (double)c->centre;
        rc = ggml_fitq2_mul_mat_a8_prepared_ith(c, streams, s_row, unit, a_q, a_scale, a_bsum, m, n, k, a8_block_size, w_acc, 0, 1);
        if (rc == 0) {
            rc = ggml_fitq2_finalize_output_ith(w_acc, s_row, (double)unit, eff_centre, a_scale, a_bsum, m, n, nb, out_signs, rot_out, out_y, 0, 1);
        }
    }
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
    size_t sz_aq   = fitq2_align_up((size_t)m * (size_t)k, 64u);
    size_t sz_asc  = fitq2_align_up((size_t)m * (size_t)nb * sizeof(float), 64u);
    size_t sz_abs  = fitq2_align_up((size_t)m * (size_t)nb * sizeof(int32_t), 64u);
    size_t sz_wacc = fitq2_align_up((size_t)m * (size_t)n * sizeof(double), 64u);
    size_t sz_xrot = (rot_in > 1) ? fitq2_align_up((size_t)m * (size_t)k * sizeof(float), 64u) : 0u;
    size_t total   = sz_aq + sz_asc + sz_abs + sz_wacc + sz_xrot;

    FITQ2_ALIGN64 uint8_t stack_buf[65536];
    uint8_t * scratch = (total <= sizeof(stack_buf)) ? stack_buf : fitq2_tls_scratch(total);
    if (!scratch) {
        return -1;
    }
    size_t off = 0u;
    int8_t  * a_q     = (int8_t *)(scratch + off);  off += sz_aq;
    float   * a_scale = (float *)(scratch + off);   off += sz_asc;
    int32_t * a_bsum  = (int32_t *)(scratch + off); off += sz_abs;
    double  * w_acc   = (double *)(scratch + off);  off += sz_wacc;
    float   * x_rot   = (sz_xrot > 0u) ? (float *)(scratch + off) : NULL;

    int rc = ggml_fitq2_prepare_a8(x, m, k, sign_in, rot_in, a8_block_size, x_rot, a_q, a_scale, a_bsum);
    if (rc == 0) {
        rc = ggml_fitq2_mul_mat_plain8_a8_prepared_ith(q_u8, s_row, a_q, a_scale, a_bsum, m, n, k, a8_block_size, w_acc, 0, 1);
        if (rc == 0) {
            rc = ggml_fitq2_finalize_output_ith(w_acc, s_row, 1.0, 0.0, a_scale, a_bsum, m, n, nb, out_signs, rot_out, out_y, 0, 1);
        }
    }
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
    static const char HEX[17] = "0123456789abcdef";
    uint8_t d[32];
    ggml_fitq2_sha256(data, len, d);
    for (int i = 0; i < 32; i++) {
        out65[2 * i + 0] = HEX[d[i] >> 4];
        out65[2 * i + 1] = HEX[d[i] & 0x0Fu];
    }
    out65[64] = '\0';
}

void ggml_fitq2_unit_to_be_hex(float unit, char out9[9]) {
    static const char HEX[17] = "0123456789abcdef";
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
