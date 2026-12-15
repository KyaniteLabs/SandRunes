#include "bm.h"

static inline uint32_t f32_to_bits(float x) {
    uint32_t u = 0;
    bm_memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    bm_memcpy(&x, &u, sizeof(x));
    return x;
}

static inline double bits_to_f64(uint64_t u) {
    double x = 0.0;
    bm_memcpy(&x, &u, sizeof(x));
    return x;
}

float bm_sqrtf(float x) {
    if (x < 0.0f) {
        return bits_to_f32(0x7fc00000u);
    }
#if defined(__x86_64__) || defined(_M_X64)
    float out = 0.0f;
    __asm__("sqrtss %1, %0" : "=x"(out) : "x"(x));
    return out;
#elif defined(__aarch64__) || defined(_M_ARM64)
    float out = 0.0f;
    __asm__("fsqrt %s0, %s1" : "=w"(out) : "w"(x));
    return out;
#else
    if (x == 0.0f) {
        return 0.0f;
    }
    double d = (double)x;
    double g = d;
    for (int i = 0; i < 16; ++i) {
        g = 0.5 * (g + d / g);
    }
    return (float)g;
#endif
}

float bm_expf(float x) {
    uint32_t ux = f32_to_bits(x);
    if ((ux & 0x7fffffffu) > 0x7f800000u) {
        return x; /* NaN */
    }
    if (x > 88.722839f) {
        return bits_to_f32(0x7f800000u); /* +inf */
    }
    if (x < -103.97208f) {
        return 0.0f;
    }

    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi  = 0.69314718055994530942;
    const double ln2_lo  = 2.31904681384629955842e-17;

    double xd = (double)x;
    double kf = xd * inv_ln2;
    int32_t k = (int32_t)(kf >= 0.0 ? (kf + 0.5) : (kf - 0.5));
    double kd = (double)k;
    double r = (xd - kd * ln2_hi) - kd * ln2_lo;

    /* Degree-7 Taylor polynomial on |r| <= ln(2)/2 */
    double r2 = r * r;
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    (void)r2;

    if (k < -149) {
        return 0.0f;
    }
    if (k <= -127) {
        /* Subnormal scaling via two multiplications */
        uint64_t s1 = (uint64_t)(1023 - 100) << 52;
        uint64_t s2 = (uint64_t)(1023 + k + 100) << 52;
        return (float)((p * bits_to_f64(s1)) * bits_to_f64(s2));
    }
    uint64_t scale_bits = (uint64_t)(1023 + k) << 52;
    return (float)(p * bits_to_f64(scale_bits));
}

float bm_logf(float x) {
    uint32_t ux = f32_to_bits(x);
    if ((ux & 0x7fffffffu) > 0x7f800000u) {
        return x;
    }
    if (x < 0.0f) {
        return bits_to_f32(0x7fc00000u);
    }
    if (x == 0.0f) {
        return bits_to_f32(0xff800000u); /* -inf */
    }
    if (ux == 0x7f800000u) {
        return x; /* +inf */
    }

    int32_t e = (int32_t)((ux >> 23) & 0xffu) - 127;
    uint32_t m_bits = ux & 0x007fffffu;
    double m = 0.0;
    if (e == -127) {
        /* Normalize subnormal */
        int32_t shift = 0;
        while ((m_bits & 0x00800000u) == 0u) {
            m_bits <<= 1;
            ++shift;
        }
        e = -126 - shift;
        m_bits &= 0x007fffffu;
    }
    m = (double)bits_to_f32(0x3f800000u | m_bits);

    const double sqrt2 = 1.41421356237309504880;
    if (m > sqrt2) {
        m *= 0.5;
        e += 1;
    }

    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double poly = 1.0
        + u2 * (1.0 / 3.0
        + u2 * (1.0 / 5.0
        + u2 * (1.0 / 7.0
        + u2 * (1.0 / 9.0
        + u2 * (1.0 / 11.0)))));
    const double ln2 = 0.69314718055994530942;
    return (float)(2.0 * u * poly + (double)e * ln2);
}

void bm_sincosf(float x, float * out_s, float * out_c) {
    uint32_t ux = f32_to_bits(x);
    if ((ux & 0x7fffffffu) >= 0x7f800000u) {
        float nan = bits_to_f32(0x7fc00000u);
        *out_s = nan;
        *out_c = nan;
        return;
    }

    const double inv_pi2 = 0.63661977236758134308; /* 2 / pi */
    const double pi2_hi  = 1.57079632679489661923; /* pi / 2 */
    const double pi2_lo  = 6.12323399573676603587e-17;

    double xd = (double)x;
    double kf = xd * inv_pi2;
    int64_t q = (int64_t)(kf >= 0.0 ? (kf + 0.5) : (kf - 0.5));
    double qd = (double)q;
    double r = (xd - qd * pi2_hi) - qd * pi2_lo;
    double r2 = r * r;

    /* Taylor on |r| <= pi/4 */
    double sin_r = r * (1.0
        - r2 * (1.0 / 6.0
        - r2 * (1.0 / 120.0
        - r2 * (1.0 / 5040.0
        - r2 * (1.0 / 362880.0
        - r2 * (1.0 / 39916800.0))))));

    double cos_r = 1.0
        - r2 * (0.5
        - r2 * (1.0 / 24.0
        - r2 * (1.0 / 720.0
        - r2 * (1.0 / 40320.0
        - r2 * (1.0 / 3628800.0
        - r2 * (1.0 / 479001600.0))))));

    int32_t quad = (int32_t)(q & 3ll);
    double s = 0.0;
    double c = 0.0;
    switch (quad) {
        case 0: s =  sin_r; c =  cos_r; break;
        case 1: s =  cos_r; c = -sin_r; break;
        case 2: s = -sin_r; c = -cos_r; break;
        default: s = -cos_r; c = sin_r; break;
    }
    *out_s = (float)s;
    *out_c = (float)c;
}
