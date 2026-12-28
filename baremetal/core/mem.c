#include "bm.h"

#ifdef BM_FREESTANDING
int _fltused = 1;
#endif

__extension__ typedef uint64_t bm_u64_ua __attribute__((__may_alias__, __aligned__(1)));

void * bm_memcpy(void * dst, const void * src, size_t n) {
    uint8_t * d = (uint8_t *)dst;
    const uint8_t * s = (const uint8_t *)src;
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        uint64_t w0 = *(const bm_u64_ua *)(s + i);
        uint64_t w1 = *(const bm_u64_ua *)(s + i + 8u);
        uint64_t w2 = *(const bm_u64_ua *)(s + i + 16u);
        uint64_t w3 = *(const bm_u64_ua *)(s + i + 24u);
        *(bm_u64_ua *)(d + i) = w0;
        *(bm_u64_ua *)(d + i + 8u) = w1;
        *(bm_u64_ua *)(d + i + 16u) = w2;
        *(bm_u64_ua *)(d + i + 24u) = w3;
    }
    for (; i + 8u <= n; i += 8u) {
        *(bm_u64_ua *)(d + i) = *(const bm_u64_ua *)(s + i);
    }
    for (; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

void * bm_memmove(void * dst, const void * src, size_t n) {
    uint8_t * d = (uint8_t *)dst;
    const uint8_t * s = (const uint8_t *)src;
    if (d == s || n == 0) {
        return dst;
    }
    if (d < s) {
        for (size_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    } else {
        for (size_t i = n; i > 0; --i) {
            d[i - 1] = s[i - 1];
        }
    }
    return dst;
}

void * bm_memset(void * dst, int val, size_t n) {
    uint8_t * d = (uint8_t *)dst;
    uint8_t v = (uint8_t)val;
    uint64_t w = (uint64_t)v * 0x0101010101010101ull;
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        *(bm_u64_ua *)(d + i) = w;
        *(bm_u64_ua *)(d + i + 8u) = w;
        *(bm_u64_ua *)(d + i + 16u) = w;
        *(bm_u64_ua *)(d + i + 24u) = w;
    }
    for (; i + 8u <= n; i += 8u) {
        *(bm_u64_ua *)(d + i) = w;
    }
    for (; i < n; ++i) {
        d[i] = v;
    }
    return dst;
}

int bm_memcmp(const void * a, const void * b, size_t n) {
    const uint8_t * pa = (const uint8_t *)a;
    const uint8_t * pb = (const uint8_t *)b;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) {
            return (pa[i] < pb[i]) ? -1 : 1;
        }
    }
    return 0;
}

#ifdef BM_FREESTANDING
void * memcpy(void * dst, const void * src, size_t n) { return bm_memcpy(dst, src, n); }
void * memmove(void * dst, const void * src, size_t n) { return bm_memmove(dst, src, n); }
void * memset(void * dst, int val, size_t n) { return bm_memset(dst, val, n); }
int memcmp(const void * a, const void * b, size_t n) { return bm_memcmp(a, b, n); }
size_t strlen(const char * s) { return bm_strlen(s); }
#endif

size_t bm_strlen(const char * s) {
    size_t n = 0;
    if (!s) {
        return 0;
    }
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

int bm_streq(const char * a, const char * b) {
    if (!a || !b) {
        return 0;
    }
    while (*a && *b) {
        if (*a != *b) {
            return 0;
        }
        ++a;
        ++b;
    }
    return *a == *b;
}

int bm_checked_add_u64(uint64_t a, uint64_t b, uint64_t * out) {
    if (a > UINT64_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

int bm_checked_mul_u64(uint64_t a, uint64_t b, uint64_t * out) {
    if (a != 0 && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

int bm_checked_add_sz(size_t a, size_t b, size_t * out) {
    if (a > SIZE_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

int bm_checked_mul_sz(size_t a, size_t b, size_t * out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

void * bm_arena_alloc(struct bm_arena * a, size_t bytes, size_t align) {
    if (!a || !a->base || align == 0 || (align & (align - 1)) != 0) {
        return NULL;
    }
    size_t mask = align - 1;
    size_t cur = 0;
    if (!bm_checked_add_sz(a->used, mask, &cur)) {
        return NULL;
    }
    cur &= ~mask;
    size_t end = 0;
    if (!bm_checked_add_sz(cur, bytes, &end) || end > a->size) {
        return NULL;
    }
    void * ptr = a->base + cur;
    if (bytes > 0) {
        bm_memset(ptr, 0, bytes);
    }
    a->used = end;
    return ptr;
}

const char * bm_err_name(int err) {
    switch (err) {
        case BM_OK:            return "BM_OK";
        case BM_ERR_ARG:       return "BM_ERR_ARG";
        case BM_ERR_IO:        return "BM_ERR_IO";
        case BM_ERR_TRUNCATED: return "BM_ERR_TRUNCATED";
        case BM_ERR_HASH:      return "BM_ERR_HASH";
        case BM_ERR_GGUF:      return "BM_ERR_GGUF";
        case BM_ERR_SHAPE:     return "BM_ERR_SHAPE";
        case BM_ERR_TYPE:      return "BM_ERR_TYPE";
        case BM_ERR_CTX:       return "BM_ERR_CTX";
        case BM_ERR_OOM:       return "BM_ERR_OOM";
        case BM_ERR_GOP:       return "BM_ERR_GOP";
        case BM_ERR_EBS:       return "BM_ERR_EBS";
        case BM_ERR_MMU:       return "BM_ERR_MMU";
        case BM_ERR_SERIAL:    return "BM_ERR_SERIAL";
        case BM_ERR_SMP:       return "BM_ERR_SMP";
        case BM_ERR_PCI:       return "BM_ERR_PCI";
        case BM_ERR_GPU:       return "BM_ERR_GPU";
        default:               return "BM_ERR_UNKNOWN";
    }
}

void bm_smp_partition(
    uint32_t lo,
    uint32_t hi,
    uint32_t worker_idx,
    uint32_t n_workers,
    uint32_t * out_lo,
    uint32_t * out_hi)
{
    if (!out_lo || !out_hi) {
        return;
    }
    if (lo >= hi || n_workers == 0u || worker_idx >= n_workers) {
        *out_lo = lo;
        *out_hi = lo;
        return;
    }
    const uint32_t total = hi - lo;
    const uint32_t base = total / n_workers;
    const uint32_t rem = total % n_workers;
    const uint32_t extra_before = (worker_idx < rem) ? worker_idx : rem;
    const uint32_t count = base + ((worker_idx < rem) ? 1u : 0u);
    const uint32_t start = lo + worker_idx * base + extra_before;
    *out_lo = start;
    *out_hi = start + count;
}
