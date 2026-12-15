#include "bm.h"
#include "font.h"

static uint32_t pack_pixel(uint32_t fmt, uint8_t r, uint8_t g, uint8_t b) {
    if (fmt == BM_PIX_RGBX) {
        return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16);
    }
    return (uint32_t)b | ((uint32_t)g << 8) | ((uint32_t)r << 16);
}

static uint32_t unpack_canonical_rgbx(uint32_t fmt, uint32_t raw) {
    if (fmt == BM_PIX_RGBX) {
        return raw & 0x00ffffffu;
    }
    uint8_t b = (uint8_t)(raw & 0xffu);
    uint8_t g = (uint8_t)((raw >> 8) & 0xffu);
    uint8_t r = (uint8_t)((raw >> 16) & 0xffu);
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16);
}

static uint32_t crc32_update(uint32_t crc, const uint8_t * data, size_t n) {
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
}

static void wc_fence(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("sfence" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("dsb sy" ::: "memory");
#endif
}

int bm_console_init(struct bm_console * con, const struct bm_gop_info * gop) {
    if (!con || !gop || !gop->fb_phys || gop->width < 8 || gop->height < 8) {
        return BM_ERR_GOP;
    }
    if (gop->pixel_format != BM_PIX_RGBX && gop->pixel_format != BM_PIX_BGRX) {
        return BM_ERR_GOP;
    }
    if (gop->pixels_per_scanline < gop->width) {
        return BM_ERR_GOP;
    }
    uint64_t row_bytes = 0;
    uint64_t need_bytes = 0;
    if (!bm_checked_mul_u64((uint64_t)gop->pixels_per_scanline, 4ull, &row_bytes) ||
        !bm_checked_mul_u64(row_bytes, (uint64_t)gop->height, &need_bytes) ||
        need_bytes > gop->fb_size) {
        return BM_ERR_GOP;
    }
    con->fb = (volatile uint32_t *)(uintptr_t)gop->fb_phys;
    con->width = gop->width;
    con->height = gop->height;
    con->ppsl = gop->pixels_per_scanline;
    con->pixel_format = gop->pixel_format;
    con->fb_size = gop->fb_size;
    con->cols = gop->width / 8u;
    con->rows = gop->height / 8u;
    con->cx = 0;
    con->cy = 0;
    con->fg = pack_pixel(gop->pixel_format, 0xE6u, 0xEDu, 0xF3u);
    con->bg = pack_pixel(gop->pixel_format, 0x0Du, 0x11u, 0x17u);
    return BM_OK;
}

void bm_console_clear(struct bm_console * con) {
    if (!con || !con->fb) {
        return;
    }
    for (uint32_t y = 0; y < con->height; ++y) {
        volatile uint32_t * row = con->fb + (size_t)y * (size_t)con->ppsl;
        for (uint32_t x = 0; x < con->width; ++x) {
            row[x] = con->bg;
        }
    }
    con->cx = 0;
    con->cy = 0;
    wc_fence();
}

static void draw_glyph_at(struct bm_console * con, uint32_t px, uint32_t py, uint8_t ch) {
    const uint8_t * glyph = (ch >= 0x20u && ch <= 0x7Eu) ? BM_FONT_ASCII[ch - 0x20u] : BM_FONT_UNKNOWN;
    for (uint32_t gy = 0; gy < 8u; ++gy) {
        uint32_t y = py + gy;
        if (y >= con->height) {
            break;
        }
        uint8_t bits = glyph[gy];
        volatile uint32_t * row = con->fb + (size_t)y * (size_t)con->ppsl;
        for (uint32_t gx = 0; gx < 8u; ++gx) {
            uint32_t x = px + gx;
            if (x >= con->width) {
                break;
            }
            row[x] = (bits & (uint8_t)(0x80u >> gx)) ? con->fg : con->bg;
        }
    }
}

void bm_console_putc(struct bm_console * con, char c) {
    if (!con || !con->fb || con->cols == 0 || con->rows == 0) {
        return;
    }
    uint8_t uc = (uint8_t)c;
    if (uc == '\r') {
        con->cx = 0;
        return;
    }
    if (uc == '\n') {
        con->cx = 0;
        if (con->cy + 1u < con->rows) {
            con->cy += 1u;
        }
        return;
    }
    if (uc == '\t') {
        uint32_t next = (con->cx + 4u) & ~3u;
        con->cx = (next < con->cols) ? next : (con->cols - 1u);
        return;
    }
    if (con->cx < con->cols && con->cy < con->rows) {
        draw_glyph_at(con, con->cx * 8u, con->cy * 8u, uc);
        con->cx += 1u;
        if (con->cx >= con->cols) {
            con->cx = 0;
            if (con->cy + 1u < con->rows) {
                con->cy += 1u;
            }
        }
    }
}

void bm_console_puts(struct bm_console * con, const char * s) {
    if (!con || !s) {
        return;
    }
    for (size_t i = 0; s[i] != '\0'; ++i) {
        bm_console_putc(con, s[i]);
    }
    wc_fence();
}

uint32_t bm_console_region_digest(const struct bm_console * con, uint32_t rx, uint32_t ry, uint32_t rw, uint32_t rh) {
    if (!con || !con->fb || rx >= con->width || ry >= con->height) {
        return 0;
    }
    uint32_t end_x = (rx + rw <= con->width) ? (rx + rw) : con->width;
    uint32_t end_y = (ry + rh <= con->height) ? (ry + rh) : con->height;
    uint32_t crc = 0;
    for (uint32_t y = ry; y < end_y; ++y) {
        const volatile uint32_t * row = con->fb + (size_t)y * (size_t)con->ppsl;
        for (uint32_t x = rx; x < end_x; ++x) {
            uint32_t canon = unpack_canonical_rgbx(con->pixel_format, row[x]);
            uint8_t b[4] = {
                (uint8_t)(canon & 0xffu),
                (uint8_t)((canon >> 8) & 0xffu),
                (uint8_t)((canon >> 16) & 0xffu),
                0u
            };
            crc = crc32_update(crc, b, 4);
        }
    }
    return crc;
}

void bm_console_render_digest_test(struct bm_console * con) {
    if (!con || !con->fb) {
        return;
    }
    bm_console_clear(con);
    /* Deterministic 128x16 tile at (0, 0) plus clipped edge & pitch padding sentinel check */
    static const char row0[16] = "SANDRUNE BM1 GOP";
    static const uint8_t row1[16] = {
        'X','6','4',' ','U','E','F','I',0x80u,'C','O','N','S','O','L','E'
    };
    for (uint32_t i = 0; i < 16u; ++i) {
        draw_glyph_at(con, i * 8u, 0u, (uint8_t)row0[i]);
        draw_glyph_at(con, i * 8u, 8u, (uint8_t)row1[i]);
    }
    /* Test clipped write right past width boundary without touching pitch padding */
    draw_glyph_at(con, con->width - 4u, 0u, (uint8_t)'#');
    draw_glyph_at(con, con->width + 2u, 0u, (uint8_t)'!');
    wc_fence();
    con->cx = 0;
    con->cy = 2;
}
