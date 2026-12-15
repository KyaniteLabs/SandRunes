#include "efi.h"

static const EFI_GUID GUID_GOP = {
    0x9042a9deu, 0x23dcu, 0x4a38u, {0x96u, 0xfbu, 0x7au, 0xdeu, 0xd0u, 0x80u, 0x51u, 0x6au}
};

EFI_STATUS bm_capture_gop(struct bm_boot * b) {
    if (!g_st || !g_st->BootServices || !b) {
        return EFI_INVALID_PARAMETER;
    }

    EFI_GRAPHICS_OUTPUT_PROTOCOL * gop = NULL;
    EFI_STATUS st = g_st->BootServices->LocateProtocol(&GUID_GOP, NULL, (void **)&gop);
    if (st != EFI_SUCCESS || !gop || !gop->Mode || !gop->Mode->Info) {
        bm_uart_puts("BM1 ERROR stage=gop_locate code=BM_ERR_GOP\n");
        return (st != EFI_SUCCESS) ? st : EFI_NOT_FOUND;
    }

    const EFI_GRAPHICS_OUTPUT_MODE_INFORMATION * info = gop->Mode->Info;
    uint32_t fmt = 0;
    if (info->PixelFormat == PixelRedGreenBlueReserved8BitPerColor) {
        fmt = BM_PIX_RGBX;
    } else if (info->PixelFormat == PixelBlueGreenRedReserved8BitPerColor) {
        fmt = BM_PIX_BGRX;
    } else {
        bm_uart_puts("BM1 ERROR stage=gop_fmt code=BM_ERR_GOP\n");
        return EFI_UNSUPPORTED;
    }

    if (gop->Mode->FrameBufferBase == 0ull ||
        gop->Mode->FrameBufferSize == 0u ||
        info->HorizontalResolution < 128u ||
        info->VerticalResolution < 16u ||
        info->PixelsPerScanLine < info->HorizontalResolution) {
        bm_uart_puts("BM1 ERROR stage=gop_geom code=BM_ERR_GOP\n");
        return EFI_UNSUPPORTED;
    }

    uint64_t row_bytes = 0, need_bytes = 0;
    if (!bm_checked_mul_u64((uint64_t)info->PixelsPerScanLine, 4ull, &row_bytes) ||
        !bm_checked_mul_u64(row_bytes, (uint64_t)info->VerticalResolution, &need_bytes) ||
        need_bytes > (uint64_t)gop->Mode->FrameBufferSize) {
        bm_uart_puts("BM1 ERROR stage=gop_bounds code=BM_ERR_GOP\n");
        return EFI_BAD_BUFFER_SIZE;
    }

    b->gop.fb_phys = (uint64_t)gop->Mode->FrameBufferBase;
    b->gop.fb_size = (uint64_t)gop->Mode->FrameBufferSize;
    b->gop.width = info->HorizontalResolution;
    b->gop.height = info->VerticalResolution;
    b->gop.pixels_per_scanline = info->PixelsPerScanLine;
    b->gop.pixel_format = fmt;
    return EFI_SUCCESS;
}
