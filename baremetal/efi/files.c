#include "efi.h"
#include "model.h"

static const EFI_GUID GUID_LOADED_IMAGE = {
    0x5B1B31A1u, 0x9562u, 0x11d2u, {0x8Eu, 0x3Fu, 0x00u, 0xA0u, 0xC9u, 0x69u, 0x72u, 0x3Bu}
};

static const EFI_GUID GUID_SIMPLE_FS = {
    0x0964e5b22u, 0x6459u, 0x11d2u, {0x8eu, 0x39u, 0x00u, 0xa0u, 0xc9u, 0x69u, 0x72u, 0x3bu}
};

static const EFI_GUID GUID_FILE_INFO = {
    0x09576e92u, 0x6d3fu, 0x11d2u, {0x8eu, 0x39u, 0x00u, 0xa0u, 0xc9u, 0x69u, 0x72u, 0x3bu}
};

#define BM_MAX_FILE_BYTES (512ull * 1024ull * 1024ull)

static EFI_STATUS read_esp_file_ex(
    EFI_FILE_PROTOCOL * root,
    const uint16_t * path,
    uint64_t * out_phys,
    uint64_t * out_size,
    uint32_t * out_fw_status)
{
    if (out_fw_status) {
        *out_fw_status = BM_FW_IO_ERR;
    }
    EFI_FILE_PROTOCOL * fh = NULL;
    EFI_STATUS st = root->Open(root, &fh, path, EFI_FILE_MODE_READ, 0ull);
    if (st != EFI_SUCCESS || !fh) {
        if (out_fw_status) {
            *out_fw_status = (st == EFI_NOT_FOUND) ? BM_FW_MISSING : BM_FW_IO_ERR;
        }
        return (st != EFI_SUCCESS) ? st : EFI_NOT_FOUND;
    }

    uint8_t info_buf[512];
    uintptr_t info_sz = sizeof(info_buf);
    st = fh->GetInfo(fh, &GUID_FILE_INFO, &info_sz, info_buf);
    if (st != EFI_SUCCESS) {
        fh->Close(fh);
        return st;
    }

    const EFI_FILE_INFO * fi = (const EFI_FILE_INFO *)info_buf;
    uint64_t fsize = fi->FileSize;
    if (fsize == 0ull || fsize > BM_MAX_FILE_BYTES) {
        if (out_fw_status) {
            *out_fw_status = (fsize == 0ull) ? BM_FW_EMPTY : BM_FW_OVERSIZE;
        }
        fh->Close(fh);
        return EFI_BAD_BUFFER_SIZE;
    }

    uint64_t pages = (fsize + BM_PAGE_SIZE - 1ull) / BM_PAGE_SIZE;
    EFI_PHYSICAL_ADDRESS phys = 0;
    st = g_st->BootServices->AllocatePages(AllocateAnyPages, EfiLoaderData, (uintptr_t)pages, &phys);
    if (st != EFI_SUCCESS || phys == 0ull) {
        if (out_fw_status) {
            *out_fw_status = BM_FW_OOM;
        }
        fh->Close(fh);
        return (st != EFI_SUCCESS) ? st : EFI_OUT_OF_RESOURCES;
    }

    uint8_t * dst = (uint8_t *)(uintptr_t)phys;
    uint64_t total = 0ull;
    while (total < fsize) {
        uint64_t rem = fsize - total;
        uintptr_t chunk = (rem > (1024ull * 1024ull)) ? (uintptr_t)(1024u * 1024u) : (uintptr_t)rem;
        uintptr_t got = chunk;
        st = fh->Read(fh, &got, dst + total);
        if (st != EFI_SUCCESS || got == 0u) {
            g_st->BootServices->FreePages(phys, (uintptr_t)pages);
            fh->Close(fh);
            return (st != EFI_SUCCESS) ? st : EFI_DEVICE_ERROR;
        }
        total += (uint64_t)got;
    }

    fh->Close(fh);
    *out_phys = phys;
    *out_size = fsize;
    if (out_fw_status) {
        *out_fw_status = BM_FW_LOADED;
    }
    return EFI_SUCCESS;
}

static EFI_STATUS read_esp_file(
    EFI_FILE_PROTOCOL * root,
    const uint16_t * path,
    uint64_t * out_phys,
    uint64_t * out_size)
{
    return read_esp_file_ex(root, path, out_phys, out_size, NULL);
}

EFI_STATUS bm_read_inputs(EFI_HANDLE image, struct bm_boot * b) {
    if (!g_st || !g_st->BootServices || !b) {
        bm_uart_puts("BM1 ERROR stage=read_inputs_arg code=BM_ERR_ARG\n");
        return EFI_INVALID_PARAMETER;
    }

    EFI_LOADED_IMAGE_PROTOCOL * li = NULL;
    EFI_STATUS st = g_st->BootServices->HandleProtocol(image, &GUID_LOADED_IMAGE, (void **)&li);
    if (st != EFI_SUCCESS || !li || !li->DeviceHandle) {
        bm_uart_puts("BM1 ERROR stage=loaded_image code=BM_ERR_IO\n");
        return (st != EFI_SUCCESS) ? st : EFI_NOT_FOUND;
    }

    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL * sfs = NULL;
    st = g_st->BootServices->HandleProtocol(li->DeviceHandle, &GUID_SIMPLE_FS, (void **)&sfs);
    if (st != EFI_SUCCESS || !sfs) {
        bm_uart_puts("BM1 ERROR stage=simple_fs code=BM_ERR_IO\n");
        return (st != EFI_SUCCESS) ? st : EFI_NOT_FOUND;
    }

    EFI_FILE_PROTOCOL * root = NULL;
    st = sfs->OpenVolume(sfs, &root);
    if (st != EFI_SUCCESS || !root) {
        bm_uart_puts("BM1 ERROR stage=open_volume code=BM_ERR_IO\n");
        return (st != EFI_SUCCESS) ? st : EFI_DEVICE_ERROR;
    }

    static const uint16_t path_model[] = { '\\','M','O','D','E','L','.','G','G','U','F', 0 };
    static const uint16_t path_run[]   = { '\\','R','U','N','.','B','I','N', 0 };
    static const uint16_t path_fw[]    = { '\\','S','A','N','D','R','U','N','E','\\','F','W','\\','G','P','U','.','B','I','N', 0 };

    st = read_esp_file(root, path_model, &b->model_phys, &b->model_size);
    if (st != EFI_SUCCESS) {
        root->Close(root);
        bm_uart_puts("BM1 ERROR stage=read_model code=BM_ERR_IO\n");
        return st;
    }

    st = read_esp_file(root, path_run, &b->run_phys, &b->run_size);
    if (st != EFI_SUCCESS) {
        root->Close(root);
        bm_uart_puts("BM1 ERROR stage=read_run code=BM_ERR_IO\n");
        return st;
    }

    /* Optional GPU firmware blob (ESP:\SANDRUNE\FW\GPU.BIN); missing/invalid blob falls back to SMP CPU */
    b->gpu_fw_status = BM_FW_MISSING;
    if (read_esp_file_ex(root, path_fw, &b->gpu_fw_phys, &b->gpu_fw_size, &b->gpu_fw_status) == EFI_SUCCESS) {
        bm_sha256((const uint8_t *)(uintptr_t)b->gpu_fw_phys, (size_t)b->gpu_fw_size, b->gpu_fw_sha256);
        b->gpu_fw_present = 1u;
    }
    root->Close(root);

    /* Validate GGUF, RUN.BIN, and exact combined arena plan BEFORE ExitBootServices */
    bm_sha256((const uint8_t *)(uintptr_t)b->model_phys, (size_t)b->model_size, b->model_sha256);

    const uintptr_t tmp_pages = 256u; /* 1 MiB scratch validation */
    EFI_PHYSICAL_ADDRESS tmp_phys = 0;
    st = g_st->BootServices->AllocatePages(AllocateAnyPages, EfiLoaderData, tmp_pages, &tmp_phys);
    if (st != EFI_SUCCESS) {
        bm_uart_puts("BM1 ERROR stage=pre_alloc_tmp code=BM_ERR_OOM\n");
        return st;
    }

    struct bm_arena tmp_arena = { (uint8_t *)(uintptr_t)tmp_phys, tmp_pages * BM_PAGE_SIZE, 0u };
    struct bm_model tmp_model;
    int mrc = bm_gguf_open(
        (struct bm_span){ (const uint8_t *)(uintptr_t)b->model_phys, (size_t)b->model_size },
        &tmp_model,
        &tmp_arena);
    if (mrc != BM_OK) {
        g_st->BootServices->FreePages(tmp_phys, tmp_pages);
        bm_uart_puts("BM1 ERROR stage=pre_gguf code=");
        bm_uart_puts(bm_err_name(mrc));
        bm_uart_putc('\n');
        return EFI_LOAD_ERROR;
    }

    struct bm_run tmp_run;
    int rrc = bm_run_parse(
        (struct bm_span){ (const uint8_t *)(uintptr_t)b->run_phys, (size_t)b->run_size },
        b->model_sha256,
        tmp_model.n_ctx_train,
        tmp_model.n_vocab,
        &tmp_run);
    if (rrc != BM_OK) {
        g_st->BootServices->FreePages(tmp_phys, tmp_pages);
        bm_uart_puts("BM1 ERROR stage=pre_run code=");
        bm_uart_puts(bm_err_name(rrc));
        bm_uart_putc('\n');
        return EFI_LOAD_ERROR;
    }

    size_t scratch_need = bm_ctx_scratch_bytes(&tmp_model, tmp_run.n_ctx);
    size_t logits_need = (size_t)tmp_model.n_vocab * sizeof(float);
    size_t meta_need = 1024u * 1024u;
    size_t total_arena = 0;
    if (!bm_checked_add_sz(scratch_need, logits_need, &total_arena) ||
        !bm_checked_add_sz(total_arena, meta_need, &total_arena)) {
        g_st->BootServices->FreePages(tmp_phys, tmp_pages);
        bm_uart_puts("BM1 ERROR stage=arena_size code=BM_ERR_OOM\n");
        return EFI_OUT_OF_RESOURCES;
    }
    g_st->BootServices->FreePages(tmp_phys, tmp_pages);

    size_t arena_pages = (total_arena + BM_PAGE_SIZE - 1u) / BM_PAGE_SIZE;
    EFI_PHYSICAL_ADDRESS arena_phys = 0;
    st = g_st->BootServices->AllocatePages(AllocateAnyPages, EfiLoaderData, arena_pages, &arena_phys);
    if (st != EFI_SUCCESS || arena_phys == 0ull) {
        bm_uart_puts("BM1 ERROR stage=alloc_arena code=BM_ERR_OOM\n");
        return (st != EFI_SUCCESS) ? st : EFI_OUT_OF_RESOURCES;
    }
    b->arena_phys = arena_phys;
    b->arena_size = (uint64_t)arena_pages * BM_PAGE_SIZE;
    return EFI_SUCCESS;
}
