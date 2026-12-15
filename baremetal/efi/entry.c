#include "efi.h"

EFI_SYSTEM_TABLE * g_st = NULL;

void bm_setup_sys_tables(struct bm_boot * b);
#if defined(__x86_64__) || defined(_M_X64)
int bm_smp_prepare_trampoline(const struct bm_boot * b);
#endif

static const EFI_GUID GUID_LOADED_IMAGE = {
    0x5B1B31A1u, 0x9562u, 0x11d2u, {0x8Eu, 0x3Fu, 0x00u, 0xA0u, 0xC9u, 0x69u, 0x72u, 0x3Bu}
};

static const EFI_GUID GUID_ACPI_20 = {
    0x8868e871u, 0xe4f1u, 0x11d3u, {0xbcu, 0x22u, 0x00u, 0x80u, 0xc7u, 0x3cu, 0x88u, 0x81u}
};

static const EFI_GUID GUID_ACPI_10 = {
    0xeb9d2d30u, 0x2d88u, 0x11d3u, {0x9au, 0x16u, 0x00u, 0x90u, 0x27u, 0x3fu, 0xc1u, 0x4du}
};

#if defined(__aarch64__) || defined(_M_ARM64)
static const EFI_GUID GUID_FDT = {
    0xb1b621d5u, 0xf19cu, 0x41a5u, {0x83u, 0x0bu, 0xd9u, 0x15u, 0x2cu, 0x69u, 0xaau, 0xe0u}
};

static uint64_t find_fdt_table(const EFI_SYSTEM_TABLE * st) {
    if (!st || !st->ConfigurationTable || st->NumberOfTableEntries == 0u) {
        return 0ull;
    }
    const EFI_CONFIGURATION_TABLE * tbl = (const EFI_CONFIGURATION_TABLE *)st->ConfigurationTable;
    const uintptr_t n = (st->NumberOfTableEntries > 4096u) ? 4096u : st->NumberOfTableEntries;
    for (uintptr_t i = 0; i < n; ++i) {
        if (bm_memcmp(&tbl[i].VendorGuid, &GUID_FDT, sizeof(EFI_GUID)) == 0 && tbl[i].VendorTable) {
            return (uint64_t)(uintptr_t)tbl[i].VendorTable;
        }
    }
    return 0ull;
}
#endif

static uint64_t find_acpi_rsdp(const EFI_SYSTEM_TABLE * st) {
    if (!st || !st->ConfigurationTable || st->NumberOfTableEntries == 0u) {
        return 0ull;
    }
    const EFI_CONFIGURATION_TABLE * tbl = (const EFI_CONFIGURATION_TABLE *)st->ConfigurationTable;
    uint64_t rsdp1 = 0ull;
    const uintptr_t n = (st->NumberOfTableEntries > 4096u) ? 4096u : st->NumberOfTableEntries;
    for (uintptr_t i = 0; i < n; ++i) {
        if (bm_memcmp(&tbl[i].VendorGuid, &GUID_ACPI_20, sizeof(EFI_GUID)) == 0 && tbl[i].VendorTable) {
            return (uint64_t)(uintptr_t)tbl[i].VendorTable;
        }
        if (bm_memcmp(&tbl[i].VendorGuid, &GUID_ACPI_10, sizeof(EFI_GUID)) == 0 && tbl[i].VendorTable) {
            rsdp1 = (uint64_t)(uintptr_t)tbl[i].VendorTable;
        }
    }
    return rsdp1;
}

/* Referenced relocated pointer in boot descriptor */
static const uint32_t g_reloc_sentinel = 0x5352424Du;
static const void * const g_reloc_ptr = &g_reloc_sentinel;
static struct bm_boot g_boot;
static uint8_t g_memmap_slack[256u * 1024u];

#define PE_SCN_MEM_EXECUTE 0x20000000u
#define PE_SCN_MEM_WRITE   0x80000000u

static int parse_pe_sections(uint64_t image_base, uint64_t image_size, struct bm_boot * b) {
    const uint8_t * base = (const uint8_t *)(uintptr_t)image_base;
    if (!base || image_size < 0x200u || base[0] != 'M' || base[1] != 'Z') {
        return 0;
    }
    uint32_t lfanew = 0;
    bm_memcpy(&lfanew, base + 0x3Cu, 4);
    if (lfanew > image_size - 24u) {
        return 0;
    }
    if (base[lfanew] != 'P' || base[lfanew + 1u] != 'E' || base[lfanew + 2u] != 0 || base[lfanew + 3u] != 0) {
        return 0;
    }
    uint16_t num_sections = 0, opt_size = 0;
    bm_memcpy(&num_sections, base + lfanew + 6u, 2);
    bm_memcpy(&opt_size, base + lfanew + 20u, 2);
    uint64_t sec_off = (uint64_t)lfanew + 24ull + (uint64_t)opt_size;
    uint64_t sec_end = 0;
    if (!bm_checked_add_u64(sec_off, (uint64_t)num_sections * 40ull, &sec_end) || sec_end > image_size) {
        return 0;
    }

    b->image_base = image_base;
    b->image_size = image_size;
    b->text_start = UINT64_MAX;
    b->text_end = 0;
    b->rodata_start = UINT64_MAX;
    b->rodata_end = 0;
    b->data_start = UINT64_MAX;
    b->data_end = 0;
    b->num_sections = 0u;

    if (num_sections > BM_MAX_PE_SECTIONS) {
        return 0;
    }

    for (uint16_t i = 0; i < num_sections; ++i) {
        const uint8_t * sh = base + sec_off + (size_t)i * 40u;
        uint32_t vsize = 0, vaddr = 0, chars = 0;
        bm_memcpy(&vsize, sh + 8u, 4);
        bm_memcpy(&vaddr, sh + 12u, 4);
        bm_memcpy(&chars, sh + 36u, 4);

        if ((chars & PE_SCN_MEM_EXECUTE) && (chars & PE_SCN_MEM_WRITE)) {
            return 0; /* W+X section forbidden */
        }
        if (vsize == 0u) continue;
        uint64_t s0 = (image_base + (uint64_t)vaddr) & ~(BM_PAGE_SIZE - 1ull);
        uint64_t s1 = (image_base + (uint64_t)vaddr + (uint64_t)vsize + BM_PAGE_SIZE - 1ull) & ~(BM_PAGE_SIZE - 1ull);
        if (s1 > image_base + image_size) {
            s1 = (image_base + image_size + BM_PAGE_SIZE - 1ull) & ~(BM_PAGE_SIZE - 1ull);
        }

        uint32_t perm = BM_SEC_RO_NX;
        if (chars & PE_SCN_MEM_EXECUTE) {
            perm = BM_SEC_RX;
            if (s0 < b->text_start) b->text_start = s0;
            if (s1 > b->text_end) b->text_end = s1;
        } else if (chars & PE_SCN_MEM_WRITE) {
            perm = BM_SEC_RW_NX;
            if (s0 < b->data_start) b->data_start = s0;
            if (s1 > b->data_end) b->data_end = s1;
        } else {
            perm = BM_SEC_RO_NX;
            if (b->rodata_start == UINT64_MAX) {
                b->rodata_start = s0;
                b->rodata_end = s1;
            }
        }
        b->sections[b->num_sections].start = s0;
        b->sections[b->num_sections].end = s1;
        b->sections[b->num_sections].perm = perm;
        b->sections[b->num_sections].pad = 0u;
        ++b->num_sections;
    }
    if (b->text_start >= b->text_end) return 0;
    if (b->rodata_start == UINT64_MAX) { b->rodata_start = 0; b->rodata_end = 0; }
    if (b->data_start == UINT64_MAX) { b->data_start = 0; b->data_end = 0; }
    return 1;
}

EFI_STATUS bm_exit_boot_with_ops(
    EFI_HANDLE image,
    struct bm_boot * b,
    uint8_t * map_buf,
    size_t map_cap,
    bm_get_mem_map_fn get_map_fn,
    bm_exit_boot_fn exit_fn,
    uint32_t max_retries)
{
    if (!b || !map_buf || map_cap < 4096u || !get_map_fn || !exit_fn) {
        return EFI_INVALID_PARAMETER;
    }
    b->ebs_retries = 0u;
    for (uint32_t attempt = 0u; attempt <= max_retries; ++attempt) {
        uintptr_t msize = map_cap;
        uintptr_t mkey = 0u;
        uintptr_t dsize = 0u;
        uint32_t dver = 0u;
        EFI_STATUS st = get_map_fn(&msize, (EFI_MEMORY_DESCRIPTOR *)map_buf, &mkey, &dsize, &dver);
        if (st != EFI_SUCCESS) {
            return st;
        }
        if (dsize < sizeof(EFI_MEMORY_DESCRIPTOR) || msize == 0u) {
            return EFI_BAD_BUFFER_SIZE;
        }
        b->memmap.map_phys = (uint64_t)(uintptr_t)map_buf;
        b->memmap.map_size = (uint64_t)msize;
        b->memmap.desc_size = (uint64_t)dsize;
        b->memmap.desc_version = dver;
        b->memmap.map_key = (uint32_t)mkey;

        st = exit_fn(image, mkey);
        if (st == EFI_SUCCESS) {
            return EFI_SUCCESS;
        }
        if (st != EFI_INVALID_PARAMETER) {
            return st;
        }
        ++b->ebs_retries;
    }
    return EFI_ABORTED;
}

EFI_STATUS bm_exit_boot(EFI_HANDLE image, struct bm_boot * b) {
    if (!g_st || !g_st->BootServices) {
        return EFI_INVALID_PARAMETER;
    }
    return bm_exit_boot_with_ops(
        image,
        b,
        g_memmap_slack,
        sizeof(g_memmap_slack),
        g_st->BootServices->GetMemoryMap,
        g_st->BootServices->ExitBootServices,
        8u);
}

static EFI_STATUS alloc_loader_pages(uintptr_t pages, uint64_t * out_phys) {
    EFI_PHYSICAL_ADDRESS phys = 0;
    EFI_STATUS st = g_st->BootServices->AllocatePages(AllocateAnyPages, EfiLoaderData, pages, &phys);
    if (st != EFI_SUCCESS || phys == 0ull) {
        return (st != EFI_SUCCESS) ? st : EFI_OUT_OF_RESOURCES;
    }
    bm_memset((void *)(uintptr_t)phys, 0, pages * BM_PAGE_SIZE);
    *out_phys = (uint64_t)phys;
    return EFI_SUCCESS;
}

#if defined(__x86_64__) || defined(_M_X64)
static EFI_STATUS alloc_loader_pages_below(uintptr_t pages, uint64_t max_addr, uint64_t * out_phys) {
    EFI_PHYSICAL_ADDRESS phys = max_addr;
    EFI_STATUS st = g_st->BootServices->AllocatePages(AllocateMaxAddress, EfiLoaderData, pages, &phys);
    if (st != EFI_SUCCESS || phys == 0ull || phys > max_addr) {
        return (st != EFI_SUCCESS) ? st : EFI_OUT_OF_RESOURCES;
    }
    bm_memset((void *)(uintptr_t)phys, 0, pages * BM_PAGE_SIZE);
    *out_phys = (uint64_t)phys;
    return EFI_SUCCESS;
}
#endif

static void ci_fail_pre_ebs(const char * stage, int err) {
    bm_uart_puts("BM1 ERROR stage=");
    bm_uart_puts(stage);
    bm_uart_puts(" code=");
    bm_uart_puts(bm_err_name(err));
    bm_uart_putc('\n');
#ifdef BM_CI
    bm_ci_exit(0x21u);
#endif
}

EFI_STATUS EFIAPI efi_main(EFI_HANDLE image, EFI_SYSTEM_TABLE * st) {
    g_st = st;
    bm_memset(&g_boot, 0, sizeof(g_boot));

#if defined(__aarch64__) || defined(_M_ARM64)
    if (st) {
        g_boot.rsdp_phys = find_acpi_rsdp(st);
        g_boot.fdt_phys = find_fdt_table(st);
        (void)bm_arm64_discover_topology(g_boot.rsdp_phys, g_boot.fdt_phys, &g_boot.arm64);
        bm_uart_set_base(g_boot.arm64.uart_phys);
    }
#endif
    bm_uart_init();

    if (!st || !st->BootServices) {
        ci_fail_pre_ebs("systable", BM_ERR_ARG);
        return EFI_INVALID_PARAMETER;
    }

    g_boot.magic = BM_BOOT_MAGIC;
    g_boot.version = BM_BOOT_VERSION;
    g_boot.reloc_self = g_reloc_ptr;
#ifdef BM_CI
    g_boot.ci_mode = 1u;
#else
    g_boot.ci_mode = 0u;
#endif
#ifdef BM_TARGET_STEAMDECK
    g_boot.target_steamdeck = 1u;
#else
    g_boot.target_steamdeck = 0u;
#endif

    EFI_LOADED_IMAGE_PROTOCOL * li = NULL;
    EFI_STATUS status = st->BootServices->HandleProtocol(image, &GUID_LOADED_IMAGE, (void **)&li);
    if (status != EFI_SUCCESS || !li || !parse_pe_sections((uint64_t)(uintptr_t)li->ImageBase, li->ImageSize, &g_boot)) {
        ci_fail_pre_ebs("pe_sections", BM_ERR_ARG);
        return EFI_LOAD_ERROR;
    }

    status = bm_read_inputs(image, &g_boot);
    if (status != EFI_SUCCESS) {
        /* bm_read_inputs already emitted the specific BM1 ERROR record */
#ifdef BM_CI
        bm_ci_exit(0x21u);
#endif
        return status;
    }

    status = bm_capture_gop(&g_boot);
    if (status != EFI_SUCCESS) {
        ci_fail_pre_ebs("capture_gop", BM_ERR_GOP);
        return status;
    }

    /* Private guarded stacks (1 guard + N usable pages), GDT/TSS/IDT, PT pool, 2M large-leaf test */
    uint64_t stack_region = 0, ist_region = 0, tbl_phys = 0, pt_phys = 0, ll_region = 0;
    const uintptr_t stack_pages = 16u; /* 64 KiB */
    const uintptr_t ist_pages = 4u;    /* 16 KiB */
    const uintptr_t pt_pages = 512u;   /* 2 MiB */
    const uintptr_t ll_pages = 1024u;  /* 4 MiB so at least one 2 MiB aligned window fits inside */

    EFI_STATUS pt_st = EFI_OUT_OF_RESOURCES;
#if defined(__x86_64__) || defined(_M_X64)
    /* Keep page tables below 4 GiB so 32-bit AP trampoline can load CR3 */
    pt_st = alloc_loader_pages_below(pt_pages, 0xFFFFF000ull, &pt_phys);
    if (pt_st != EFI_SUCCESS) {
        pt_st = alloc_loader_pages(pt_pages, &pt_phys);
    }
#else
    pt_st = alloc_loader_pages(pt_pages, &pt_phys);
#endif

    if (alloc_loader_pages(1u + stack_pages, &stack_region) != EFI_SUCCESS ||
        alloc_loader_pages(1u + ist_pages, &ist_region) != EFI_SUCCESS ||
        alloc_loader_pages(1u, &tbl_phys) != EFI_SUCCESS ||
        pt_st != EFI_SUCCESS ||
        alloc_loader_pages(ll_pages, &ll_region) != EFI_SUCCESS) {
        ci_fail_pre_ebs("alloc_sys", BM_ERR_OOM);
        return EFI_OUT_OF_RESOURCES;
    }

    g_boot.stack_guard_phys = stack_region;
    g_boot.stack_base_phys  = stack_region + BM_PAGE_SIZE;
    g_boot.stack_top        = g_boot.stack_base_phys + stack_pages * BM_PAGE_SIZE;

    g_boot.ist_guard_phys   = ist_region;
    g_boot.ist_base_phys    = ist_region + BM_PAGE_SIZE;
    g_boot.ist_top          = g_boot.ist_base_phys + ist_pages * BM_PAGE_SIZE;

    g_boot.gdt_tss_idt_phys = tbl_phys;
    g_boot.pt_phys          = pt_phys;
    g_boot.pt_pages         = pt_pages;

    uint64_t ll_aligned = (ll_region + BM_LARGE_PAGE_SIZE - 1ull) & ~(BM_LARGE_PAGE_SIZE - 1ull);
    g_boot.large_leaf_test_phys = ll_aligned;
    g_boot.large_leaf_test_size = BM_LARGE_PAGE_SIZE;

#if defined(__x86_64__) || defined(_M_X64)
    g_boot.rsdp_phys = find_acpi_rsdp(st);
    (void)bm_acpi_discover_mcfg(g_boot.rsdp_phys, &g_boot.mcfg);
    if (bm_acpi_discover_madt(g_boot.rsdp_phys, &g_boot.madt) == BM_OK &&
        g_boot.madt.n_cpus > 1u &&
        pt_phys < 0x100000000ull) {
        uint64_t tramp = 0ull;
        if (alloc_loader_pages_below(1u, 0x9F000ull, &tramp) == EFI_SUCCESS &&
            tramp >= BM_PAGE_SIZE && tramp < 0x100000ull) {
            g_boot.trampoline_phys = tramp;
            uint32_t want_aps = g_boot.madt.n_cpus - 1u;
            if (want_aps > BM_MAX_CPUS - 1u) {
                want_aps = BM_MAX_CPUS - 1u;
            }
            const uintptr_t ap_stack_pages = 4u; /* 16 KiB per AP */
            const uintptr_t ap_ist_pages = 2u;   /* 8 KiB per AP */
            uint32_t allocated = 0u;
            for (uint32_t a = 0; a < want_aps; ++a) {
                uint64_t ap_stk = 0ull, ap_ist = 0ull, ap_tbl = 0ull;
                if (alloc_loader_pages(1u + ap_stack_pages, &ap_stk) != EFI_SUCCESS ||
                    alloc_loader_pages(1u + ap_ist_pages, &ap_ist) != EFI_SUCCESS ||
                    alloc_loader_pages(1u, &ap_tbl) != EFI_SUCCESS) {
                    break;
                }
                struct bm_ap_mem * am = &g_boot.ap_mem[allocated];
                am->stack_guard_phys = ap_stk;
                am->stack_base_phys  = ap_stk + BM_PAGE_SIZE;
                am->stack_top        = am->stack_base_phys + ap_stack_pages * BM_PAGE_SIZE;
                am->ist_guard_phys   = ap_ist;
                am->ist_base_phys    = ap_ist + BM_PAGE_SIZE;
                am->ist_top          = am->ist_base_phys + ap_ist_pages * BM_PAGE_SIZE;
                am->sys_tables_phys  = ap_tbl;
                ++allocated;
            }
            if (allocated > 0u) {
                g_boot.n_ap_mem = allocated;
                g_boot.smp_enabled = 1u;
            }
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (g_boot.arm64.n_cpus > 1u) {
        uint32_t want_aps = g_boot.arm64.n_cpus - 1u;
        if (want_aps > BM_MAX_CPUS - 1u) {
            want_aps = BM_MAX_CPUS - 1u;
        }
        const uintptr_t ap_stack_pages = 4u; /* 16 KiB per AP */
        uint32_t allocated = 0u;
        for (uint32_t a = 0; a < want_aps; ++a) {
            uint64_t ap_stk = 0ull;
            if (alloc_loader_pages(1u + ap_stack_pages, &ap_stk) != EFI_SUCCESS) {
                break;
            }
            struct bm_ap_mem * am = &g_boot.ap_mem[allocated];
            am->stack_guard_phys = ap_stk;
            am->stack_base_phys  = ap_stk + BM_PAGE_SIZE;
            am->stack_top        = am->stack_base_phys + ap_stack_pages * BM_PAGE_SIZE;
            am->ist_guard_phys   = ap_stk; /* Guard page checked uniformly */
            am->ist_base_phys    = am->stack_base_phys;
            am->ist_top          = am->stack_top;
            am->sys_tables_phys  = 0ull;
            ++allocated;
        }
        if (allocated > 0u) {
            g_boot.n_ap_mem = allocated;
            g_boot.smp_enabled = 1u;
        }
    }
#endif

    /* Disable firmware watchdog before taking final memory map */
    st->BootServices->SetWatchdogTimer(0u, 0ull, 0u, NULL);

    status = bm_exit_boot(image, &g_boot);
    if (status != EFI_SUCCESS) {
        /* No EFI console/protocol calls allowed after ExitBootServices attempt */
        bm_uart_puts("BM1 ERROR stage=exit_boot code=BM_ERR_EBS\n");
#ifdef BM_CI
        bm_ci_exit(0x21u);
#endif
        bm_halt_forever();
    }

    /* Discard firmware interfaces completely */
    g_st = NULL;
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("cli; cld");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("msr daifset, #0xf" ::: "memory");
#endif

    g_boot.cpu_features = bm_cpu_init_simd();
    bm_setup_sys_tables(&g_boot);

    int mmu_rc = bm_paging_build_and_verify(&g_boot);
    if (mmu_rc != BM_OK) {
        bm_uart_puts("BM1 ERROR stage=paging code=BM_ERR_MMU\n");
#ifdef BM_CI
        bm_ci_exit(0x21u);
#endif
        bm_halt_forever();
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (g_boot.smp_enabled && bm_smp_prepare_trampoline(&g_boot) != BM_OK) {
        g_boot.smp_enabled = 0u;
    }
#endif

    bm_enter(&g_boot);
}
