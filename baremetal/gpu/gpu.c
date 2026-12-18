#include "gpu.h"

static inline void gpu_dma_wmb(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("sfence" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("dsb st" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline void gpu_dma_rmb(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("lfence" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("dsb ld" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

static uint16_t rd_le16(const uint8_t * p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

int bm_pci_ecam_window(
    const struct bm_mcfg_entry * seg,
    uint32_t max_buses,
    uint64_t max_phys,
    uint64_t * out_start,
    uint64_t * out_end,
    uint8_t * out_mapped_end_bus)
{
    if (out_start) *out_start = 0ull;
    if (out_end) *out_end = 0ull;
    if (out_mapped_end_bus) *out_mapped_end_bus = 0u;
    if (!seg || max_buses == 0u || seg->base_addr == 0ull ||
        (seg->base_addr & 0xFFFFFull) != 0ull || seg->start_bus > seg->end_bus) {
        return 0;
    }
    uint32_t mapped_end = (uint32_t)seg->end_bus;
    uint32_t cap_end = (uint32_t)seg->start_bus + max_buses - 1u;
    if (mapped_end > cap_end) {
        mapped_end = cap_end;
    }
    /* Per PCI Firmware Spec, MCFG base_addr is bus-0-relative */
    uint64_t start = 0ull;
    uint64_t end = 0ull;
    if (!bm_checked_add_u64(seg->base_addr, (uint64_t)seg->start_bus << 20, &start) ||
        !bm_checked_add_u64(seg->base_addr, ((uint64_t)mapped_end + 1ull) << 20, &end)) {
        return 0;
    }
    if (start >= end || (max_phys != 0ull && end > max_phys)) {
        return 0;
    }
    if (out_start) *out_start = start;
    if (out_end) *out_end = end;
    if (out_mapped_end_bus) *out_mapped_end_bus = (uint8_t)mapped_end;
    return 1;
}

uint64_t bm_pci_ecam_phys(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg)
{
    if (!seg) {
        return 0ull;
    }
    /* Bus-0-relative ECAM formula: base + (bus << 20) + (dev << 15) + (fn << 12) + (reg & 0xFFF) */
    return seg->base_addr
         + ((uint64_t)bus << 20)
         + ((uint64_t)(dev & 0x1Fu) << 15)
         + ((uint64_t)(fn & 0x07u) << 12)
         + (uint64_t)(reg & 0xFFFu);
}

int bm_pci_func_owns_gop(
    uint8_t base_class,
    uint16_t pci_command,
    const uint64_t bar_bases[6],
    const uint8_t bar_is_io[6],
    uint64_t gop_base,
    uint64_t gop_size)
{
    if (gop_base == 0ull) {
        return 0;
    }
    /*
     * Primary rule (no BAR span heuristic): while a live UEFI GOP framebuffer is active,
     * ANY display-class PCI function (class 0x03) with Memory Decode (Command bit 1)
     * enabled is treated as an active display device and must NEVER have Memory Decode
     * cleared or any BAR destructively sized.
     */
    if (base_class == BM_PCI_CLASS_DISPLAY && (pci_command & 0x0002u) != 0u) {
        return 1;
    }
    /* Secondary guard for non-display functions: exact BAR base inside [gop_base, gop_base + gop_span) */
    if (!bar_bases || !bar_is_io) {
        return 0;
    }
    const uint64_t gop_span = (gop_size > 0ull) ? gop_size : BM_PAGE_SIZE;
    for (uint32_t bi = 0u; bi < 6u; ++bi) {
        if (bar_is_io[bi] || bar_bases[bi] == 0ull) {
            continue;
        }
        const uint64_t bb = bar_bases[bi];
        if (bb >= gop_base && (bb - gop_base) < gop_span) {
            return 1;
        }
    }
    return 0;
}

int bm_pci_decode_bar(
    uint32_t bar_lo,
    uint32_t bar_hi,
    uint32_t mask_lo,
    uint32_t mask_hi,
    struct bm_pci_bar * out)
{
    if (!out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (bar_lo == 0u && bar_hi == 0u && mask_lo == 0u) {
        return BM_OK; /* Unimplemented BAR */
    }

    if ((bar_lo & 1u) != 0u) {
        /* I/O space BAR */
        uint32_t m = mask_lo & ~0x3u;
        if (m == 0u) {
            return BM_ERR_PCI;
        }
        uint32_t sz = (~m) + 1u;
        if (sz == 0u || (sz & (sz - 1u)) != 0u) {
            return BM_ERR_PCI;
        }
        out->base = (uint64_t)(bar_lo & ~0x3u);
        out->size = (uint64_t)sz;
        out->is_io = 1u;
        out->is_64bit = 0u;
        out->prefetchable = 0u;
        out->valid = (out->base != 0ull) ? 1u : 0u;
        return BM_OK;
    }

    const uint32_t type = (bar_lo >> 1) & 0x3u;
    out->prefetchable = (bar_lo >> 3) & 1u;
    out->is_io = 0u;

    if (type == 0x2u) {
        /* 64-bit MMIO BAR */
        uint64_t base = ((uint64_t)bar_hi << 32) | (uint64_t)(bar_lo & ~0xFu);
        uint64_t mask = ((uint64_t)mask_hi << 32) | (uint64_t)(mask_lo & ~0xFu);
        if (mask == 0ull || (mask_lo == 0xFFFFFFFFu && mask_hi == 0xFFFFFFFFu)) {
            return BM_ERR_PCI;
        }
        uint64_t sz = (~mask) + 1ull;
        if (sz == 0ull || (sz & (sz - 1ull)) != 0ull) {
            return BM_ERR_PCI;
        }
        out->base = base;
        out->size = sz;
        out->is_64bit = 1u;
        out->valid = (base != 0ull) ? 1u : 0u;
        return BM_OK;
    }
    if (type == 0x0u) {
        /* 32-bit MMIO BAR */
        uint32_t base = bar_lo & ~0xFu;
        uint32_t mask = mask_lo & ~0xFu;
        if (mask == 0u || mask_lo == 0xFFFFFFFFu) {
            return BM_ERR_PCI;
        }
        uint32_t sz = (~mask) + 1u;
        if (sz == 0u || (sz & (sz - 1u)) != 0u) {
            return BM_ERR_PCI;
        }
        out->base = (uint64_t)base;
        out->size = (uint64_t)sz;
        out->is_64bit = 0u;
        out->valid = (base != 0u) ? 1u : 0u;
        return BM_OK;
    }
    return BM_ERR_PCI;
}

uint8_t bm_pci_classify_gpu(uint16_t vendor_id, uint16_t device_id, uint8_t class_code, uint8_t subclass) {
    if (class_code != BM_PCI_CLASS_DISPLAY) {
        return (uint8_t)BM_GPU_NONE;
    }
    /* Subclass 0x00=VGA, 0x02=3D controller, 0x80=Display controller */
    if (subclass != 0x00u && subclass != 0x02u && subclass != 0x80u) {
        return (uint8_t)BM_GPU_NONE;
    }
    if (vendor_id == BM_PCI_VENDOR_AMD) {
        if (device_id == BM_PCI_DEV_VANGOGH || device_id == BM_PCI_DEV_VANGOGH_ALT) {
            return (uint8_t)BM_GPU_AMD_VANGOGH;
        }
        return (uint8_t)BM_GPU_AMD_RDNA;
    }
    if (vendor_id == BM_PCI_VENDOR_NVIDIA) {
        return (uint8_t)BM_GPU_NVIDIA;
    }
    return (uint8_t)BM_GPU_NONE;
}

const char * bm_gpu_kind_name(uint32_t kind) {
    switch (kind) {
        case BM_GPU_AMD_VANGOGH: return "AMD_VANGOGH_RDNA2";
        case BM_GPU_AMD_RDNA:    return "AMD_RDNA";
        case BM_GPU_NVIDIA:      return "NVIDIA_GPU";
        default:                 return "NONE";
    }
}

const char * bm_gpu_fw_status_reason(uint32_t fw_status) {
    switch (fw_status) {
        case BM_FW_MISSING:  return "no_fw";
        case BM_FW_EMPTY:    return "fw_empty";
        case BM_FW_OVERSIZE: return "fw_oversize";
        case BM_FW_OOM:      return "fw_oom";
        case BM_FW_IO_ERR:   return "fw_io_err";
        case BM_FW_LOADED:   return "fw_loaded";
        default:             return "fw_unknown";
    }
}

int bm_gpu_fw_verify(
    const uint8_t * blob,
    size_t len,
    uint16_t expected_vendor,
    uint16_t expected_device,
    const uint8_t * expected_file_sha256,
    struct bm_gpu_fw_header * out_hdr,
    const uint8_t ** out_payload)
{
    if (!blob || !out_hdr || len < BM_GPU_FW_HDR_SIZE) {
        return BM_ERR_TRUNCATED;
    }
    bm_memset(out_hdr, 0, sizeof(*out_hdr));
    if (out_payload) {
        *out_payload = NULL;
    }

    if (expected_file_sha256) {
        uint8_t file_sha[32];
        bm_sha256(blob, len, file_sha);
        if (bm_memcmp(file_sha, expected_file_sha256, 32u) != 0) {
            return BM_ERR_HASH;
        }
    }

    const uint32_t magic = bm_read_le32(blob + 0u);
    const uint32_t ver = bm_read_le32(blob + 4u);
    const uint16_t vendor = rd_le16(blob + 8u);
    const uint16_t device = rd_le16(blob + 10u);
    const uint32_t payload_size = bm_read_le32(blob + 12u);

    if (magic != BM_GPU_FW_MAGIC ||
        (ver != BM_GPU_FW_VERSION && ver != BM_GPU_FW_VERSION_V2)) {
        return BM_ERR_GPU;
    }
    if (payload_size == 0u || (size_t)payload_size != (len - BM_GPU_FW_HDR_SIZE)) {
        return BM_ERR_TRUNCATED;
    }
    if (expected_vendor != 0u && vendor != expected_vendor) {
        return BM_ERR_GPU;
    }
    if (expected_device != 0u && device != 0u && device != expected_device) {
        return BM_ERR_GPU;
    }

    uint8_t actual_sha[32];
    bm_sha256(blob + BM_GPU_FW_HDR_SIZE, (size_t)payload_size, actual_sha);
    if (bm_memcmp(actual_sha, blob + 16u, 32u) != 0) {
        return BM_ERR_HASH;
    }

    out_hdr->magic = magic;
    out_hdr->version = ver;
    out_hdr->vendor_id = vendor;
    out_hdr->device_id = device;
    out_hdr->payload_size = payload_size;
    bm_memcpy(out_hdr->sha256, blob + 16u, 32u);
    if (out_payload) {
        *out_payload = blob + BM_GPU_FW_HDR_SIZE;
    }
    return BM_OK;
}

int bm_gpu_ring_init(
    bm_gpu_ring_t * ring,
    volatile uint32_t * cmd_buf,
    uint32_t capacity,
    volatile uint64_t * fence_mem)
{
    if (!ring || !cmd_buf || !fence_mem || capacity < 4u || (capacity & (capacity - 1u)) != 0u) {
        return BM_ERR_ARG;
    }
    ring->cmd_buf = cmd_buf;
    ring->fence_mem = fence_mem;
    ring->capacity = capacity;
    ring->mask = capacity - 1u;
    ring->wptr = 0u;
    ring->rptr = 0u;
    ring->next_fence = 1ull;
    ring->last_submitted = 0ull;
    for (uint32_t i = 0u; i < capacity; ++i) {
        cmd_buf[i] = 0u;
    }
    *fence_mem = 0ull;
    gpu_dma_wmb();
    return BM_OK;
}

uint32_t bm_gpu_ring_pending(const bm_gpu_ring_t * ring) {
    if (!ring) {
        return 0u;
    }
    return (uint32_t)(ring->wptr - ring->rptr);
}

uint32_t bm_gpu_ring_space(const bm_gpu_ring_t * ring) {
    if (!ring) {
        return 0u;
    }
    uint32_t used = bm_gpu_ring_pending(ring);
    if (used >= ring->capacity) {
        return 0u;
    }
    return ring->capacity - used;
}

int bm_gpu_ring_push(bm_gpu_ring_t * ring, uint32_t dword) {
    if (!ring || !ring->cmd_buf || bm_gpu_ring_space(ring) == 0u) {
        return BM_ERR_OOM;
    }
    ring->cmd_buf[ring->wptr & ring->mask] = dword;
    gpu_dma_wmb();
    ring->wptr += 1u;
    return BM_OK;
}

int bm_gpu_ring_pop(bm_gpu_ring_t * ring, uint32_t * out_dword) {
    if (!ring || !ring->cmd_buf || !out_dword || bm_gpu_ring_pending(ring) == 0u) {
        return BM_ERR_IO;
    }
    gpu_dma_rmb();
    *out_dword = ring->cmd_buf[ring->rptr & ring->mask];
    ring->rptr += 1u;
    return BM_OK;
}

int bm_gpu_ring_submit_fence(bm_gpu_ring_t * ring, uint64_t * out_fence) {
    if (!ring || !ring->cmd_buf || !out_fence || bm_gpu_ring_space(ring) < 3u) {
        return BM_ERR_OOM;
    }
    const uint64_t seq = ring->next_fence++;
    /* Generic 3-dword fence packet: opcode 0xF00DFACE, lo32, hi32 */
    (void)bm_gpu_ring_push(ring, 0xF00DFACEu);
    (void)bm_gpu_ring_push(ring, (uint32_t)(seq & 0xFFFFFFFFull));
    (void)bm_gpu_ring_push(ring, (uint32_t)(seq >> 32));
    ring->last_submitted = seq;
    *out_fence = seq;
    return BM_OK;
}

void bm_gpu_ring_signal_fence(bm_gpu_ring_t * ring, uint64_t fence_val) {
    if (!ring || !ring->fence_mem) {
        return;
    }
    *ring->fence_mem = fence_val;
    gpu_dma_wmb();
}

int bm_gpu_ring_poll_fence(const bm_gpu_ring_t * ring, uint64_t fence_val) {
    if (!ring || !ring->fence_mem || fence_val == 0ull) {
        return 0;
    }
    gpu_dma_rmb();
    return (*ring->fence_mem >= fence_val) ? 1 : 0;
}

#if !(defined(__x86_64__) || defined(_M_X64)) && !defined(BM_HOSTED_TEST)
int bm_pci_scan_ecam(const struct bm_boot * b, struct bm_pci_scan_result * out) {
    (void)b;
    if (!out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));
    return BM_OK;
}

int bm_pci_enable_mmio_busmaster(const struct bm_boot * b, const struct bm_pci_device * dev) {
    (void)b;
    (void)dev;
    return BM_ERR_PCI;
}
#endif

int bm_gpu_probe_and_init(struct bm_boot * b, struct bm_arena * arena, struct bm_gpu_state * out) {
    if (!b || !out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));
    out->fallback_reason = "no_gpu";

    int scan_rc = bm_pci_scan_ecam(b, &out->pci);
    if (scan_rc != BM_OK || !out->pci.scan_ok) {
        out->fallback_reason = "no_ecam";
        return BM_OK; /* Graceful fallback to SMP CPU */
    }

    /* Select highest-priority supported GPU: Steam Deck Van Gogh -> AMD RDNA -> NVIDIA */
    const struct bm_pci_device * best = NULL;
    for (uint32_t i = 0u; i < out->pci.n_devices; ++i) {
        const struct bm_pci_device * d = &out->pci.devices[i];
        if (d->gpu_kind == BM_GPU_NONE) {
            continue;
        }
        if (!best || d->gpu_kind < best->gpu_kind) {
            best = d;
        }
    }

    if (!best) {
        out->fallback_reason = "no_gpu";
        return BM_OK;
    }

    out->selected_gpu_kind = best->gpu_kind;
    out->selected_vendor = best->vendor_id;
    out->selected_device = best->device_id;

    /* Read-only BAR aperture classification for AMD RDNA2 before FW/MMIO checks */
    if (best->vendor_id == BM_PCI_VENDOR_AMD) {
        (void)bm_rdna2_classify_bars(best, &out->rdna2.apertures);
    }

    /* Check firmware availability & SHA-256 validity BEFORE mutating PCI command register or MMIO */
    if (!b->gpu_fw_present || b->gpu_fw_phys == 0ull || b->gpu_fw_size < BM_GPU_FW_HDR_SIZE) {
        if (b->gpu_fw_status != BM_FW_MISSING && b->gpu_fw_status != BM_FW_LOADED) {
            out->fallback_reason = bm_gpu_fw_status_reason(b->gpu_fw_status);
        } else if (b->gpu_fw_present && b->gpu_fw_size < BM_GPU_FW_HDR_SIZE) {
            out->fallback_reason = "fw_truncated";
        } else {
            out->fallback_reason = "no_fw";
        }
        return BM_OK;
    }

    struct bm_gpu_fw_header fw_hdr;
    const uint8_t * fw_payload = NULL;
    int fw_rc = bm_gpu_fw_verify(
        (const uint8_t *)(uintptr_t)b->gpu_fw_phys,
        (size_t)b->gpu_fw_size,
        best->vendor_id,
        best->device_id,
        b->gpu_fw_sha256,
        &fw_hdr,
        &fw_payload);
    if (fw_rc != BM_OK || !fw_payload) {
        out->fallback_reason = "fw_invalid";
        return BM_OK;
    }
    out->fw_verified = 1u;

    /* Find register MMIO BAR (AMD RDNA2 uses BAR5; generic prefers smallest valid non-IO BAR >= 4 KiB) */
    uint64_t mmio_base = 0ull;
    uint64_t mmio_size = 0ull;
    if (out->rdna2.apertures.is_rdna2 && out->rdna2.apertures.mmio_valid) {
        mmio_base = out->rdna2.apertures.mmio_base;
        mmio_size = out->rdna2.apertures.mmio_size;
        if (mmio_size == 0ull && mmio_base != 0ull) {
            /* Active-GOP display devices skip destructive BAR sizing; use aligned conservative window */
            if ((mmio_base & (BM_RDNA2_DEFAULT_MMIO_SIZE - 1ull)) == 0ull) {
                mmio_size = BM_RDNA2_DEFAULT_MMIO_SIZE;
            } else if ((mmio_base & (BM_PAGE_SIZE - 1ull)) == 0ull) {
                mmio_size = BM_PAGE_SIZE;
            }
        }
    } else {
        for (int bi = 0; bi < 6; ++bi) {
            if (!best->bars[bi].valid || best->bars[bi].is_io) {
                continue;
            }
            if (best->bars[bi].size < BM_PAGE_SIZE) {
                continue;
            }
            if (mmio_base == 0ull || best->bars[bi].size < mmio_size) {
                mmio_base = best->bars[bi].base;
                mmio_size = best->bars[bi].size;
            }
        }
    }

    if (mmio_base == 0ull || mmio_size < BM_PAGE_SIZE) {
        out->fallback_reason = "no_mmio_bar";
        return BM_OK;
    }

    /* Cap register aperture mapping to 16 MiB so PT pool stays bounded */
    const uint64_t map_sz = (mmio_size > (16ull * 1024ull * 1024ull))
        ? (16ull * 1024ull * 1024ull)
        : mmio_size;
    if (bm_paging_map_mmio_uc(b, mmio_base, map_sz) != BM_OK) {
        out->fallback_reason = "mmio_map_fail";
        return BM_OK;
    }
    out->mmio_base = mmio_base;
    out->mmio_size = map_sz;
    out->mmio_mapped = 1u;

    if (bm_pci_enable_mmio_busmaster(b, best) != BM_OK) {
        out->fallback_reason = "pci_enable_fail";
        return BM_OK;
    }

    if (arena) {
        if (out->rdna2.apertures.is_rdna2) {
            struct bm_rdna2_mqd * mqd = (struct bm_rdna2_mqd *)bm_arena_alloc(
                arena, sizeof(struct bm_rdna2_mqd), BM_RDNA2_MQD_ALIGN);
            void * eop_buf = bm_arena_alloc(arena, BM_RDNA2_EOP_SIZE, BM_RDNA2_MQD_ALIGN);
            volatile uint32_t * rbuf = (volatile uint32_t *)bm_arena_alloc(
                arena, (size_t)BM_RDNA2_RING_DWORDS * sizeof(uint32_t), 4096u);
            volatile uint64_t * fmem = (volatile uint64_t *)bm_arena_alloc(
                arena, sizeof(uint64_t), 64u);
            volatile uint64_t * rptr_mem = (volatile uint64_t *)bm_arena_alloc(
                arena, sizeof(uint64_t), 64u);
            volatile uint64_t * wptr_mem = (volatile uint64_t *)bm_arena_alloc(
                arena, sizeof(uint64_t), 64u);

            if (!mqd || !eop_buf || !rbuf || !fmem || !rptr_mem || !wptr_mem) {
                out->fallback_reason = "ring_oom";
                return BM_OK;
            }
            bm_memset(eop_buf, 0, BM_RDNA2_EOP_SIZE);
            *rptr_mem = 0ull;
            *wptr_mem = 0ull;

            if (bm_gpu_ring_init(&out->ring, rbuf, BM_RDNA2_RING_DWORDS, fmem) != BM_OK) {
                out->fallback_reason = "ring_init_fail";
                return BM_OK;
            }

            struct bm_rdna2_mqd_config mqd_cfg;
            bm_memset(&mqd_cfg, 0, sizeof(mqd_cfg));
            mqd_cfg.mqd_gpu_va = (uint64_t)(uintptr_t)mqd;
            mqd_cfg.ring_gpu_va = (uint64_t)(uintptr_t)rbuf;
            mqd_cfg.ring_size_bytes = BM_RDNA2_RING_DWORDS * (uint32_t)sizeof(uint32_t);
            mqd_cfg.rptr_report_gpu_va = (uint64_t)(uintptr_t)rptr_mem;
            mqd_cfg.wptr_poll_gpu_va = (uint64_t)(uintptr_t)wptr_mem;
            mqd_cfg.eop_gpu_va = (uint64_t)(uintptr_t)eop_buf;
            mqd_cfg.eop_size_bytes = BM_RDNA2_EOP_SIZE;
            mqd_cfg.doorbell_offset = 0u;
            mqd_cfg.use_doorbell = out->rdna2.apertures.doorbell_valid ? 1u : 0u;
            mqd_cfg.vmid = 0u;
            mqd_cfg.active = 0u; /* Staged only until PSP/RLC/MEC microcode bring-up */
            mqd_cfg.unord_dispatch = 1u;
            mqd_cfg.endian_swap = 0u;

            if (bm_rdna2_mqd_init(mqd, &mqd_cfg) != BM_OK) {
                out->fallback_reason = "rdna2_mqd_init_fail";
                return BM_OK;
            }

            /* Stage and verify PM4 compute smoke dispatch (noop s_endpgm + EOP fence) */
            struct bm_rdna2_dispatch_desc smoke;
            bm_memset(&smoke, 0, sizeof(smoke));
            smoke.shader_gpu_va = (uint64_t)(uintptr_t)bm_rdna2_shader_noop_fence;
            smoke.rsrc1 = BM_RDNA2_RSRC1_VGPRS(0u) |
                          BM_RDNA2_RSRC1_SGPRS(0u) |
                          BM_RDNA2_RSRC1_DX10_CLAMP |
                          BM_RDNA2_RSRC1_MEM_ORDERED |
                          BM_RDNA2_RSRC1_FWD_PROGRESS;
            smoke.rsrc2 = BM_RDNA2_RSRC2_USER_SGPR(0u);
            smoke.rsrc3 = 0u;
            smoke.num_thread_x = 32u;
            smoke.num_thread_y = 1u;
            smoke.num_thread_z = 1u;
            smoke.grid_x = 1u;
            smoke.grid_y = 1u;
            smoke.grid_z = 1u;
            smoke.dispatch_initiator = BM_RDNA2_COMPUTE_SHADER_EN | BM_RDNA2_CS_W32_EN;
            smoke.gcr_cntl = BM_RDNA2_GCR_COMPUTE_SYNC;
            smoke.n_user_data = 0u;
            smoke.fence_gpu_va = (uint64_t)(uintptr_t)fmem;
            smoke.fence_val = 1ull;

            if (bm_rdna2_emit_compute_dispatch(&out->ring, &smoke) != BM_OK) {
                out->fallback_reason = "rdna2_pm4_smoke_fail";
                return BM_OK;
            }

            out->rdna2.mqd_phys = (uint64_t)(uintptr_t)mqd;
            out->rdna2.rptr_phys = (uint64_t)(uintptr_t)rptr_mem;
            out->rdna2.wptr_phys = (uint64_t)(uintptr_t)wptr_mem;
            out->rdna2.mqd_ready = 1u;
            out->rdna2.pm4_ring_ready = 1u;
            out->rdna2.smoke_packets = 7u; /* 4x SET_SH_REG + ACQUIRE_MEM + DISPATCH_DIRECT + RELEASE_MEM */
            out->rdna2.smoke_dwords = bm_gpu_ring_pending(&out->ring);

            if (fw_hdr.version == BM_GPU_FW_VERSION_V2) {
                struct bm_rdna2_fw_bundle bundle;
                if (bm_rdna2_psp_parse_bundle(fw_payload, (size_t)fw_hdr.payload_size, &bundle) != BM_OK) {
                    out->fallback_reason = "rdna2_psp_bundle_invalid";
                    return BM_OK;
                }

                struct bm_psp_rb_frame * psp_frames = (struct bm_psp_rb_frame *)bm_arena_alloc(
                    arena, (size_t)BM_PSP_RING_FRAMES * sizeof(struct bm_psp_rb_frame), BM_PSP_RING_ALIGN);
                struct bm_psp_cmd_buf * psp_cmds = (struct bm_psp_cmd_buf *)bm_arena_alloc(
                    arena, (size_t)BM_PSP_MAX_STAGED_CMDS * sizeof(struct bm_psp_cmd_buf), BM_PSP_CMD_ALIGN);
                volatile uint32_t * psp_fence = (volatile uint32_t *)bm_arena_alloc(
                    arena, sizeof(uint32_t), 64u);
                if (!psp_frames || !psp_cmds || !psp_fence) {
                    out->fallback_reason = "rdna2_psp_ring_oom";
                    return BM_OK;
                }

                struct bm_psp_ring psp_ring;
                if (bm_rdna2_psp_ring_init(&psp_ring, psp_frames, BM_PSP_RING_FRAMES, psp_fence) != BM_OK) {
                    out->fallback_reason = "rdna2_psp_ring_init_fail";
                    return BM_OK;
                }

                /* Stage TMR descriptor aligned to 1 MiB using VRAM aperture base (or arena base) */
                uint64_t tmr_phys = out->rdna2.apertures.vram_valid
                    ? ((out->rdna2.apertures.vram_base + (uint64_t)(BM_PSP_TMR_ALIGN - 1u)) & ~((uint64_t)(BM_PSP_TMR_ALIGN - 1u)))
                    : 0x01000000ull;
                if (tmr_phys == 0ull) {
                    tmr_phys = 0x01000000ull;
                }

                uint32_t staged_cmds = 0u;
                if (bm_rdna2_psp_stage_bringup(
                        &psp_ring,
                        psp_cmds,
                        BM_PSP_MAX_STAGED_CMDS,
                        &bundle,
                        tmr_phys,
                        BM_PSP_TMR_DEFAULT_BYTES,
                        &staged_cmds) != BM_OK) {
                    out->fallback_reason = "rdna2_psp_stage_fail";
                    return BM_OK;
                }

                out->rdna2.psp_ring_phys = (uint64_t)(uintptr_t)psp_frames;
                out->rdna2.psp_tmr_phys = tmr_phys;
                out->rdna2.psp_bundle_verified = 1u;
                out->rdna2.psp_components = bundle.n_entries;
                out->rdna2.psp_cmds_staged = staged_cmds;
                out->rdna2.psp_ring_ready = 1u;

                /* Honest gating: never claim gpu_ready without live silicon PSP + MEC EOP fence */
                out->gpu_ready = 0u;
                out->fallback_reason = "rdna2_psp_v2_staged_hw_fence_pending";
                return BM_OK;
            }

            /* Honest gating: never claim gpu_ready without live PSP/RLC/MEC hardware fence round-trip */
            out->gpu_ready = 0u;
            out->fallback_reason = "rdna2_pm4_staged_psp_bringup_pending";
            return BM_OK;
        }

        volatile uint32_t * rbuf = (volatile uint32_t *)bm_arena_alloc(arena, 256u * sizeof(uint32_t), 4096u);
        volatile uint64_t * fmem = (volatile uint64_t *)bm_arena_alloc(arena, sizeof(uint64_t), 64u);
        if (rbuf && fmem && bm_gpu_ring_init(&out->ring, rbuf, 256u, fmem) == BM_OK) {
            /* Phase 3 does not claim full GPU compute shader dispatch without hardware PSP/PM4 bring-up */
            out->gpu_ready = 0u;
            out->fallback_reason = "fw_staged_cpu_fallback";
            return BM_OK;
        }
    }

    out->fallback_reason = "ring_oom";
    return BM_OK;
}
