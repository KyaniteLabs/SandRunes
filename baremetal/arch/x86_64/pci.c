#include "../gpu/gpu.h"

#ifdef BM_HOSTED_TEST
static int g_pci_test_drop_cmd_write = 0;

void bm_pci_test_set_drop_cmd_write(int drop) {
    g_pci_test_drop_cmd_write = drop;
}
#endif

static inline uint32_t ecam_read32(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg)
{
    volatile uint32_t * p = (volatile uint32_t *)(uintptr_t)bm_pci_ecam_phys(seg, bus, dev, fn, (uint16_t)(reg & 0xFFCu));
    return *p;
}

static inline void ecam_write32(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg,
    uint32_t val)
{
    volatile uint32_t * p = (volatile uint32_t *)(uintptr_t)bm_pci_ecam_phys(seg, bus, dev, fn, (uint16_t)(reg & 0xFFCu));
    *p = val;
    (void)*p; /* flush posted MMIO write */
}

static inline uint16_t ecam_read16(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg)
{
    volatile uint16_t * p = (volatile uint16_t *)(uintptr_t)bm_pci_ecam_phys(seg, bus, dev, fn, (uint16_t)(reg & 0xFFEu));
    return *p;
}

static inline void ecam_write16(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg,
    uint16_t val)
{
#ifdef BM_HOSTED_TEST
    if (g_pci_test_drop_cmd_write && (reg & 0xFFEu) == 0x04u) {
        return;
    }
#endif
    volatile uint16_t * p = (volatile uint16_t *)(uintptr_t)bm_pci_ecam_phys(seg, bus, dev, fn, (uint16_t)(reg & 0xFFEu));
    *p = val;
    (void)*p; /* flush posted MMIO write */
}

static void probe_type0_bars(
    const struct bm_boot * b,
    const struct bm_mcfg_entry * seg,
    struct bm_pci_device * d)
{
    /* Pass 1 (read-only): read all 6 BARs first so we detect if ANY BAR owns the live GOP framebuffer */
    uint32_t raw_lo[6] = {0, 0, 0, 0, 0, 0};
    uint32_t raw_hi[6] = {0, 0, 0, 0, 0, 0};
    uint64_t bar_bases[6] = {0, 0, 0, 0, 0, 0};
    uint8_t  bar_is_io[6] = {0, 0, 0, 0, 0, 0};
    uint8_t  bar_is_64[6] = {0, 0, 0, 0, 0, 0};

    for (uint32_t bi = 0u; bi < 6u; ++bi) {
        uint16_t off = (uint16_t)(0x10u + bi * 4u);
        uint32_t lo = ecam_read32(seg, d->bus, d->dev, d->fn, off);
        if (lo == 0u || lo == 0xFFFFFFFFu) {
            continue;
        }
        const int is_io = ((lo & 1u) != 0u);
        const int is_64 = (!is_io && (((lo >> 1) & 3u) == 2u) && (bi + 1u < 6u));
        uint32_t hi = is_64 ? ecam_read32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u)) : 0u;

        raw_lo[bi] = lo;
        raw_hi[bi] = hi;
        bar_is_io[bi] = (uint8_t)is_io;
        bar_is_64[bi] = (uint8_t)is_64;
        bar_bases[bi] = is_io
            ? (uint64_t)(lo & ~0x3u)
            : (is_64 ? (((uint64_t)hi << 32) | (uint64_t)(lo & ~0xFu)) : (uint64_t)(lo & ~0xFu));

        if (is_64) {
            ++bi;
        }
    }

    /*
     * Never clear PCI Command Memory Decode on ANY PCI function that owns the active
     * UEFI GOP display framebuffer -- even for a different BAR on that same function.
     * Use 16-bit Command reads/writes so W1C Status bits at offset 0x06..0x07 are never cleared.
     */
    const uint16_t orig_cmd = ecam_read16(seg, d->bus, d->dev, d->fn, 0x04u);
    const int is_active_gop_func = bm_pci_func_owns_gop(
        d->class_code, orig_cmd, bar_bases, bar_is_io,
        b ? b->gop.fb_phys : 0ull, b ? b->gop.fb_size : 0ull);
    const int allow_sizing = (d->gpu_kind != BM_GPU_NONE) && !is_active_gop_func;

    for (uint32_t bi = 0u; bi < 6u; ++bi) {
        if (raw_lo[bi] == 0u) {
            continue;
        }
        uint16_t off = (uint16_t)(0x10u + bi * 4u);
        const uint32_t lo = raw_lo[bi];
        const uint32_t hi = raw_hi[bi];
        const int is_io = bar_is_io[bi] != 0u;
        const int is_64 = bar_is_64[bi] != 0u;

        if (allow_sizing && !is_io) {
            const uint16_t cmd_off = (uint16_t)(orig_cmd & (uint16_t)~0x0003u);
            ecam_write16(seg, d->bus, d->dev, d->fn, 0x04u, cmd_off);

            ecam_write32(seg, d->bus, d->dev, d->fn, off, 0xFFFFFFFFu);
            uint32_t mask_lo = ecam_read32(seg, d->bus, d->dev, d->fn, off);
            uint32_t mask_hi = 0xFFFFFFFFu;
            if (is_64) {
                ecam_write32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u), 0xFFFFFFFFu);
                mask_hi = ecam_read32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u));
                ecam_write32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u), hi);
            }
            ecam_write32(seg, d->bus, d->dev, d->fn, off, lo);
            ecam_write16(seg, d->bus, d->dev, d->fn, 0x04u, orig_cmd);

            (void)bm_pci_decode_bar(lo, hi, mask_lo, mask_hi, &d->bars[bi]);
        } else {
            d->bars[bi].base = bar_bases[bi];
            d->bars[bi].size = 0ull;
            d->bars[bi].is_io = (uint32_t)is_io;
            d->bars[bi].is_64bit = (uint32_t)is_64;
            d->bars[bi].prefetchable = (!is_io) ? ((lo >> 3) & 1u) : 0u;
            d->bars[bi].valid = (bar_bases[bi] != 0ull) ? 1u : 0u;
        }

        if (is_64) {
            ++bi;
        }
    }
}

int bm_pci_scan_ecam(const struct bm_boot * b, struct bm_pci_scan_result * out) {
    if (!b || !out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));
    /* Strictly require paging.c to have mapped the ECAM window UC before scanning */
    if (!b->mcfg.mcfg_found || !b->mcfg.ecam_mapped || b->mcfg.n_entries == 0u) {
        return BM_ERR_PCI;
    }

    const struct bm_mcfg_entry * seg = &b->mcfg.entries[0];
    if (seg->base_addr == 0ull || seg->start_bus > seg->end_bus) {
        return BM_ERR_PCI;
    }
    if (b->mcfg.ecam_mapped_start_bus < seg->start_bus ||
        b->mcfg.ecam_mapped_end_bus < b->mcfg.ecam_mapped_start_bus ||
        b->mcfg.ecam_mapped_end_bus > seg->end_bus) {
        return BM_ERR_PCI;
    }

    out->ecam_base = seg->base_addr + ((uint64_t)b->mcfg.ecam_mapped_start_bus << 20);
    const uint32_t min_bus = (uint32_t)b->mcfg.ecam_mapped_start_bus;
    const uint32_t max_bus = (uint32_t)b->mcfg.ecam_mapped_end_bus;

    for (uint32_t bus = min_bus; bus <= max_bus; ++bus) {
        for (uint8_t dev = 0u; dev < 32u; ++dev) {
            uint32_t id0 = ecam_read32(seg, (uint8_t)bus, dev, 0u, 0x00u);
            uint16_t ven0 = (uint16_t)(id0 & 0xFFFFu);
            if (ven0 == 0xFFFFu || ven0 == 0x0000u) {
                continue;
            }
            uint32_t hdr0 = ecam_read32(seg, (uint8_t)bus, dev, 0u, 0x0Cu);
            uint8_t ht0 = (uint8_t)((hdr0 >> 16) & 0xFFu);
            uint8_t max_fn = ((ht0 & 0x80u) != 0u) ? 8u : 1u;

            for (uint8_t fn = 0u; fn < max_fn; ++fn) {
                uint32_t id = (fn == 0u) ? id0 : ecam_read32(seg, (uint8_t)bus, dev, fn, 0x00u);
                uint16_t ven = (uint16_t)(id & 0xFFFFu);
                if (ven == 0xFFFFu || ven == 0x0000u) {
                    continue;
                }
                uint16_t did = (uint16_t)(id >> 16);
                uint32_t cmd_sts = ecam_read32(seg, (uint8_t)bus, dev, fn, 0x04u);
                uint32_t cls_reg = ecam_read32(seg, (uint8_t)bus, dev, fn, 0x08u);
                uint32_t hdr_reg = (fn == 0u) ? hdr0 : ecam_read32(seg, (uint8_t)bus, dev, fn, 0x0Cu);

                uint8_t cls = (uint8_t)((cls_reg >> 24) & 0xFFu);
                uint8_t sub = (uint8_t)((cls_reg >> 16) & 0xFFu);
                uint8_t pif = (uint8_t)((cls_reg >> 8) & 0xFFu);
                uint8_t ht = (uint8_t)((hdr_reg >> 16) & 0x7Fu);
                uint8_t gpu_kind = bm_pci_classify_gpu(ven, did, cls, sub);

                if (out->n_devices < BM_PCI_MAX_DEVS) {
                    struct bm_pci_device * rec = &out->devices[out->n_devices++];
                    bm_memset(rec, 0, sizeof(*rec));
                    rec->segment = seg->segment;
                    rec->bus = (uint8_t)bus;
                    rec->dev = dev;
                    rec->fn = fn;
                    rec->vendor_id = ven;
                    rec->device_id = did;
                    rec->command = (uint16_t)(cmd_sts & 0xFFFFu);
                    rec->class_code = cls;
                    rec->subclass = sub;
                    rec->prog_if = pif;
                    rec->header_type = ht;
                    rec->gpu_kind = gpu_kind;
                    if (ht == 0u) {
                        probe_type0_bars(b, seg, rec);
                    }
                }
                if (gpu_kind != BM_GPU_NONE) {
                    ++out->n_gpus;
                }
            }
        }
    }

    out->scan_ok = 1u;
    return BM_OK;
}

int bm_pci_enable_mmio_busmaster(const struct bm_boot * b, const struct bm_pci_device * dev) {
    if (!b || !dev || !b->mcfg.mcfg_found || !b->mcfg.ecam_mapped || b->mcfg.n_entries == 0u) {
        return BM_ERR_PCI;
    }
    const struct bm_mcfg_entry * seg = &b->mcfg.entries[0];
    if (dev->bus < b->mcfg.ecam_mapped_start_bus || dev->bus > b->mcfg.ecam_mapped_end_bus) {
        return BM_ERR_PCI;
    }
    const uint16_t required_bits = 0x0006u; /* Bit 1 = Memory Space Enable, Bit 2 = Bus Master Enable */
    uint16_t cmd = ecam_read16(seg, dev->bus, dev->dev, dev->fn, 0x04u);
    cmd |= required_bits;
    ecam_write16(seg, dev->bus, dev->dev, dev->fn, 0x04u, cmd);
    const uint16_t readback = ecam_read16(seg, dev->bus, dev->dev, dev->fn, 0x04u);
    if ((readback & required_bits) != required_bits) {
        return BM_ERR_PCI;
    }
    return BM_OK;
}
