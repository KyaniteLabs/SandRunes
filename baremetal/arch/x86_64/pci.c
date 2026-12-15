#include "../gpu/gpu.h"

static inline uint64_t ecam_addr(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg)
{
    const uint64_t bus_off = (uint64_t)(bus - seg->start_bus);
    return seg->base_addr
         | (bus_off << 20)
         | ((uint64_t)dev << 15)
         | ((uint64_t)fn << 12)
         | ((uint64_t)(reg & 0xFFCu));
}

static inline uint32_t ecam_read32(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg)
{
    volatile uint32_t * p = (volatile uint32_t *)(uintptr_t)ecam_addr(seg, bus, dev, fn, reg);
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
    volatile uint32_t * p = (volatile uint32_t *)(uintptr_t)ecam_addr(seg, bus, dev, fn, reg);
    *p = val;
    (void)*p; /* flush posted MMIO write */
}

static int bar_contains_gop(uint64_t bar_base, const struct bm_boot * b) {
    if (!b || b->gop.fb_phys == 0ull || bar_base == 0ull) {
        return 0;
    }
    /* Conservative 512 MiB window check so active GOP aperture is never probed destructively */
    if (b->gop.fb_phys >= bar_base && (b->gop.fb_phys - bar_base) < (512ull * 1024ull * 1024ull)) {
        return 1;
    }
    return 0;
}

static void probe_type0_bars(
    const struct bm_boot * b,
    const struct bm_mcfg_entry * seg,
    struct bm_pci_device * d)
{
    const int allow_sizing = (d->gpu_kind != BM_GPU_NONE);
    uint32_t saved_cmd_sts = ecam_read32(seg, d->bus, d->dev, d->fn, 0x04u);
    uint16_t orig_cmd = (uint16_t)(saved_cmd_sts & 0xFFFFu);

    for (uint32_t bi = 0u; bi < 6u; ++bi) {
        uint16_t off = (uint16_t)(0x10u + bi * 4u);
        uint32_t lo = ecam_read32(seg, d->bus, d->dev, d->fn, off);
        if (lo == 0u || lo == 0xFFFFFFFFu) {
            continue;
        }

        const int is_io = ((lo & 1u) != 0u);
        const int is_64 = (!is_io && (((lo >> 1) & 3u) == 2u) && (bi + 1u < 6u));
        uint32_t hi = is_64 ? ecam_read32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u)) : 0u;
        uint64_t raw_base = is_io
            ? (uint64_t)(lo & ~0x3u)
            : (is_64 ? (((uint64_t)hi << 32) | (uint64_t)(lo & ~0xFu)) : (uint64_t)(lo & ~0xFu));

        if (allow_sizing && !is_io && !bar_contains_gop(raw_base, b)) {
            /* Disable IO/MEM decode while sizing non-GOP GPU BAR, then restore atomically */
            uint32_t cmd_off = (saved_cmd_sts & 0xFFFF0000u) | (uint32_t)(orig_cmd & ~0x0003u);
            ecam_write32(seg, d->bus, d->dev, d->fn, 0x04u, cmd_off);

            ecam_write32(seg, d->bus, d->dev, d->fn, off, 0xFFFFFFFFu);
            uint32_t mask_lo = ecam_read32(seg, d->bus, d->dev, d->fn, off);
            uint32_t mask_hi = 0xFFFFFFFFu;
            if (is_64) {
                ecam_write32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u), 0xFFFFFFFFu);
                mask_hi = ecam_read32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u));
                ecam_write32(seg, d->bus, d->dev, d->fn, (uint16_t)(off + 4u), hi);
            }
            ecam_write32(seg, d->bus, d->dev, d->fn, off, lo);
            ecam_write32(seg, d->bus, d->dev, d->fn, 0x04u, (saved_cmd_sts & 0xFFFF0000u) | (uint32_t)orig_cmd);

            (void)bm_pci_decode_bar(lo, hi, mask_lo, mask_hi, &d->bars[bi]);
        } else {
            /* Non-destructive read-only decode */
            d->bars[bi].base = raw_base;
            d->bars[bi].size = 0ull;
            d->bars[bi].is_io = (uint32_t)is_io;
            d->bars[bi].is_64bit = (uint32_t)is_64;
            d->bars[bi].prefetchable = (!is_io) ? ((lo >> 3) & 1u) : 0u;
            d->bars[bi].valid = (raw_base != 0ull) ? 1u : 0u;
        }

        if (is_64) {
            ++bi; /* 64-bit BAR consumes two 32-bit slots */
        }
    }
}

int bm_pci_scan_ecam(const struct bm_boot * b, struct bm_pci_scan_result * out) {
    if (!b || !out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));
    if (!b->mcfg.mcfg_found || b->mcfg.n_entries == 0u) {
        return BM_ERR_PCI;
    }

    const struct bm_mcfg_entry * seg = &b->mcfg.entries[0];
    if (seg->base_addr == 0ull || seg->start_bus > seg->end_bus) {
        return BM_ERR_PCI;
    }

    out->ecam_base = seg->base_addr;
    uint32_t max_bus = (uint32_t)seg->end_bus;
    uint32_t limit_bus = (uint32_t)seg->start_bus + BM_PCI_ECAM_MAX_BUS - 1u;
    if (max_bus > limit_bus) {
        max_bus = limit_bus;
    }

    for (uint32_t bus = seg->start_bus; bus <= max_bus; ++bus) {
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
    if (!b || !dev || !b->mcfg.mcfg_found || b->mcfg.n_entries == 0u) {
        return BM_ERR_PCI;
    }
    const struct bm_mcfg_entry * seg = &b->mcfg.entries[0];
    if (dev->bus < seg->start_bus || dev->bus > seg->end_bus) {
        return BM_ERR_PCI;
    }
    if ((uint32_t)(dev->bus - seg->start_bus) >= BM_PCI_ECAM_MAX_BUS) {
        return BM_ERR_PCI;
    }
    uint32_t cmd_sts = ecam_read32(seg, dev->bus, dev->dev, dev->fn, 0x04u);
    uint16_t cmd = (uint16_t)(cmd_sts & 0xFFFFu);
    /* Bit 1 = Memory Space Enable, Bit 2 = Bus Master Enable */
    cmd |= 0x0006u;
    ecam_write32(seg, dev->bus, dev->dev, dev->fn, 0x04u, (cmd_sts & 0xFFFF0000u) | (uint32_t)cmd);
    return BM_OK;
}
