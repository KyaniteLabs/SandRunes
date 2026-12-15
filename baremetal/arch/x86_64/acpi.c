#include "bm.h"

static uint8_t acpi_sum(const uint8_t * p, size_t n) {
    uint8_t s = 0u;
    for (size_t i = 0; i < n; ++i) {
        s = (uint8_t)(s + p[i]);
    }
    return s;
}

static uint64_t read_le64(const uint8_t * p) {
    uint64_t v = 0ull;
    bm_memcpy(&v, p, sizeof(v));
    return v;
}

int bm_acpi_parse_madt(const uint8_t * madt, size_t len, struct bm_madt_info * out) {
    if (!madt || !out || len < 44u) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (bm_memcmp(madt, "APIC", 4u) != 0) {
        return BM_ERR_ARG;
    }
    const uint32_t tbl_len = bm_read_le32(madt + 4u);
    if (tbl_len < 44u || tbl_len > len) {
        return BM_ERR_TRUNCATED;
    }
    if (acpi_sum(madt, tbl_len) != 0u) {
        return BM_ERR_ARG;
    }

    out->lapic_phys = (uint64_t)bm_read_le32(madt + 36u);

    size_t off = 44u;
    while (off < (size_t)tbl_len) {
        if (off + 2u > (size_t)tbl_len) {
            return BM_ERR_TRUNCATED;
        }
        const uint8_t etype = madt[off];
        const uint8_t elen = madt[off + 1u];
        if (elen < 2u || off + (size_t)elen > (size_t)tbl_len) {
            return BM_ERR_TRUNCATED;
        }
        if (etype == 0u && elen >= 8u) {
            const uint8_t apic_id = madt[off + 3u];
            const uint32_t flags = bm_read_le32(madt + off + 4u);
            if ((flags & 1u) != 0u || (flags & 2u) != 0u) {
                int dup = 0;
                for (uint32_t i = 0; i < out->n_cpus; ++i) {
                    if (out->apic_ids[i] == apic_id) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup && out->n_cpus < BM_MAX_CPUS) {
                    out->apic_ids[out->n_cpus++] = apic_id;
                }
            }
        } else if (etype == 5u && elen >= 12u) {
            const uint64_t override_addr = read_le64(madt + off + 4u);
            if (override_addr != 0ull) {
                out->lapic_phys = override_addr;
            }
        }
        off += (size_t)elen;
    }

    if (out->n_cpus == 0u || out->lapic_phys == 0ull ||
        (out->lapic_phys & (BM_PAGE_SIZE - 1ull)) != 0ull) {
        return BM_ERR_ARG;
    }
    out->madt_found = 1u;
    return BM_OK;
}

static int scan_sdt_for_madt(uint64_t sdt_phys, int is_xsdt, struct bm_madt_info * out) {
    if (sdt_phys == 0ull) {
        return BM_ERR_ARG;
    }
    const uint8_t * sdt = (const uint8_t *)(uintptr_t)sdt_phys;
    const char * sig = is_xsdt ? "XSDT" : "RSDT";
    if (bm_memcmp(sdt, sig, 4u) != 0) {
        return BM_ERR_ARG;
    }
    const uint32_t len = bm_read_le32(sdt + 4u);
    if (len < 36u || len > 65536u) {
        return BM_ERR_TRUNCATED;
    }
    if (acpi_sum(sdt, len) != 0u) {
        return BM_ERR_ARG;
    }

    const size_t entry_sz = is_xsdt ? 8u : 4u;
    const size_t n_entries = ((size_t)len - 36u) / entry_sz;
    for (size_t i = 0; i < n_entries; ++i) {
        const uint8_t * ep = sdt + 36u + i * entry_sz;
        const uint64_t tbl_phys = is_xsdt ? read_le64(ep) : (uint64_t)bm_read_le32(ep);
        if (tbl_phys == 0ull) {
            continue;
        }
        const uint8_t * tbl = (const uint8_t *)(uintptr_t)tbl_phys;
        if (bm_memcmp(tbl, "APIC", 4u) == 0) {
            const uint32_t madt_len = bm_read_le32(tbl + 4u);
            if (madt_len >= 44u && madt_len <= 65536u) {
                return bm_acpi_parse_madt(tbl, madt_len, out);
            }
        }
    }
    return BM_ERR_ARG;
}

int bm_acpi_discover_madt(uint64_t rsdp_phys, struct bm_madt_info * out) {
    if (!out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));
    out->n_cpus = 1u;

    if (rsdp_phys == 0ull) {
        return BM_ERR_ARG;
    }

    const uint8_t * rsdp = (const uint8_t *)(uintptr_t)rsdp_phys;
    if (bm_memcmp(rsdp, "RSD PTR ", 8u) != 0) {
        return BM_ERR_ARG;
    }
    if (acpi_sum(rsdp, 20u) != 0u) {
        return BM_ERR_ARG;
    }

    const uint8_t rev = rsdp[15];
    if (rev >= 2u) {
        const uint32_t full_len = bm_read_le32(rsdp + 20u);
        if (full_len >= 36u && full_len <= 256u && acpi_sum(rsdp, full_len) == 0u) {
            const uint64_t xsdt_phys = read_le64(rsdp + 24u);
            if (xsdt_phys != 0ull && scan_sdt_for_madt(xsdt_phys, 1, out) == BM_OK) {
                return BM_OK;
            }
        }
    }

    const uint64_t rsdt_phys = (uint64_t)bm_read_le32(rsdp + 16u);
    if (rsdt_phys != 0ull && scan_sdt_for_madt(rsdt_phys, 0, out) == BM_OK) {
        return BM_OK;
    }

    bm_memset(out, 0, sizeof(*out));
    out->n_cpus = 1u;
    return BM_ERR_ARG;
}

int bm_acpi_parse_mcfg(const uint8_t * mcfg, size_t len, struct bm_mcfg_info * out) {
    if (!mcfg || !out || len < 44u) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (bm_memcmp(mcfg, "MCFG", 4u) != 0) {
        return BM_ERR_ARG;
    }
    const uint32_t tbl_len = bm_read_le32(mcfg + 4u);
    if (tbl_len < 44u || tbl_len > len || ((tbl_len - 44u) % 16u) != 0u) {
        return BM_ERR_TRUNCATED;
    }
    if (acpi_sum(mcfg, tbl_len) != 0u) {
        return BM_ERR_ARG;
    }

    const size_t n_alloc = ((size_t)tbl_len - 44u) / 16u;
    for (size_t i = 0; i < n_alloc && out->n_entries < BM_MAX_MCFG_ENTRIES; ++i) {
        const uint8_t * ep = mcfg + 44u + i * 16u;
        const uint64_t base = read_le64(ep + 0u);
        uint16_t seg = 0u;
        bm_memcpy(&seg, ep + 8u, sizeof(seg));
        const uint8_t start_bus = ep[10];
        const uint8_t end_bus = ep[11];

        if (base == 0ull || (base & 0xFFFFFull) != 0ull || start_bus > end_bus) {
            return BM_ERR_PCI;
        }
        /* Per PCI Firmware Spec, MCFG base is bus-0-relative; window is [base+(start<<20), base+((end+1)<<20)) */
        const uint64_t end_off = ((uint64_t)end_bus + 1ull) << 20;
        uint64_t end_addr = 0ull;
        if (!bm_checked_add_u64(base, end_off, &end_addr)) {
            return BM_ERR_PCI;
        }
        struct bm_mcfg_entry * dst = &out->entries[out->n_entries++];
        dst->base_addr = base;
        dst->segment = seg;
        dst->start_bus = start_bus;
        dst->end_bus = end_bus;
        dst->reserved = 0u;
    }

    if (out->n_entries == 0u) {
        return BM_ERR_PCI;
    }
    out->mcfg_found = 1u;
    return BM_OK;
}

static int scan_sdt_for_mcfg(uint64_t sdt_phys, int is_xsdt, struct bm_mcfg_info * out) {
    if (sdt_phys == 0ull) {
        return BM_ERR_PCI;
    }
    const uint8_t * sdt = (const uint8_t *)(uintptr_t)sdt_phys;
    const char * sig = is_xsdt ? "XSDT" : "RSDT";
    if (bm_memcmp(sdt, sig, 4u) != 0) {
        return BM_ERR_PCI;
    }
    const uint32_t len = bm_read_le32(sdt + 4u);
    if (len < 36u || len > 65536u || acpi_sum(sdt, len) != 0u) {
        return BM_ERR_PCI;
    }

    const size_t entry_sz = is_xsdt ? 8u : 4u;
    const size_t n_entries = ((size_t)len - 36u) / entry_sz;
    for (size_t i = 0; i < n_entries; ++i) {
        const uint8_t * ep = sdt + 36u + i * entry_sz;
        const uint64_t tbl_phys = is_xsdt ? read_le64(ep) : (uint64_t)bm_read_le32(ep);
        if (tbl_phys == 0ull) {
            continue;
        }
        const uint8_t * tbl = (const uint8_t *)(uintptr_t)tbl_phys;
        if (bm_memcmp(tbl, "MCFG", 4u) == 0) {
            const uint32_t mcfg_len = bm_read_le32(tbl + 4u);
            if (mcfg_len >= 44u && mcfg_len <= 65536u) {
                return bm_acpi_parse_mcfg(tbl, mcfg_len, out);
            }
        }
    }
    return BM_ERR_PCI;
}

int bm_acpi_discover_mcfg(uint64_t rsdp_phys, struct bm_mcfg_info * out) {
    if (!out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));
    if (rsdp_phys == 0ull) {
        return BM_ERR_PCI;
    }
    const uint8_t * rsdp = (const uint8_t *)(uintptr_t)rsdp_phys;
    if (bm_memcmp(rsdp, "RSD PTR ", 8u) != 0 || acpi_sum(rsdp, 20u) != 0u) {
        return BM_ERR_PCI;
    }
    const uint8_t rev = rsdp[15];
    if (rev >= 2u) {
        const uint32_t full_len = bm_read_le32(rsdp + 20u);
        if (full_len >= 36u && full_len <= 256u && acpi_sum(rsdp, full_len) == 0u) {
            const uint64_t xsdt_phys = read_le64(rsdp + 24u);
            if (xsdt_phys != 0ull && scan_sdt_for_mcfg(xsdt_phys, 1, out) == BM_OK) {
                return BM_OK;
            }
        }
    }
    const uint64_t rsdt_phys = (uint64_t)bm_read_le32(rsdp + 16u);
    if (rsdt_phys != 0ull && scan_sdt_for_mcfg(rsdt_phys, 0, out) == BM_OK) {
        return BM_OK;
    }
    bm_memset(out, 0, sizeof(*out));
    return BM_ERR_PCI;
}
