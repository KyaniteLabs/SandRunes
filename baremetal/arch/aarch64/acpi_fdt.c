#include "bm.h"

#define A64_DEFAULT_PL011_BASE 0x09000000ull
#define A64_MPIDR_AFF_MASK     0x000000FF00FFFFFFull
#define A64_MAX_MMIO_ADDR      (1ull << 48)

#define FDT_MAGIC      0xD00DFEEDu
#define FDT_BEGIN_NODE 1u
#define FDT_END_NODE   2u
#define FDT_PROP       3u
#define FDT_NOP        4u
#define FDT_END        9u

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

static uint32_t read_be32(const uint8_t * p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static uint64_t read_be64(const uint8_t * p) {
    return ((uint64_t)read_be32(p) << 32) | (uint64_t)read_be32(p + 4u);
}

static uint16_t read_le16(const uint8_t * p) {
    uint16_t v = 0u;
    bm_memcpy(&v, p, sizeof(v));
    return v;
}

static uint64_t read_fdt_cells(const uint8_t * p, uint32_t n_cells) {
    if (n_cells == 2u) {
        return read_be64(p);
    }
    if (n_cells == 1u) {
        return (uint64_t)read_be32(p);
    }
    return 0ull;
}

static int valid_pl011_base(uint64_t addr) {
    return addr != 0ull && (addr & (BM_PAGE_SIZE - 1ull)) == 0ull && addr < A64_MAX_MMIO_ADDR;
}

static void add_unique_mpidr(uint64_t out_mpidrs[BM_MAX_CPUS], uint32_t * io_n, uint64_t raw_mpidr) {
    const uint64_t aff = raw_mpidr & A64_MPIDR_AFF_MASK;
    for (uint32_t i = 0; i < *io_n; ++i) {
        if (out_mpidrs[i] == aff) {
            return;
        }
    }
    if (*io_n < BM_MAX_CPUS) {
        out_mpidrs[*io_n] = aff;
        ++(*io_n);
    }
}

int bm_acpi_parse_madt_gicc(
    const uint8_t * madt,
    size_t len,
    uint64_t out_mpidrs[BM_MAX_CPUS],
    uint32_t * out_n_cpus)
{
    if (!madt || !out_mpidrs || !out_n_cpus || len < 44u) {
        return BM_ERR_ARG;
    }
    *out_n_cpus = 0u;
    bm_memset(out_mpidrs, 0, sizeof(uint64_t) * BM_MAX_CPUS);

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

    uint32_t count = 0u;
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
        /* MADT Type 11 (0x0B): GIC CPU Interface (GICC) Structure */
        if (etype == 11u && elen >= 76u) {
            const uint32_t flags = bm_read_le32(madt + off + 12u);
            /* Bit 0 = Enabled, Bit 3 = Online Capable (ACPI 6.3+) */
            if ((flags & 1u) != 0u || (flags & (1u << 3)) != 0u) {
                const uint64_t mpidr = read_le64(madt + off + 68u);
                add_unique_mpidr(out_mpidrs, &count, mpidr);
            }
        }
        off += (size_t)elen;
    }

    if (count == 0u) {
        return BM_ERR_ARG;
    }
    *out_n_cpus = count;
    return BM_OK;
}

int bm_acpi_parse_spcr(const uint8_t * spcr, size_t len, uint64_t * out_uart_phys) {
    if (!spcr || !out_uart_phys || len < 80u) {
        return BM_ERR_ARG;
    }
    *out_uart_phys = 0ull;

    if (bm_memcmp(spcr, "SPCR", 4u) != 0) {
        return BM_ERR_ARG;
    }
    const uint32_t tbl_len = bm_read_le32(spcr + 4u);
    if (tbl_len < 80u || tbl_len > len) {
        return BM_ERR_TRUNCATED;
    }
    if (acpi_sum(spcr, tbl_len) != 0u) {
        return BM_ERR_ARG;
    }

    const uint8_t iface_type = spcr[36];
    /* 0x03 = ARM PL011, 0x0D = ARM SBSA 32-bit, 0x0E = ARM SBSA Generic 2.x */
    if (iface_type != 0x03u && iface_type != 0x0Du && iface_type != 0x0Eu) {
        return BM_ERR_TYPE;
    }

    const uint8_t addr_space = spcr[40];
    if (addr_space != 0u) {
        return BM_ERR_ARG; /* Must be System Memory MMIO */
    }

    const uint64_t addr = read_le64(spcr + 44u);
    if (!valid_pl011_base(addr)) {
        return BM_ERR_ARG;
    }

    *out_uart_phys = addr;
    return BM_OK;
}

int bm_acpi_parse_fadt_psci(const uint8_t * fadt, size_t len, uint32_t * out_conduit) {
    if (!fadt || !out_conduit || len < 131u) {
        return BM_ERR_ARG;
    }
    *out_conduit = BM_PSCI_CONDUIT_AUTO;

    if (bm_memcmp(fadt, "FACP", 4u) != 0) {
        return BM_ERR_ARG;
    }
    const uint32_t tbl_len = bm_read_le32(fadt + 4u);
    if (tbl_len < 131u || tbl_len > len) {
        return BM_ERR_TRUNCATED;
    }
    if (acpi_sum(fadt, tbl_len) != 0u) {
        return BM_ERR_ARG;
    }

    /* ACPI 5.1+ FADT ARM_BOOT_ARCH at byte offset 129: bit 0 = PSCI_COMPLIANT, bit 1 = PSCI_USE_HVC */
    const uint16_t arm_boot_arch = read_le16(fadt + 129u);
    if ((arm_boot_arch & 0x0001u) == 0u) {
        *out_conduit = BM_PSCI_CONDUIT_NONE;
        return BM_OK;
    }
    *out_conduit = ((arm_boot_arch & 0x0002u) != 0u) ? BM_PSCI_CONDUIT_HVC : BM_PSCI_CONDUIT_SMC;
    return BM_OK;
}

static int fdt_prop_contains_str(const uint8_t * data, uint32_t len, const char * needle) {
    const size_t nlen = bm_strlen(needle);
    if (nlen == 0u || len == 0u) {
        return 0;
    }
    size_t pos = 0u;
    while (pos < (size_t)len) {
        size_t slen = 0u;
        while (pos + slen < (size_t)len && data[pos + slen] != 0u) {
            ++slen;
        }
        if (slen == nlen && bm_memcmp(data + pos, needle, nlen) == 0) {
            return 1;
        }
        pos += slen + 1u;
    }
    return 0;
}

static int fdt_name_starts_with(const char * name, const char * prefix) {
    size_t i = 0u;
    while (prefix[i] != '\0') {
        if (name[i] != prefix[i]) {
            return 0;
        }
        ++i;
    }
    return 1;
}

struct fdt_node_state {
    uint32_t addr_cells;
    uint32_t size_cells;
    uint32_t is_cpus_dir;
    uint32_t is_cpu_node;
    uint32_t is_pl011_node;
    uint32_t is_psci_node;
    uint32_t disabled;
    uint32_t has_reg;
    uint32_t reg_len;
    uint8_t  reg_bytes[16];
    uint32_t psci_method;
    uint32_t has_ranges;
    uint32_t ranges_len;
    const uint8_t * ranges_data;
};

static int fdt_translate_addr(
    const struct fdt_node_state * stack,
    int depth,
    uint64_t addr,
    uint64_t * out_phys)
{
    uint64_t cur = addr;
    for (int lvl = depth - 1; lvl >= 1; --lvl) {
        const struct fdt_node_state * bus = &stack[lvl];
        const struct fdt_node_state * parent = &stack[lvl - 1];
        if (!bus->has_ranges) {
            return 0; /* Parent bus has no ranges mapping into host address space */
        }
        if (bus->ranges_len == 0u) {
            continue; /* Empty ranges property denotes 1:1 identity translation */
        }
        const uint32_t c_ac = bus->addr_cells;
        const uint32_t p_ac = parent->addr_cells;
        const uint32_t c_sc = bus->size_cells;
        if (c_ac == 0u || c_ac > 2u || p_ac == 0u || p_ac > 2u || c_sc == 0u || c_sc > 2u) {
            return 0;
        }
        const size_t entry_sz = (size_t)(c_ac + p_ac + c_sc) * 4u;
        if (entry_sz == 0u || ((size_t)bus->ranges_len % entry_sz) != 0u) {
            return 0;
        }
        int matched = 0;
        for (size_t roff = 0u; roff < (size_t)bus->ranges_len; roff += entry_sz) {
            const uint8_t * ep = bus->ranges_data + roff;
            const uint64_t cbase = read_fdt_cells(ep, c_ac);
            const uint64_t pbase = read_fdt_cells(ep + (size_t)c_ac * 4u, p_ac);
            const uint64_t rlen = read_fdt_cells(ep + (size_t)(c_ac + p_ac) * 4u, c_sc);
            if (rlen > 0ull && cur >= cbase && (cur - cbase) < rlen) {
                uint64_t next_addr = 0ull;
                if (!bm_checked_add_u64(pbase, cur - cbase, &next_addr)) {
                    return 0;
                }
                cur = next_addr;
                matched = 1;
                break;
            }
        }
        if (!matched) {
            return 0;
        }
    }
    *out_phys = cur;
    return 1;
}

int bm_fdt_parse_topology(const uint8_t * fdt, size_t max_len, struct bm_arm64_topo * out) {
    if (!fdt || !out || max_len < 40u) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (read_be32(fdt + 0u) != FDT_MAGIC) {
        return BM_ERR_ARG;
    }
    const uint32_t totalsize = read_be32(fdt + 4u);
    const uint32_t off_struct = read_be32(fdt + 8u);
    const uint32_t off_strings = read_be32(fdt + 12u);
    const uint32_t size_strings = read_be32(fdt + 32u);
    const uint32_t size_struct = read_be32(fdt + 36u);

    if (totalsize < 40u || (size_t)totalsize > max_len) {
        return BM_ERR_TRUNCATED;
    }
    if (off_struct < 40u || off_struct > totalsize || size_struct > totalsize - off_struct || (off_struct & 3u) != 0u) {
        return BM_ERR_TRUNCATED;
    }
    if (off_strings < 40u || off_strings > totalsize || size_strings > totalsize - off_strings) {
        return BM_ERR_TRUNCATED;
    }

    const uint8_t * struct_base = fdt + off_struct;
    const uint8_t * str_base = fdt + off_strings;

    struct fdt_node_state stack[16];
    int depth = -1;
    size_t pos = 0u;
    int saw_end = 0;

    while (pos + 4u <= (size_t)size_struct) {
        const uint32_t tok = read_be32(struct_base + pos);
        pos += 4u;

        if (tok == FDT_NOP) {
            continue;
        }
        if (tok == FDT_END) {
            saw_end = 1;
            break;
        }
        if (tok == FDT_BEGIN_NODE) {
            size_t name_start = pos;
            while (pos < (size_t)size_struct && struct_base[pos] != 0u) {
                ++pos;
            }
            if (pos >= (size_t)size_struct) {
                return BM_ERR_TRUNCATED;
            }
            const char * name = (const char *)(struct_base + name_start);
            ++pos; /* NUL */
            pos = (pos + 3u) & ~(size_t)3u;

            ++depth;
            if (depth >= 16) {
                return BM_ERR_TRUNCATED;
            }
            bm_memset(&stack[depth], 0, sizeof(stack[depth]));
            stack[depth].addr_cells = 2u;
            stack[depth].size_cells = 1u;
            stack[depth].disabled = (depth > 0) ? stack[depth - 1].disabled : 0u;
            if (depth == 1 && bm_streq(name, "cpus")) {
                stack[depth].is_cpus_dir = 1u;
                stack[depth].addr_cells = 1u; /* FDT default for /cpus unless overridden */
                stack[depth].size_cells = 0u;
            }
            if (depth == 2 && stack[1].is_cpus_dir &&
                (bm_streq(name, "cpu") || fdt_name_starts_with(name, "cpu@"))) {
                stack[depth].is_cpu_node = 1u;
            }
            if (depth == 1 && (bm_streq(name, "psci") || fdt_name_starts_with(name, "psci@"))) {
                stack[depth].is_psci_node = 1u;
            }
        } else if (tok == FDT_PROP) {
            if (depth < 0 || pos + 8u > (size_t)size_struct) {
                return BM_ERR_TRUNCATED;
            }
            const uint32_t plen = read_be32(struct_base + pos);
            const uint32_t nameoff = read_be32(struct_base + pos + 4u);
            pos += 8u;
            if ((size_t)plen > (size_t)size_struct - pos || nameoff >= size_strings) {
                return BM_ERR_TRUNCATED;
            }
            const uint8_t * pdata = struct_base + pos;
            size_t adv = ((size_t)plen + 3u) & ~(size_t)3u;
            if (adv > (size_t)size_struct - pos) {
                return BM_ERR_TRUNCATED;
            }
            pos += adv;

            /* Ensure property name is NUL-terminated inside string block */
            size_t nscan = (size_t)nameoff;
            while (nscan < (size_t)size_strings && str_base[nscan] != 0u) {
                ++nscan;
            }
            if (nscan >= (size_t)size_strings) {
                return BM_ERR_TRUNCATED;
            }
            const char * pname = (const char *)(str_base + nameoff);
            struct fdt_node_state * cur = &stack[depth];

            if (bm_streq(pname, "#address-cells") && plen == 4u) {
                uint32_t ac = read_be32(pdata);
                if (ac == 1u || ac == 2u) {
                    cur->addr_cells = ac;
                }
            } else if (bm_streq(pname, "#size-cells") && plen == 4u) {
                uint32_t sc = read_be32(pdata);
                if (sc <= 2u) {
                    cur->size_cells = sc;
                }
            } else if (bm_streq(pname, "status")) {
                if (!fdt_prop_contains_str(pdata, plen, "okay") &&
                    !fdt_prop_contains_str(pdata, plen, "ok")) {
                    cur->disabled = 1u;
                }
            } else if (bm_streq(pname, "ranges")) {
                cur->has_ranges = 1u;
                cur->ranges_data = pdata;
                cur->ranges_len = plen;
            } else if (bm_streq(pname, "device_type")) {
                if (depth >= 2 && stack[depth - 1].is_cpus_dir && fdt_prop_contains_str(pdata, plen, "cpu")) {
                    cur->is_cpu_node = 1u;
                }
            } else if (bm_streq(pname, "compatible")) {
                if (fdt_prop_contains_str(pdata, plen, "arm,pl011")) {
                    cur->is_pl011_node = 1u;
                }
                if (fdt_prop_contains_str(pdata, plen, "arm,psci") ||
                    fdt_prop_contains_str(pdata, plen, "arm,psci-0.2") ||
                    fdt_prop_contains_str(pdata, plen, "arm,psci-1.0")) {
                    cur->is_psci_node = 1u;
                }
            } else if (bm_streq(pname, "method")) {
                if (fdt_prop_contains_str(pdata, plen, "hvc")) {
                    cur->psci_method = BM_PSCI_CONDUIT_HVC;
                } else if (fdt_prop_contains_str(pdata, plen, "smc")) {
                    cur->psci_method = BM_PSCI_CONDUIT_SMC;
                }
            } else if (bm_streq(pname, "reg") && plen >= 4u) {
                uint32_t copy_n = (plen > sizeof(cur->reg_bytes)) ? (uint32_t)sizeof(cur->reg_bytes) : plen;
                bm_memcpy(cur->reg_bytes, pdata, copy_n);
                cur->reg_len = copy_n;
                cur->has_reg = 1u;
            }
        } else if (tok == FDT_END_NODE) {
            if (depth < 0) {
                return BM_ERR_ARG;
            }
            const struct fdt_node_state * cur = &stack[depth];
            const uint32_t parent_ac = (depth > 0) ? stack[depth - 1].addr_cells : 2u;

            if (!cur->disabled) {
                if (cur->is_cpu_node && cur->has_reg) {
                    uint64_t mpidr = 0ull;
                    if (parent_ac == 2u && cur->reg_len >= 8u) {
                        mpidr = read_be64(cur->reg_bytes);
                    } else if (cur->reg_len >= 4u) {
                        mpidr = (uint64_t)read_be32(cur->reg_bytes);
                    }
                    add_unique_mpidr(out->mpidrs, &out->n_cpus, mpidr);
                }
                if (cur->is_pl011_node && cur->has_reg && out->uart_phys == 0ull) {
                    uint64_t raw_addr = 0ull;
                    int have_raw = 0;
                    if (parent_ac == 2u && cur->reg_len >= 8u) {
                        raw_addr = read_be64(cur->reg_bytes);
                        have_raw = 1;
                    } else if (parent_ac == 1u && cur->reg_len >= 4u) {
                        raw_addr = (uint64_t)read_be32(cur->reg_bytes);
                        have_raw = 1;
                    }
                    uint64_t uaddr = 0ull;
                    if (have_raw &&
                        fdt_translate_addr(stack, depth, raw_addr, &uaddr) &&
                        valid_pl011_base(uaddr)) {
                        out->uart_phys = uaddr;
                        out->uart_src = BM_UART_SRC_FDT;
                    }
                }
                if (cur->is_psci_node && cur->psci_method != 0u && out->psci_conduit == BM_PSCI_CONDUIT_AUTO) {
                    out->psci_conduit = cur->psci_method;
                }
            }
            --depth;
        } else {
            return BM_ERR_ARG;
        }
    }

    if (!saw_end || depth != -1) {
        return BM_ERR_TRUNCATED;
    }
    if (out->n_cpus > 0u) {
        out->topo_src = BM_TOPO_SRC_FDT;
    }
    return BM_OK;
}

static void scan_sdt_for_arm64(uint64_t sdt_phys, int is_xsdt, struct bm_arm64_topo * out) {
    if (sdt_phys == 0ull) {
        return;
    }
    const uint8_t * sdt = (const uint8_t *)(uintptr_t)sdt_phys;
    const char * sig = is_xsdt ? "XSDT" : "RSDT";
    if (bm_memcmp(sdt, sig, 4u) != 0) {
        return;
    }
    const uint32_t len = bm_read_le32(sdt + 4u);
    if (len < 36u || len > 65536u || acpi_sum(sdt, len) != 0u) {
        return;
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
        if (out->n_cpus == 0u && bm_memcmp(tbl, "APIC", 4u) == 0) {
            const uint32_t mlen = bm_read_le32(tbl + 4u);
            if (mlen >= 44u && mlen <= 65536u) {
                uint32_t n = 0u;
                if (bm_acpi_parse_madt_gicc(tbl, mlen, out->mpidrs, &n) == BM_OK) {
                    out->n_cpus = n;
                    out->topo_src = BM_TOPO_SRC_ACPI;
                }
            }
        } else if (out->uart_phys == 0ull && bm_memcmp(tbl, "SPCR", 4u) == 0) {
            const uint32_t slen = bm_read_le32(tbl + 4u);
            if (slen >= 80u && slen <= 4096u) {
                uint64_t uphys = 0ull;
                if (bm_acpi_parse_spcr(tbl, slen, &uphys) == BM_OK) {
                    out->uart_phys = uphys;
                    out->uart_src = BM_UART_SRC_SPCR;
                }
            }
        } else if (out->psci_conduit == BM_PSCI_CONDUIT_AUTO && bm_memcmp(tbl, "FACP", 4u) == 0) {
            const uint32_t flen = bm_read_le32(tbl + 4u);
            if (flen >= 131u && flen <= 4096u) {
                uint32_t conduit = BM_PSCI_CONDUIT_AUTO;
                if (bm_acpi_parse_fadt_psci(tbl, flen, &conduit) == BM_OK) {
                    out->psci_conduit = conduit;
                }
            }
        }
    }
}

int bm_arm64_discover_topology(uint64_t rsdp_phys, uint64_t fdt_phys, struct bm_arm64_topo * out) {
    if (!out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (rsdp_phys != 0ull) {
        const uint8_t * rsdp = (const uint8_t *)(uintptr_t)rsdp_phys;
        if (bm_memcmp(rsdp, "RSD PTR ", 8u) == 0 && acpi_sum(rsdp, 20u) == 0u) {
            const uint8_t rev = rsdp[15];
            if (rev >= 2u) {
                const uint32_t full_len = bm_read_le32(rsdp + 20u);
                if (full_len >= 36u && full_len <= 256u && acpi_sum(rsdp, full_len) == 0u) {
                    const uint64_t xsdt_phys = read_le64(rsdp + 24u);
                    scan_sdt_for_arm64(xsdt_phys, 1, out);
                }
            }
            if (out->n_cpus == 0u || out->uart_phys == 0ull || out->psci_conduit == BM_PSCI_CONDUIT_AUTO) {
                const uint64_t rsdt_phys = (uint64_t)bm_read_le32(rsdp + 16u);
                scan_sdt_for_arm64(rsdt_phys, 0, out);
            }
        }
    }

    if (fdt_phys != 0ull && (out->n_cpus == 0u || out->uart_phys == 0ull || out->psci_conduit == BM_PSCI_CONDUIT_AUTO)) {
        struct bm_arm64_topo fdt_topo;
        if (bm_fdt_parse_topology((const uint8_t *)(uintptr_t)fdt_phys, 4u * 1024u * 1024u, &fdt_topo) == BM_OK) {
            if (out->n_cpus == 0u && fdt_topo.n_cpus > 0u) {
                bm_memcpy(out->mpidrs, fdt_topo.mpidrs, sizeof(out->mpidrs));
                out->n_cpus = fdt_topo.n_cpus;
                out->topo_src = BM_TOPO_SRC_FDT;
            }
            if (out->uart_phys == 0ull && fdt_topo.uart_phys != 0ull) {
                out->uart_phys = fdt_topo.uart_phys;
                out->uart_src = BM_UART_SRC_FDT;
            }
            if (out->psci_conduit == BM_PSCI_CONDUIT_AUTO && fdt_topo.psci_conduit != BM_PSCI_CONDUIT_AUTO) {
                out->psci_conduit = fdt_topo.psci_conduit;
            }
        }
    }

    if (out->uart_phys == 0ull) {
        out->uart_phys = A64_DEFAULT_PL011_BASE;
        out->uart_src = BM_UART_SRC_DEFAULT;
    }
    if (out->n_cpus == 0u) {
        out->n_cpus = 1u;
    }
    return BM_OK;
}
