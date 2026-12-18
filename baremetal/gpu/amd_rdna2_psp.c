#include "amd_rdna2_psp.h"

static inline uint16_t psp_rd_le16(const uint8_t * p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int psp_fw_type_is_known(uint32_t fw_type) {
    switch (fw_type) {
        case BM_PSP_FW_TYPE_PSP_TOC:
        case BM_PSP_FW_TYPE_PSP_ASD:
        case BM_PSP_FW_TYPE_RLC_G:
        case BM_PSP_FW_TYPE_CP_MEC:
        case BM_PSP_FW_TYPE_CP_MEC_ME1:
        case BM_PSP_FW_TYPE_CP_MEC_ME2:
        case BM_PSP_FW_TYPE_SDMA0:
            return 1;
        default:
            return 0;
    }
}

static int psp_fw_type_needs_amd_ucode_hdr(uint32_t fw_type) {
    return (fw_type == BM_PSP_FW_TYPE_RLC_G ||
            fw_type == BM_PSP_FW_TYPE_CP_MEC ||
            fw_type == BM_PSP_FW_TYPE_CP_MEC_ME1 ||
            fw_type == BM_PSP_FW_TYPE_CP_MEC_ME2 ||
            fw_type == BM_PSP_FW_TYPE_SDMA0);
}

int bm_rdna2_validate_amd_ucode_hdr(
    const uint8_t * blob,
    size_t len,
    uint32_t * out_ucode_off,
    uint32_t * out_ucode_size,
    uint32_t * out_ucode_ver)
{
    if (out_ucode_off) *out_ucode_off = 0u;
    if (out_ucode_size) *out_ucode_size = 0u;
    if (out_ucode_ver) *out_ucode_ver = 0u;

    if (!blob || len < BM_AMD_COMMON_FW_HDR_MIN) {
        return BM_ERR_TRUNCATED;
    }

    /*
     * Upstream Linux struct common_firmware_header (amdgpu_ucode.h):
     *   [0..3]   uint32_t size_bytes
     *   [4..7]   uint32_t header_size_bytes
     *   [8..9]   uint16_t header_version_major
     *   [10..11] uint16_t header_version_minor
     *   [12..13] uint16_t ip_version_major
     *   [14..15] uint16_t ip_version_minor
     *   [16..19] uint32_t ucode_version
     *   [20..23] uint32_t ucode_size_bytes
     *   [24..27] uint32_t ucode_array_offset_bytes
     *   [28..31] uint32_t crc32
     */
    const uint32_t size_bytes = bm_read_le32(blob + 0u);
    const uint32_t hdr_size = bm_read_le32(blob + 4u);
    const uint16_t hdr_ver_major = psp_rd_le16(blob + 8u);
    const uint32_t ucode_ver = bm_read_le32(blob + 16u);
    const uint32_t ucode_size = bm_read_le32(blob + 20u);
    const uint32_t ucode_off = bm_read_le32(blob + 24u);

    if (hdr_ver_major == 0u || hdr_size < BM_AMD_COMMON_FW_HDR_MIN) {
        return BM_ERR_GPU;
    }
    if (size_bytes < hdr_size || (size_t)size_bytes > len) {
        return BM_ERR_TRUNCATED;
    }
    if (ucode_size == 0u || ucode_off < hdr_size) {
        return BM_ERR_GPU;
    }
    uint64_t ucode_end = 0ull;
    if (!bm_checked_add_u64((uint64_t)ucode_off, (uint64_t)ucode_size, &ucode_end) ||
        ucode_end > (uint64_t)size_bytes ||
        ucode_end > (uint64_t)len) {
        return BM_ERR_TRUNCATED;
    }

    if (out_ucode_off) *out_ucode_off = ucode_off;
    if (out_ucode_size) *out_ucode_size = ucode_size;
    if (out_ucode_ver) *out_ucode_ver = ucode_ver;
    return BM_OK;
}

int bm_rdna2_psp_parse_bundle(
    const uint8_t * payload,
    size_t payload_len,
    struct bm_rdna2_fw_bundle * out)
{
    if (!payload || !out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (payload_len < BM_RDNA2_FW_BUNDLE_HDR_SIZE) {
        return BM_ERR_TRUNCATED;
    }

    const uint32_t magic = bm_read_le32(payload + 0u);
    const uint32_t n_entries = bm_read_le32(payload + 4u);
    const uint32_t flags = bm_read_le32(payload + 8u);
    const uint32_t reserved = bm_read_le32(payload + 12u);

    if (magic != BM_RDNA2_FW_BUNDLE_MAGIC || reserved != 0u) {
        return BM_ERR_GPU;
    }
    if (n_entries == 0u || n_entries > BM_RDNA2_FW_MAX_ENTRIES) {
        return BM_ERR_GPU;
    }

    const size_t table_end = BM_RDNA2_FW_BUNDLE_HDR_SIZE +
                             (size_t)n_entries * BM_RDNA2_FW_ENTRY_SIZE;
    if (table_end > payload_len) {
        return BM_ERR_TRUNCATED;
    }

    out->n_entries = n_entries;
    out->flags = flags;

    for (uint32_t i = 0u; i < n_entries; ++i) {
        const uint8_t * ep = payload + BM_RDNA2_FW_BUNDLE_HDR_SIZE +
                             (size_t)i * BM_RDNA2_FW_ENTRY_SIZE;
        const uint32_t fw_type = bm_read_le32(ep + 0u);
        const uint32_t data_off = bm_read_le32(ep + 4u);
        const uint32_t data_sz = bm_read_le32(ep + 8u);
        const uint32_t ucode_ver = bm_read_le32(ep + 12u);

        if (!psp_fw_type_is_known(fw_type) || data_sz == 0u) {
            return BM_ERR_GPU;
        }
        if ((data_off & (BM_RDNA2_FW_ENTRY_ALIGN - 1u)) != 0u ||
            (size_t)data_off < table_end) {
            return BM_ERR_GPU;
        }

        uint64_t end64 = 0ull;
        if (!bm_checked_add_u64((uint64_t)data_off, (uint64_t)data_sz, &end64) ||
            end64 > (uint64_t)payload_len) {
            return BM_ERR_TRUNCATED;
        }

        /* Reject duplicate fw_type or overlapping data extents */
        for (uint32_t j = 0u; j < i; ++j) {
            const struct bm_rdna2_fw_component * prev = &out->entries[j];
            if (prev->fw_type == fw_type) {
                return BM_ERR_GPU;
            }
            const uint64_t p_start = (uint64_t)prev->data_offset;
            const uint64_t p_end = p_start + (uint64_t)prev->data_size;
            if ((uint64_t)data_off < p_end && p_start < end64) {
                return BM_ERR_GPU;
            }
        }

        /* Independent SHA-256 verification of this component payload */
        const uint8_t * comp_ptr = payload + data_off;
        uint8_t actual_sha[32];
        bm_sha256(comp_ptr, (size_t)data_sz, actual_sha);
        if (bm_memcmp(actual_sha, ep + 16u, 32u) != 0) {
            return BM_ERR_HASH;
        }

        uint32_t u_off = 0u;
        uint32_t u_sz = data_sz;
        uint32_t u_ver = ucode_ver;
        if (psp_fw_type_needs_amd_ucode_hdr(fw_type)) {
            int hdr_rc = bm_rdna2_validate_amd_ucode_hdr(
                comp_ptr, (size_t)data_sz, &u_off, &u_sz, &u_ver);
            if (hdr_rc != BM_OK) {
                return hdr_rc;
            }
        } else if (fw_type == BM_PSP_FW_TYPE_PSP_TOC ||
                   fw_type == BM_PSP_FW_TYPE_PSP_ASD) {
            /*
             * Real Linux amdgpu vangogh_toc.bin / vangogh_asd.bin wrap the signed PSP
             * payload inside a 256-byte psp_firmware_header_v1_0 (common_firmware_header).
             * Unwrap when present; retain raw extent for pre-stripped blobs.
             */
            uint32_t opt_off = 0u;
            uint32_t opt_sz = 0u;
            uint32_t opt_ver = 0u;
            if (bm_rdna2_validate_amd_ucode_hdr(
                    comp_ptr, (size_t)data_sz, &opt_off, &opt_sz, &opt_ver) == BM_OK) {
                u_off = opt_off;
                u_sz = opt_sz;
                u_ver = opt_ver;
            }
        }

        struct bm_rdna2_fw_component * dst = &out->entries[i];
        dst->fw_type = fw_type;
        dst->data_offset = data_off;
        dst->data_size = data_sz;
        dst->ucode_offset = u_off;
        dst->ucode_size = u_sz;
        dst->ucode_version = u_ver;
        dst->data_ptr = comp_ptr;
        bm_memcpy(dst->sha256, ep + 16u, 32u);

        switch (fw_type) {
            case BM_PSP_FW_TYPE_PSP_TOC:    out->has_toc = 1u; break;
            case BM_PSP_FW_TYPE_PSP_ASD:    out->has_asd = 1u; break;
            case BM_PSP_FW_TYPE_RLC_G:      out->has_rlc = 1u; break;
            case BM_PSP_FW_TYPE_CP_MEC_ME1: out->has_mec1 = 1u; break;
            case BM_PSP_FW_TYPE_CP_MEC_ME2: out->has_mec2 = 1u; break;
            case BM_PSP_FW_TYPE_SDMA0:      out->has_sdma0 = 1u; break;
            default: break;
        }
    }

    /* Van Gogh compute bring-up requires PSP TOC + RLC_G + CP_MEC_ME1 */
    if (!out->has_toc || !out->has_rlc || !out->has_mec1) {
        return BM_ERR_GPU;
    }

    return BM_OK;
}

const struct bm_rdna2_fw_component * bm_rdna2_psp_find_component(
    const struct bm_rdna2_fw_bundle * bundle,
    uint32_t fw_type)
{
    if (!bundle) {
        return NULL;
    }
    const uint32_t n = (bundle->n_entries <= BM_RDNA2_FW_MAX_ENTRIES)
        ? bundle->n_entries
        : BM_RDNA2_FW_MAX_ENTRIES;
    for (uint32_t i = 0u; i < n; ++i) {
        if (bundle->entries[i].fw_type == fw_type) {
            return &bundle->entries[i];
        }
    }
    return NULL;
}

int bm_rdna2_psp_ring_init(
    struct bm_psp_ring * ring,
    struct bm_psp_rb_frame * frames,
    uint32_t capacity,
    volatile uint32_t * fence_mem)
{
    if (!ring || !frames || !fence_mem) {
        return BM_ERR_ARG;
    }
    if (capacity < 4u || (capacity & (capacity - 1u)) != 0u) {
        return BM_ERR_ARG;
    }
    bm_memset(ring, 0, sizeof(*ring));
    bm_memset(frames, 0, (size_t)capacity * sizeof(struct bm_psp_rb_frame));
    *fence_mem = 0u;

    ring->frames = frames;
    ring->fence_mem = fence_mem;
    ring->capacity = capacity;
    ring->mask = capacity - 1u;
    ring->next_fence = 1u;
    return BM_OK;
}

uint32_t bm_rdna2_psp_ring_pending(const struct bm_psp_ring * ring) {
    if (!ring) {
        return 0u;
    }
    return (uint32_t)(ring->wptr - ring->rptr);
}

uint32_t bm_rdna2_psp_ring_space(const struct bm_psp_ring * ring) {
    if (!ring) {
        return 0u;
    }
    const uint32_t used = bm_rdna2_psp_ring_pending(ring);
    return (used >= ring->capacity) ? 0u : (ring->capacity - used);
}

static void psp_push_frame(
    struct bm_psp_ring * ring,
    struct bm_psp_cmd_buf * cmd)
{
    const uint64_t cmd_pa = (uint64_t)(uintptr_t)cmd;
    const uint64_t fence_pa = (uint64_t)(uintptr_t)ring->fence_mem;
    const uint32_t fence_val = ring->next_fence++;

    struct bm_psp_rb_frame * f = &ring->frames[ring->wptr & ring->mask];
    bm_memset(f, 0, sizeof(*f));
    f->cmd_buf_addr_lo = (uint32_t)(cmd_pa & 0xFFFFFFFFull);
    f->cmd_buf_addr_hi = (uint32_t)(cmd_pa >> 32);
    f->cmd_buf_size = (uint32_t)sizeof(struct bm_psp_cmd_buf);
    f->fence_addr_lo = (uint32_t)(fence_pa & 0xFFFFFFFFull);
    f->fence_addr_hi = (uint32_t)(fence_pa >> 32);
    f->fence_value = fence_val;

    ring->wptr += 1u;
    ring->last_fence = fence_val;
}

static void psp_fill_cmd_addr_size(
    struct bm_psp_cmd_buf * cmd,
    uint32_t cmd_id,
    uint64_t buf_pa,
    uint32_t buf_sz)
{
    bm_memset(cmd, 0, sizeof(*cmd));
    cmd->buf_size = (uint32_t)sizeof(struct bm_psp_cmd_buf);
    cmd->buf_version = 1u;
    cmd->cmd_id = cmd_id;
    cmd->param0 = (uint32_t)(buf_pa & 0xFFFFFFFFull);
    cmd->param1 = (uint32_t)(buf_pa >> 32);
    cmd->param2 = buf_sz;
}

static void psp_fill_load_ip_fw(
    struct bm_psp_cmd_buf * cmd,
    const struct bm_rdna2_fw_component * comp)
{
    const uint64_t ucode_pa = (uint64_t)(uintptr_t)(comp->data_ptr + comp->ucode_offset);
    bm_memset(cmd, 0, sizeof(*cmd));
    cmd->buf_size = (uint32_t)sizeof(struct bm_psp_cmd_buf);
    cmd->buf_version = 1u;
    cmd->cmd_id = BM_PSP_CMD_LOAD_IP_FW;
    cmd->param0 = (uint32_t)(ucode_pa & 0xFFFFFFFFull);
    cmd->param1 = (uint32_t)(ucode_pa >> 32);
    cmd->param2 = comp->fw_type;
    cmd->param3 = comp->ucode_size;
}

int bm_rdna2_psp_stage_bringup(
    struct bm_psp_ring * ring,
    struct bm_psp_cmd_buf * cmd_pool,
    uint32_t cmd_pool_cap,
    const struct bm_rdna2_fw_bundle * bundle,
    uint64_t tmr_phys,
    uint32_t tmr_size,
    uint32_t * out_staged_cmds)
{
    if (out_staged_cmds) {
        *out_staged_cmds = 0u;
    }
    if (!ring || !ring->frames || !ring->fence_mem || !cmd_pool || !bundle) {
        return BM_ERR_ARG;
    }
    if (tmr_phys == 0ull || (tmr_phys & (BM_PSP_TMR_ALIGN - 1ull)) != 0ull || tmr_size == 0u) {
        return BM_ERR_ARG;
    }

    const struct bm_rdna2_fw_component * toc = bm_rdna2_psp_find_component(bundle, BM_PSP_FW_TYPE_PSP_TOC);
    const struct bm_rdna2_fw_component * asd = bm_rdna2_psp_find_component(bundle, BM_PSP_FW_TYPE_PSP_ASD);
    const struct bm_rdna2_fw_component * rlc = bm_rdna2_psp_find_component(bundle, BM_PSP_FW_TYPE_RLC_G);
    const struct bm_rdna2_fw_component * mec1 = bm_rdna2_psp_find_component(bundle, BM_PSP_FW_TYPE_CP_MEC_ME1);
    const struct bm_rdna2_fw_component * mec2 = bm_rdna2_psp_find_component(bundle, BM_PSP_FW_TYPE_CP_MEC_ME2);
    const struct bm_rdna2_fw_component * sdma0 = bm_rdna2_psp_find_component(bundle, BM_PSP_FW_TYPE_SDMA0);

    if (!toc || !rlc || !mec1) {
        return BM_ERR_GPU;
    }

    /* Count exact number of commands BEFORE mutating ring or command pool */
    uint32_t needed = 4u; /* LOAD_TOC + SETUP_TMR + RLC_G + CP_MEC_ME1 */
    if (asd) needed += 1u;
    if (mec2) needed += 1u;
    if (sdma0) needed += 1u;

    if (needed > cmd_pool_cap || bm_rdna2_psp_ring_space(ring) < needed) {
        return BM_ERR_OOM;
    }

    uint32_t ci = 0u;

    /* 1. LOAD_TOC (unwraps psp_firmware_header_v1_0 when present) */
    psp_fill_cmd_addr_size(
        &cmd_pool[ci],
        BM_PSP_CMD_LOAD_TOC,
        (uint64_t)(uintptr_t)(toc->data_ptr + toc->ucode_offset),
        toc->ucode_size);
    psp_push_frame(ring, &cmd_pool[ci++]);

    /* 2. SETUP_TMR */
    psp_fill_cmd_addr_size(
        &cmd_pool[ci],
        BM_PSP_CMD_SETUP_TMR,
        tmr_phys,
        tmr_size);
    psp_push_frame(ring, &cmd_pool[ci++]);

    /* 3. Optional LOAD_ASD (unwraps psp_firmware_header_v1_0 when present) */
    if (asd) {
        psp_fill_cmd_addr_size(
            &cmd_pool[ci],
            BM_PSP_CMD_LOAD_ASD,
            (uint64_t)(uintptr_t)(asd->data_ptr + asd->ucode_offset),
            asd->ucode_size);
        psp_push_frame(ring, &cmd_pool[ci++]);
    }

    /* 4. LOAD_IP_FW(RLC_G) */
    psp_fill_load_ip_fw(&cmd_pool[ci], rlc);
    psp_push_frame(ring, &cmd_pool[ci++]);

    /* 5. LOAD_IP_FW(CP_MEC_ME1) */
    psp_fill_load_ip_fw(&cmd_pool[ci], mec1);
    psp_push_frame(ring, &cmd_pool[ci++]);

    /* 6. Optional LOAD_IP_FW(CP_MEC_ME2) */
    if (mec2) {
        psp_fill_load_ip_fw(&cmd_pool[ci], mec2);
        psp_push_frame(ring, &cmd_pool[ci++]);
    }

    /* 7. Optional LOAD_IP_FW(SDMA0) */
    if (sdma0) {
        psp_fill_load_ip_fw(&cmd_pool[ci], sdma0);
        psp_push_frame(ring, &cmd_pool[ci++]);
    }

    if (out_staged_cmds) {
        *out_staged_cmds = ci;
    }
    return BM_OK;
}

static int psp_poll_c2p_ready(
    const struct bm_rdna2_mmio_ops * mmio,
    uint32_t reg_dw,
    uint32_t poll_iters,
    uint32_t * out_val)
{
    uint32_t val = 0u;
    for (uint32_t iter = 0u; iter < poll_iters; ++iter) {
        val = mmio->read32(mmio->ctx, reg_dw);
        if ((val & BM_PSP_C2PMSG_READY_BIT) != 0u) {
            if (out_val) *out_val = val;
            return BM_OK;
        }
        if (mmio->udelay) {
            mmio->udelay(mmio->ctx, BM_PSP_POLL_STEP_US);
        }
    }
    if (out_val) *out_val = val;
    return BM_ERR_IO;
}

int bm_rdna2_psp_mmio_submit_bringup(
    const struct bm_rdna2_mmio_ops * mmio,
    struct bm_psp_ring * ring,
    struct bm_psp_cmd_buf * cmd_pool,
    uint32_t n_staged,
    uint32_t poll_iters,
    struct bm_psp_mmio_result * out_res)
{
    if (out_res) {
        bm_memset(out_res, 0, sizeof(*out_res));
    }
    if (!mmio || !mmio->read32 || !mmio->write32 ||
        !ring || !ring->frames || !ring->fence_mem || !cmd_pool ||
        n_staged == 0u || n_staged > BM_PSP_MAX_STAGED_CMDS ||
        n_staged > bm_rdna2_psp_ring_pending(ring) ||
        poll_iters == 0u) {
        return BM_ERR_ARG;
    }

    /* 1. Wait for Van Gogh PSP v11.5 bootloader readiness on C2PMSG_35 */
    uint32_t bl_val = 0u;
    if (psp_poll_c2p_ready(mmio, BM_RDNA2_MM_MP0_SMN_C2PMSG_35, poll_iters, &bl_val) != BM_OK) {
        if (out_res) {
            out_res->bl_ready_reg = bl_val;
            out_res->timed_out = 1u;
        }
        return BM_ERR_GPU;
    }
    if (out_res) {
        out_res->bl_ready_reg = bl_val;
    }

    /* 2. Program PSP KM ring descriptor (C2PMSG_69..71) and trigger ring create (C2PMSG_64) */
    const uint64_t ring_pa = (uint64_t)(uintptr_t)ring->frames;
    const uint32_t ring_bytes = ring->capacity * (uint32_t)sizeof(struct bm_psp_rb_frame);
    mmio->write32(mmio->ctx, BM_RDNA2_MM_MP0_SMN_C2PMSG_69, (uint32_t)(ring_pa & 0xFFFFFFFFull));
    mmio->write32(mmio->ctx, BM_RDNA2_MM_MP0_SMN_C2PMSG_70, (uint32_t)(ring_pa >> 32));
    mmio->write32(mmio->ctx, BM_RDNA2_MM_MP0_SMN_C2PMSG_71, ring_bytes);
    mmio->write32(mmio->ctx, BM_RDNA2_MM_MP0_SMN_C2PMSG_64,
                  (BM_PSP_RING_TYPE_KM << BM_PSP_RING_CREATE_SHIFT));

    uint32_t ring_ctrl = 0u;
    if (psp_poll_c2p_ready(mmio, BM_RDNA2_MM_MP0_SMN_C2PMSG_64, poll_iters, &ring_ctrl) != BM_OK) {
        if (out_res) {
            out_res->ring_ctrl_reg = ring_ctrl;
            out_res->timed_out = 1u;
        }
        return BM_ERR_GPU;
    }
    if (out_res) {
        out_res->ring_ctrl_reg = ring_ctrl;
    }
    if ((ring_ctrl & BM_PSP_C2PMSG_STATUS_MASK) != 0u) {
        return BM_ERR_GPU;
    }

    /* Reset doorbell wptr to 0 before ringing staged frames */
    mmio->write32(mmio->ctx, BM_RDNA2_MM_MP0_SMN_C2PMSG_67, 0u);

    /* 3. Submit each staged command frame sequentially via C2PMSG_67 (wptr in dwords) */
    const uint32_t frame_dwords = (uint32_t)(sizeof(struct bm_psp_rb_frame) / sizeof(uint32_t));
    for (uint32_t i = 0u; i < n_staged; ++i) {
        const uint32_t slot = ring->rptr & ring->mask;
        const uint32_t expected_fence = ring->frames[slot].fence_value;
        const uint32_t cmd_id = cmd_pool[i].cmd_id;
        if (expected_fence == 0u) {
            return BM_ERR_GPU;
        }
        if (out_res) {
            out_res->last_cmd_id = cmd_id;
        }

        const uint32_t next_wptr_dw = ((slot + 1u) & ring->mask) * frame_dwords;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        mmio->write32(mmio->ctx, BM_RDNA2_MM_MP0_SMN_C2PMSG_67, next_wptr_dw);

        uint32_t done = 0u;
        for (uint32_t iter = 0u; iter < poll_iters; ++iter) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (*ring->fence_mem >= expected_fence) {
                done = 1u;
                break;
            }
            if (mmio->udelay) {
                mmio->udelay(mmio->ctx, BM_PSP_POLL_STEP_US);
            }
        }
        if (!done) {
            if (out_res) {
                out_res->timed_out = 1u;
            }
            return BM_ERR_GPU;
        }

        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint32_t status = cmd_pool[i].resp_status;
        if (out_res) {
            out_res->last_resp_status = status;
        }
        if (status != 0u) {
            return BM_ERR_GPU;
        }

        ring->rptr += 1u;
        if (out_res) {
            out_res->cmds_completed += 1u;
        }
    }

    return BM_OK;
}
