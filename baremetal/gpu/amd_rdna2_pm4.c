#include "gpu.h"

/*
 * Native RDNA2 (gfx1033 / GFX10.3) Wave32 compute smoke kernels.
 * Every instruction word is verified against LLVM AMDGPU GFX10 MC encodings:
 *   - llvm/test/MC/AMDGPU/sopp.s
 *   - llvm/test/MC/AMDGPU/gfx10_asm_vop2.s
 *   - llvm/test/MC/AMDGPU/flat-global.s
 *
 * 256-byte alignment matches AMD COMPUTE_PGM_LO/HI (address >> 8) requirement.
 */

_Alignas(256) const uint32_t bm_rdna2_shader_noop_fence[BM_RDNA2_SHADER_NOOP_FENCE_DWORDS] = {
    /* s_endpgm ; encoding: [0x00, 0x00, 0x81, 0xbf] */
    0xBF810000u
};

/*
 * Wave32 single-workgroup buffer scale kernel:
 *   Inputs:
 *     s[0:1] = COMPUTE_USER_DATA_0..1 = 64-bit GPU VA of float *buf
 *     s2     = COMPUTE_USER_DATA_2    = 32-bit IEEE-754 float scale
 *     v0     = hardware workitem_id_x (0..31 in Wave32 mode, TIDIG_COMP_CNT=0)
 *   Effect:
 *     buf[v0] = buf[v0] * scale
 */
_Alignas(256) const uint32_t bm_rdna2_shader_f32_scale[BM_RDNA2_SHADER_F32_SCALE_DWORDS] = {
    /* v_lshlrev_b32_e32 v1, 2, v0          ; [0x82, 0x00, 0x02, 0x34] */
    0x34020082u,
    /* global_load_dword v2, v1, s[0:1]     ; [0x00, 0x80, 0x30, 0xdc, 0x01, 0x00, 0x00, 0x02] */
    0xDC308000u,
    0x02000001u,
    /* s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0) ; [0x00, 0x00, 0x8c, 0xbf] */
    0xBF8C0000u,
    /* v_mul_f32_e32 v2, s2, v2             ; [0x02, 0x04, 0x04, 0x10] */
    0x10040402u,
    /* global_store_dword v1, v2, s[0:1]    ; [0x00, 0x80, 0x70, 0xdc, 0x01, 0x02, 0x00, 0x00] */
    0xDC708000u,
    0x00000201u,
    /* GFX10 tracks global stores in vscnt (not vmcnt); packet-level RELEASE_MEM EOP drains stores */
    /* s_endpgm                             ; [0x00, 0x00, 0x81, 0xbf] */
    0xBF810000u
};

static uint32_t rdna2_log2_pow2_u32(uint32_t v) {
    uint32_t lg = 0u;
    while (v > 1u) {
        v >>= 1u;
        ++lg;
    }
    return lg;
}

int bm_rdna2_is_rdna2_device(uint16_t vendor_id, uint16_t device_id) {
    if (vendor_id != BM_PCI_VENDOR_AMD) {
        return 0;
    }
    if (device_id == BM_PCI_DEV_VANGOGH || device_id == BM_PCI_DEV_VANGOGH_ALT) {
        return 1;
    }
    /* Navi21/22/23/24 (0x73A0..0x73FF, 0x7420..0x743F) and Rembrandt/Mendocino/Raphael RDNA2 APUs */
    if ((device_id >= 0x73A0u && device_id <= 0x73FFu) ||
        (device_id >= 0x7420u && device_id <= 0x743Fu) ||
        device_id == 0x1681u || device_id == 0x1506u || device_id == 0x164Eu) {
        return 1;
    }
    return 0;
}

int bm_rdna2_classify_bars(const struct bm_pci_device * dev, struct bm_rdna2_apertures * out) {
    if (!dev || !out) {
        return BM_ERR_ARG;
    }
    bm_memset(out, 0, sizeof(*out));

    if (dev->vendor_id != BM_PCI_VENDOR_AMD) {
        return BM_ERR_PCI;
    }

    out->is_vangogh = (dev->device_id == BM_PCI_DEV_VANGOGH ||
                       dev->device_id == BM_PCI_DEV_VANGOGH_ALT) ? 1u : 0u;
    out->is_rdna2 = bm_rdna2_is_rdna2_device(dev->vendor_id, dev->device_id) ? 1u : 0u;

    /* BAR0: 64-bit prefetchable VRAM / UMA framebuffer aperture */
    if (dev->bars[0].valid && !dev->bars[0].is_io) {
        out->vram_base = dev->bars[0].base;
        out->vram_size = dev->bars[0].size;
        out->vram_valid = 1u;
    }

    /* BAR2: 64-bit prefetchable Doorbell aperture */
    if (dev->bars[2].valid && !dev->bars[2].is_io) {
        out->doorbell_base = dev->bars[2].base;
        out->doorbell_size = dev->bars[2].size;
        out->doorbell_valid = 1u;
    }

    /* BAR5: 32-bit non-prefetchable MMIO Register aperture */
    if (dev->bars[5].valid && !dev->bars[5].is_io && !dev->bars[5].prefetchable) {
        out->mmio_base = dev->bars[5].base;
        out->mmio_size = dev->bars[5].size;
        out->mmio_valid = 1u;
    }

    if (!out->mmio_valid) {
        return BM_ERR_PCI;
    }
    return BM_OK;
}

int bm_rdna2_mqd_init(struct bm_rdna2_mqd * mqd, const struct bm_rdna2_mqd_config * cfg) {
    if (!mqd || !cfg) {
        return BM_ERR_ARG;
    }
    if ((((uintptr_t)mqd) & (BM_RDNA2_MQD_ALIGN - 1u)) != 0u) {
        return BM_ERR_ARG;
    }
    if (cfg->mqd_gpu_va == 0ull || (cfg->mqd_gpu_va & (BM_RDNA2_MQD_ALIGN - 1ull)) != 0ull) {
        return BM_ERR_ARG;
    }
    if (cfg->ring_gpu_va == 0ull || (cfg->ring_gpu_va & (BM_RDNA2_MQD_ALIGN - 1ull)) != 0ull) {
        return BM_ERR_ARG;
    }
    if (cfg->ring_size_bytes < BM_RDNA2_RING_MIN_BYTES ||
        cfg->ring_size_bytes > BM_RDNA2_RING_MAX_BYTES ||
        (cfg->ring_size_bytes & (cfg->ring_size_bytes - 1u)) != 0u) {
        return BM_ERR_ARG;
    }
    if ((cfg->rptr_report_gpu_va & 0x3ull) != 0ull ||
        (cfg->wptr_poll_gpu_va & 0x3ull) != 0ull) {
        return BM_ERR_ARG;
    }
    if (cfg->eop_gpu_va != 0ull) {
        if ((cfg->eop_gpu_va & (BM_RDNA2_MQD_ALIGN - 1ull)) != 0ull ||
            cfg->eop_size_bytes < BM_RDNA2_RING_MIN_BYTES ||
            cfg->eop_size_bytes > BM_RDNA2_RING_MAX_BYTES ||
            (cfg->eop_size_bytes & (cfg->eop_size_bytes - 1u)) != 0u) {
            return BM_ERR_ARG;
        }
    }
    if (cfg->vmid > 15u || cfg->endian_swap > 3u || cfg->doorbell_offset > 0x03FFFFFFu) {
        return BM_ERR_ARG;
    }

    bm_memset(mqd, 0, sizeof(*mqd));

    /* Compute static shader engine masks & header (gfx_v10_0_compute_mqd_init) */
    mqd->header = BM_RDNA2_MQD_HEADER;
    mqd->compute_pipelinestat_enable = 1u;
    mqd->compute_static_thread_mgmt_se0 = 0xFFFFFFFFu;
    mqd->compute_static_thread_mgmt_se1 = 0xFFFFFFFFu;
    mqd->compute_static_thread_mgmt_se2 = 0xFFFFFFFFu;
    mqd->compute_static_thread_mgmt_se3 = 0xFFFFFFFFu;
    mqd->compute_misc_reserved = 0x00000003u;

    /* MQD self-pointer & control */
    mqd->cp_mqd_base_addr_lo = (uint32_t)(cfg->mqd_gpu_va & 0xFFFFFFFCull);
    mqd->cp_mqd_base_addr_hi = (uint32_t)(cfg->mqd_gpu_va >> 32);
    mqd->cp_mqd_control = (cfg->vmid & 0xFu);

    /* Process queue (PQ) ring base shifted right by 8 (256-byte units) */
    const uint64_t pq_base_shifted = cfg->ring_gpu_va >> 8;
    mqd->cp_hqd_pq_base_lo = (uint32_t)(pq_base_shifted & 0xFFFFFFFFull);
    mqd->cp_hqd_pq_base_hi = (uint32_t)(pq_base_shifted >> 32);

    /* RPTR writeback & WPTR poll addresses (low bits masked to 4-byte alignment) */
    mqd->cp_hqd_pq_rptr = 0u;
    mqd->cp_hqd_pq_wptr_lo = 0u;
    mqd->cp_hqd_pq_wptr_hi = 0u;
    mqd->cp_hqd_pq_rptr_report_addr_lo = (uint32_t)(cfg->rptr_report_gpu_va & 0xFFFFFFFCull);
    mqd->cp_hqd_pq_rptr_report_addr_hi = (uint32_t)((cfg->rptr_report_gpu_va >> 32) & 0xFFFFull);
    mqd->cp_hqd_pq_wptr_poll_addr_lo = (uint32_t)(cfg->wptr_poll_gpu_va & 0xFFFFFFFCull);
    mqd->cp_hqd_pq_wptr_poll_addr_hi = (uint32_t)((cfg->wptr_poll_gpu_va >> 32) & 0xFFFFull);

    /* PQ control: queue_size = log2(ring_dwords) - 1, rptr_block_size, swap, unord_dispatch */
    const uint32_t ring_dwords = cfg->ring_size_bytes / 4u;
    const uint32_t q_size_field = rdna2_log2_pow2_u32(ring_dwords) - 1u;
    const uint32_t rptr_blk_field = (q_size_field < 9u) ? q_size_field : 9u;
    uint32_t pq_ctrl = BM_RDNA2_PQ_CTRL_QUEUE_SIZE(q_size_field) |
                       BM_RDNA2_PQ_CTRL_RPTR_BLOCK_SIZE(rptr_blk_field) |
                       BM_RDNA2_PQ_CTRL_ENDIAN_SWAP(cfg->endian_swap) |
                       BM_RDNA2_PQ_CTRL_PRIV_STATE |
                       BM_RDNA2_PQ_CTRL_KMD_QUEUE;
    if (cfg->unord_dispatch != 0u) {
        pq_ctrl |= BM_RDNA2_PQ_CTRL_UNORD_DISPATCH;
    }
    mqd->cp_hqd_pq_control = pq_ctrl;

    /* Doorbell control */
    if (cfg->use_doorbell != 0u) {
        mqd->cp_hqd_pq_doorbell_control =
            BM_RDNA2_DOORBELL_CTRL_OFFSET(cfg->doorbell_offset) |
            BM_RDNA2_DOORBELL_CTRL_EN;
    } else {
        mqd->cp_hqd_pq_doorbell_control = 0u;
    }

    /* Persistent state, IB control (MIN_IB_AVAIL_SIZE at bit 20), EOP buffer, quantum, VMID, active */
    mqd->cp_hqd_persistent_state = (0x53u << 8);
    mqd->cp_hqd_ib_control = BM_RDNA2_IB_CTRL_MIN_IB_AVAIL_SIZE(3u);
    if (cfg->eop_gpu_va != 0ull) {
        const uint64_t eop_shifted = cfg->eop_gpu_va >> 8;
        const uint32_t eop_dwords = cfg->eop_size_bytes / 4u;
        mqd->cp_hqd_eop_base_addr_lo = (uint32_t)(eop_shifted & 0xFFFFFFFFull);
        mqd->cp_hqd_eop_base_addr_hi = (uint32_t)(eop_shifted >> 32);
        mqd->cp_hqd_eop_control = BM_RDNA2_EOP_CTRL_EOP_SIZE(rdna2_log2_pow2_u32(eop_dwords) - 1u);
    }
    mqd->cp_hqd_quantum = (1u << 0) | (1u << 4) | (1u << 8);
    mqd->cp_hqd_vmid = cfg->vmid;
    mqd->cp_hqd_active = (cfg->active != 0u) ? 1u : 0u;
    mqd->cp_hqd_dequeue_request = 0u;

    return BM_OK;
}

int bm_rdna2_emit_nop(struct bm_gpu_ring * ring, uint32_t count) {
    if (!ring || !ring->cmd_buf || count == 0u || count > 0x4000u) {
        return BM_ERR_ARG;
    }
    if (bm_gpu_ring_space(ring) < count) {
        return BM_ERR_OOM;
    }
    if (count == 1u) {
        /* 1-dword Type-3 NOP uses count_minus_1 = 0x3FFF (0 payload dwords) */
        return bm_gpu_ring_push(ring, BM_PM4_TYPE3(BM_PM4_OP_NOP, 0x3FFFu));
    }
    /* N >= 2 dwords: header has count_minus_1 = N - 2, followed by N - 1 zero dwords */
    int rc = bm_gpu_ring_push(ring, BM_PM4_TYPE3(BM_PM4_OP_NOP, count - 2u));
    if (rc != BM_OK) {
        return rc;
    }
    for (uint32_t i = 1u; i < count; ++i) {
        rc = bm_gpu_ring_push(ring, 0u);
        if (rc != BM_OK) {
            return rc;
        }
    }
    return BM_OK;
}

int bm_rdna2_emit_set_sh_reg(
    struct bm_gpu_ring * ring,
    uint32_t reg_offset,
    const uint32_t * values,
    uint32_t n_values)
{
    if (!ring || !ring->cmd_buf || !values || n_values == 0u || n_values > 0x3FFEu) {
        return BM_ERR_ARG;
    }
    if (reg_offset < BM_RDNA2_SH_REG_BASE || reg_offset >= BM_RDNA2_SH_REG_END) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)reg_offset + (uint64_t)n_values > (uint64_t)BM_RDNA2_SH_REG_END) {
        return BM_ERR_ARG;
    }

    const uint32_t total_dwords = 2u + n_values;
    if (bm_gpu_ring_space(ring) < total_dwords) {
        return BM_ERR_OOM;
    }

    /* Body = 1 reg_offset dword + n_values dwords -> count_minus_1 = n_values */
    int rc = bm_gpu_ring_push(ring, BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, n_values));
    if (rc != BM_OK) {
        return rc;
    }
    rc = bm_gpu_ring_push(ring, (reg_offset - BM_RDNA2_SH_REG_BASE) & 0xFFFFu);
    if (rc != BM_OK) {
        return rc;
    }
    for (uint32_t i = 0u; i < n_values; ++i) {
        rc = bm_gpu_ring_push(ring, values[i]);
        if (rc != BM_OK) {
            return rc;
        }
    }
    return BM_OK;
}

int bm_rdna2_emit_acquire_mem(struct bm_gpu_ring * ring, uint32_t gcr_cntl) {
    if (!ring || !ring->cmd_buf || (gcr_cntl & ~BM_RDNA2_GCR_MASK) != 0u) {
        return BM_ERR_ARG;
    }
    /* GFX10 PACKET3_ACQUIRE_MEM: 1 header + 7 body dwords = 8 dwords */
    if (bm_gpu_ring_space(ring) < 8u) {
        return BM_ERR_OOM;
    }

    (void)bm_gpu_ring_push(ring, BM_PM4_TYPE3(BM_PM4_OP_ACQUIRE_MEM, 6u));
    (void)bm_gpu_ring_push(ring, 0x00000000u); /* CP_COHER_CNTL (0 on GFX10 GCR path) */
    (void)bm_gpu_ring_push(ring, 0xFFFFFFFFu); /* CP_COHER_SIZE (full range) */
    (void)bm_gpu_ring_push(ring, 0x000000FFu); /* CP_COHER_SIZE_HI (8-bit field) */
    (void)bm_gpu_ring_push(ring, 0x00000000u); /* CP_COHER_BASE_LO */
    (void)bm_gpu_ring_push(ring, 0x00000000u); /* CP_COHER_BASE_HI */
    (void)bm_gpu_ring_push(ring, 0x0000000Au); /* POLL_INTERVAL */
    (void)bm_gpu_ring_push(ring, gcr_cntl & BM_RDNA2_GCR_MASK);
    return BM_OK;
}

int bm_rdna2_emit_dispatch_direct(
    struct bm_gpu_ring * ring,
    uint32_t dim_x,
    uint32_t dim_y,
    uint32_t dim_z,
    uint32_t dispatch_initiator)
{
    if (!ring || !ring->cmd_buf || dim_x == 0u || dim_y == 0u || dim_z == 0u) {
        return BM_ERR_ARG;
    }
    if ((dispatch_initiator & BM_RDNA2_COMPUTE_SHADER_EN) == 0u) {
        return BM_ERR_ARG;
    }
    /* PACKET3_DISPATCH_DIRECT: 1 header + 4 body dwords = 5 dwords */
    if (bm_gpu_ring_space(ring) < 5u) {
        return BM_ERR_OOM;
    }

    (void)bm_gpu_ring_push(ring, BM_PM4_TYPE3(BM_PM4_OP_DISPATCH_DIRECT, 3u));
    (void)bm_gpu_ring_push(ring, dim_x);
    (void)bm_gpu_ring_push(ring, dim_y);
    (void)bm_gpu_ring_push(ring, dim_z);
    (void)bm_gpu_ring_push(ring, dispatch_initiator);
    return BM_OK;
}

int bm_rdna2_emit_release_mem_fence(
    struct bm_gpu_ring * ring,
    uint64_t fence_gpu_va,
    uint64_t fence_val)
{
    if (!ring || !ring->cmd_buf || fence_gpu_va == 0ull || (fence_gpu_va & 0x7ull) != 0ull) {
        return BM_ERR_ARG;
    }
    /* GFX10 PACKET3_RELEASE_MEM: 1 header + 7 body dwords = 8 dwords */
    if (bm_gpu_ring_space(ring) < 8u) {
        return BM_ERR_OOM;
    }

    const uint32_t event_ctl =
        BM_RDNA2_RELEASE_MEM_GCR_SEQ |
        BM_RDNA2_RELEASE_MEM_GCR_GL2_WB |
        BM_RDNA2_RELEASE_MEM_GCR_GLM_INV |
        BM_RDNA2_RELEASE_MEM_GCR_GLM_WB |
        BM_RDNA2_RELEASE_MEM_CACHE_POLICY(3u) |
        BM_RDNA2_RELEASE_MEM_EVENT_TYPE(BM_RDNA2_EVENT_CACHE_FLUSH_AND_INV_TS) |
        BM_RDNA2_RELEASE_MEM_EVENT_INDEX(BM_RDNA2_RELEASE_MEM_EVENT_INDEX_EOP);

    const uint32_t data_ctl =
        BM_RDNA2_RELEASE_MEM_DATA_SEL(BM_RDNA2_RELEASE_MEM_DATA_SEL_IMM64) |
        BM_RDNA2_RELEASE_MEM_INT_SEL(0u) |
        BM_RDNA2_RELEASE_MEM_DST_SEL(0u);

    (void)bm_gpu_ring_push(ring, BM_PM4_TYPE3(BM_PM4_OP_RELEASE_MEM, 6u));
    (void)bm_gpu_ring_push(ring, event_ctl);
    (void)bm_gpu_ring_push(ring, data_ctl);
    (void)bm_gpu_ring_push(ring, (uint32_t)(fence_gpu_va & 0xFFFFFFFFull));
    (void)bm_gpu_ring_push(ring, (uint32_t)(fence_gpu_va >> 32));
    (void)bm_gpu_ring_push(ring, (uint32_t)(fence_val & 0xFFFFFFFFull));
    (void)bm_gpu_ring_push(ring, (uint32_t)(fence_val >> 32));
    (void)bm_gpu_ring_push(ring, 0u);

    ring->last_submitted = fence_val;
    return BM_OK;
}

uint32_t bm_rdna2_compute_dispatch_dwords(uint32_t n_user_data) {
    /*
     * PGM_LO/HI (4) + RSRC1/2 (4) + RSRC3 (3) + NUM_THREAD_X/Y/Z (5)
     * + optional USER_DATA_0..N (2 + N) + ACQUIRE_MEM (8)
     * + DISPATCH_DIRECT (5) + RELEASE_MEM (8)
     */
    const uint32_t base = 4u + 4u + 3u + 5u + 8u + 5u + 8u;
    return (n_user_data > 0u) ? (base + 2u + n_user_data) : base;
}

int bm_rdna2_emit_compute_dispatch(
    struct bm_gpu_ring * ring,
    const struct bm_rdna2_dispatch_desc * desc)
{
    if (!ring || !ring->cmd_buf || !desc) {
        return BM_ERR_ARG;
    }
    if (desc->shader_gpu_va == 0ull || (desc->shader_gpu_va & 0xFFull) != 0ull) {
        return BM_ERR_ARG;
    }
    if (desc->num_thread_x == 0u || desc->num_thread_x > BM_RDNA2_MAX_WG_THREADS ||
        desc->num_thread_y == 0u || desc->num_thread_y > BM_RDNA2_MAX_WG_THREADS ||
        desc->num_thread_z == 0u || desc->num_thread_z > BM_RDNA2_MAX_WG_THREADS) {
        return BM_ERR_ARG;
    }
    const uint64_t wg_threads =
        (uint64_t)desc->num_thread_x *
        (uint64_t)desc->num_thread_y *
        (uint64_t)desc->num_thread_z;
    if (wg_threads == 0ull || wg_threads > (uint64_t)BM_RDNA2_MAX_WG_THREADS) {
        return BM_ERR_ARG;
    }
    if (desc->grid_x == 0u || desc->grid_y == 0u || desc->grid_z == 0u) {
        return BM_ERR_ARG;
    }
    if ((desc->dispatch_initiator & BM_RDNA2_COMPUTE_SHADER_EN) == 0u) {
        return BM_ERR_ARG;
    }
    if ((desc->gcr_cntl & ~BM_RDNA2_GCR_MASK) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_user_data > BM_RDNA2_MAX_USER_DATA) {
        return BM_ERR_ARG;
    }
    if (desc->fence_gpu_va == 0ull || (desc->fence_gpu_va & 0x7ull) != 0ull) {
        return BM_ERR_ARG;
    }

    /* Atomic space check BEFORE emitting any dword so partial packets can never corrupt ring */
    const uint32_t needed = bm_rdna2_compute_dispatch_dwords(desc->n_user_data);
    if (bm_gpu_ring_space(ring) < needed) {
        return BM_ERR_OOM;
    }

    const uint64_t pgm_shifted = desc->shader_gpu_va >> 8;
    const uint32_t pgm_regs[2] = {
        (uint32_t)(pgm_shifted & 0xFFFFFFFFull),
        (uint32_t)(pgm_shifted >> 32)
    };
    const uint32_t rsrc12_regs[2] = { desc->rsrc1, desc->rsrc2 };
    const uint32_t rsrc3_reg[1] = { desc->rsrc3 };
    const uint32_t num_threads[3] = {
        desc->num_thread_x,
        desc->num_thread_y,
        desc->num_thread_z
    };

    int rc = bm_rdna2_emit_set_sh_reg(ring, BM_RDNA2_REG_COMPUTE_PGM_LO, pgm_regs, 2u);
    if (rc != BM_OK) return rc;

    rc = bm_rdna2_emit_set_sh_reg(ring, BM_RDNA2_REG_COMPUTE_PGM_RSRC1, rsrc12_regs, 2u);
    if (rc != BM_OK) return rc;

    rc = bm_rdna2_emit_set_sh_reg(ring, BM_RDNA2_REG_COMPUTE_PGM_RSRC3, rsrc3_reg, 1u);
    if (rc != BM_OK) return rc;

    rc = bm_rdna2_emit_set_sh_reg(ring, BM_RDNA2_REG_COMPUTE_NUM_THREAD_X, num_threads, 3u);
    if (rc != BM_OK) return rc;

    if (desc->n_user_data > 0u) {
        rc = bm_rdna2_emit_set_sh_reg(
            ring,
            BM_RDNA2_REG_COMPUTE_USER_DATA_0,
            desc->user_data,
            desc->n_user_data);
        if (rc != BM_OK) return rc;
    }

    rc = bm_rdna2_emit_acquire_mem(ring, desc->gcr_cntl);
    if (rc != BM_OK) return rc;

    rc = bm_rdna2_emit_dispatch_direct(
        ring,
        desc->grid_x,
        desc->grid_y,
        desc->grid_z,
        desc->dispatch_initiator);
    if (rc != BM_OK) return rc;

    return bm_rdna2_emit_release_mem_fence(ring, desc->fence_gpu_va, desc->fence_val);
}
