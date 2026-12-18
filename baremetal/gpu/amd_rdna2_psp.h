#ifndef SANDRUNE_BM_AMD_RDNA2_PSP_H
#define SANDRUNE_BM_AMD_RDNA2_PSP_H

#include "bm.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMD RDNA2 Van Gogh (Steam Deck 1002:163F / 1002:1435) PSP v11.5
 * Multi-Component SRFW v2 Firmware Bundle Parser & PSP Ring Command Encoder.
 *
 * Register offsets and command layouts follow upstream Linux amdgpu headers:
 *   - drivers/gpu/drm/amd/include/vangogh_ip_offset.h (MP0_BASE 0x16000)
 *   - drivers/gpu/drm/amd/include/asic_reg/mp/mp_11_5_0_offset.h
 *   - drivers/gpu/drm/amd/amdgpu/psp_gfx_if.h
 *   - drivers/gpu/drm/amd/amdgpu/amdgpu_ucode.h
 */

/* Van Gogh MP0 (PSP v11.5) BAR5 dword register offsets */
#define BM_RDNA2_MP0_BASE_DW          0x16000u
#define BM_RDNA2_MM_MP0_SMN_C2PMSG_35 (BM_RDNA2_MP0_BASE_DW + 0x0063u)
#define BM_RDNA2_MM_MP0_SMN_C2PMSG_64 (BM_RDNA2_MP0_BASE_DW + 0x0080u)
#define BM_RDNA2_MM_MP0_SMN_C2PMSG_67 (BM_RDNA2_MP0_BASE_DW + 0x0083u)
#define BM_RDNA2_MM_MP0_SMN_C2PMSG_69 (BM_RDNA2_MP0_BASE_DW + 0x0085u)
#define BM_RDNA2_MM_MP0_SMN_C2PMSG_70 (BM_RDNA2_MP0_BASE_DW + 0x0086u)
#define BM_RDNA2_MM_MP0_SMN_C2PMSG_71 (BM_RDNA2_MP0_BASE_DW + 0x0087u)

/* Upstream psp_gfx_cmd_id values (psp_gfx_if.h) */
#define BM_PSP_CMD_LOAD_TA    0x00000001u
#define BM_PSP_CMD_LOAD_ASD   0x00000004u
#define BM_PSP_CMD_SETUP_TMR  0x00000005u
#define BM_PSP_CMD_LOAD_IP_FW 0x00000006u
#define BM_PSP_CMD_LOAD_TOC   0x0000000Eu

/* Upstream psp_gfx_fw_type values + bundle role tags */
#define BM_PSP_FW_TYPE_CP_MEC     4u
#define BM_PSP_FW_TYPE_CP_MEC_ME1 5u
#define BM_PSP_FW_TYPE_CP_MEC_ME2 6u
#define BM_PSP_FW_TYPE_RLC_G      13u
#define BM_PSP_FW_TYPE_SDMA0      14u
#define BM_PSP_FW_TYPE_PSP_ASD    0xFDu
#define BM_PSP_FW_TYPE_PSP_TOC    0xFEu

/* SRFW v2 Van Gogh bundle container constants */
#define BM_RDNA2_FW_BUNDLE_MAGIC    0x32424756u /* "VGB2" little-endian */
#define BM_RDNA2_FW_BUNDLE_HDR_SIZE 16u
#define BM_RDNA2_FW_ENTRY_SIZE      48u
#define BM_RDNA2_FW_MAX_ENTRIES     8u
#define BM_RDNA2_FW_ENTRY_ALIGN     256u
#define BM_AMD_COMMON_FW_HDR_MIN    32u

/* PSP GFX ring & command buffer sizing */
#define BM_PSP_RING_FRAMES        16u
#define BM_PSP_RING_ALIGN         4096u
#define BM_PSP_CMD_ALIGN          64u
#define BM_PSP_MAX_STAGED_CMDS    8u
#define BM_PSP_TMR_DEFAULT_BYTES  (4u * 1024u * 1024u)
#define BM_PSP_TMR_ALIGN          (1024u * 1024u)

/* Van Gogh MP0 PSP v11.5 MMIO handshake constants (psp_v11_0.c) */
#define BM_PSP_C2PMSG_READY_BIT   0x80000000u
#define BM_PSP_C2PMSG_STATUS_MASK 0x0000FFFFu
#define BM_PSP_RING_TYPE_KM       2u
#define BM_PSP_RING_CREATE_SHIFT  16u
#define BM_PSP_POLL_STEP_US       10u
#define BM_PSP_DEFAULT_POLL_ITERS 50000u

/* Injectable BAR5 MMIO transport (real UC MMIO on silicon; mockable in hosted tests) */
struct bm_rdna2_mmio_ops {
    void * ctx;
    uint32_t (*read32)(void * ctx, uint32_t reg_dw_offset);
    void (*write32)(void * ctx, uint32_t reg_dw_offset, uint32_t val);
    void (*udelay)(void * ctx, uint32_t usec);
};

/* Execution receipt for PSP v11.5 MMIO ring create + sequential command submission */
struct bm_psp_mmio_result {
    uint32_t bl_ready_reg;
    uint32_t ring_ctrl_reg;
    uint32_t cmds_completed;
    uint32_t last_cmd_id;
    uint32_t last_resp_status;
    uint32_t timed_out;
};

/* Parsed metadata for a single validated component inside an SRFW v2 bundle */
struct bm_rdna2_fw_component {
    uint32_t fw_type;
    uint32_t data_offset;
    uint32_t data_size;
    uint32_t ucode_offset;
    uint32_t ucode_size;
    uint32_t ucode_version;
    const uint8_t * data_ptr;
    uint8_t sha256[32];
};

struct bm_rdna2_fw_bundle {
    uint32_t n_entries;
    uint32_t flags;
    uint32_t has_toc;
    uint32_t has_asd;
    uint32_t has_rlc;
    uint32_t has_mec1;
    uint32_t has_mec2;
    uint32_t has_sdma0;
    struct bm_rdna2_fw_component entries[BM_RDNA2_FW_MAX_ENTRIES];
};

/* Upstream struct psp_gfx_rb_frame (32 bytes, psp_gfx_if.h) */
struct bm_psp_rb_frame {
    uint32_t cmd_buf_addr_lo;
    uint32_t cmd_buf_addr_hi;
    uint32_t cmd_buf_size;
    uint32_t fence_addr_lo;
    uint32_t fence_addr_hi;
    uint32_t fence_value;
    uint32_t sid_lo;
    uint32_t sid_hi;
};

_Static_assert(sizeof(struct bm_psp_rb_frame) == 32u, "bm_psp_rb_frame must be 32 bytes");

/* 64-byte-aligned PSP command buffer matching upstream psp_gfx_cmd_resp header + payload */
struct bm_psp_cmd_buf {
    _Alignas(64) uint32_t buf_size;
    uint32_t buf_version;
    uint32_t cmd_id;
    uint32_t resp_status;
    uint32_t param0; /* addr_lo or tmr_addr_lo */
    uint32_t param1; /* addr_hi or tmr_addr_hi */
    uint32_t param2; /* size or fw_type */
    uint32_t param3; /* fw_size (for LOAD_IP_FW) */
    uint32_t reserved[8];
};

_Static_assert(sizeof(struct bm_psp_cmd_buf) == 64u, "bm_psp_cmd_buf must be 64 bytes");
_Static_assert(_Alignof(struct bm_psp_cmd_buf) == 64u, "bm_psp_cmd_buf must be 64-byte aligned");

struct bm_psp_ring {
    struct bm_psp_rb_frame * frames;
    volatile uint32_t * fence_mem;
    uint32_t capacity;
    uint32_t mask;
    uint32_t wptr;
    uint32_t rptr;
    uint32_t next_fence;
    uint32_t last_fence;
};

/* Validate an AMD common_firmware_header (amdgpu_ucode.h) inside an IP ucode blob */
int bm_rdna2_validate_amd_ucode_hdr(
    const uint8_t * blob,
    size_t len,
    uint32_t * out_ucode_off,
    uint32_t * out_ucode_size,
    uint32_t * out_ucode_ver);

/* Parse and SHA-256-verify an SRFW v2 Van Gogh multi-component firmware bundle */
int bm_rdna2_psp_parse_bundle(
    const uint8_t * payload,
    size_t payload_len,
    struct bm_rdna2_fw_bundle * out);

/* Find a verified component by fw_type (returns NULL if absent) */
const struct bm_rdna2_fw_component * bm_rdna2_psp_find_component(
    const struct bm_rdna2_fw_bundle * bundle,
    uint32_t fw_type);

/* PSP ring lifecycle and atomic command framing */
int bm_rdna2_psp_ring_init(
    struct bm_psp_ring * ring,
    struct bm_psp_rb_frame * frames,
    uint32_t capacity,
    volatile uint32_t * fence_mem);

uint32_t bm_rdna2_psp_ring_pending(const struct bm_psp_ring * ring);
uint32_t bm_rdna2_psp_ring_space(const struct bm_psp_ring * ring);

/* Stage full Van Gogh PSP bring-up sequence atomically onto the PSP RB ring */
int bm_rdna2_psp_stage_bringup(
    struct bm_psp_ring * ring,
    struct bm_psp_cmd_buf * cmd_pool,
    uint32_t cmd_pool_cap,
    const struct bm_rdna2_fw_bundle * bundle,
    uint64_t tmr_phys,
    uint32_t tmr_size,
    uint32_t * out_staged_cmds);

/*
 * Execute a staged Van Gogh PSP v11.5 bring-up over BAR5 MP0 MMIO registers.
 * Polls C2PMSG_35 bootloader readiness, creates the KM ring via C2PMSG_69..71/64,
 * and submits each staged command sequentially via C2PMSG_67 with bounded fence
 * polling and resp_status == 0 verification. Strictly fail-closed on any error.
 */
int bm_rdna2_psp_mmio_submit_bringup(
    const struct bm_rdna2_mmio_ops * mmio,
    struct bm_psp_ring * ring,
    struct bm_psp_cmd_buf * cmd_pool,
    uint32_t n_staged,
    uint32_t poll_iters,
    struct bm_psp_mmio_result * out_res);

#ifdef __cplusplus
}
#endif

#endif
