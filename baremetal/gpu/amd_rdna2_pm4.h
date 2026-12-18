#ifndef SANDRUNE_BM_AMD_RDNA2_PM4_H
#define SANDRUNE_BM_AMD_RDNA2_PM4_H

#include "bm.h"

#ifdef __cplusplus
extern "C" {
#endif

struct bm_pci_device;
struct bm_gpu_ring;

/*
 * AMD RDNA2 (GFX10.3: Van Gogh / Steam Deck 1002:163F, 1002:1435 & Navi2x)
 * PM4 Type-3 Compute Packet Encoder, MEC MQD Descriptor, and Wave32 Shaders.
 *
 * Bit layouts and register offsets match upstream Linux amdgpu headers:
 *   - drivers/gpu/drm/amd/amdgpu/nvd.h
 *   - drivers/gpu/drm/amd/include/vangogh_ip_offset.h (GC_BASE 0x1260)
 *   - drivers/gpu/drm/amd/include/asic_reg/gc/gc_10_3_0_offset.h
 *   - drivers/gpu/drm/amd/include/asic_reg/gc/gc_10_3_0_sh_mask.h
 *   - drivers/gpu/drm/amd/include/navi10_enum.h
 */

#define BM_PCI_DEV_VANGOGH_ALT 0x1435u

/* PM4 Type-3 compute header: [31:30]=3, [29:16]=count-1, [15:8]=opcode, [1]=1 (compute) */
#define BM_PM4_TYPE3(opcode, count_minus_1) \
    ((3u << 30) | \
     (((uint32_t)(count_minus_1) & 0x3FFFu) << 16) | \
     (((uint32_t)(opcode) & 0xFFu) << 8) | \
     (1u << 1))

/* PM4 Type-3 IT opcodes (nvd.h) */
#define BM_PM4_OP_NOP             0x10u
#define BM_PM4_OP_DISPATCH_DIRECT 0x15u
#define BM_PM4_OP_RELEASE_MEM     0x49u
#define BM_PM4_OP_ACQUIRE_MEM     0x58u
#define BM_PM4_OP_SET_SH_REG      0x76u

/* GFX10 SH register aperture (PACKET3_SET_SH_REG_START..END) */
#define BM_RDNA2_SH_REG_BASE 0x2C00u
#define BM_RDNA2_SH_REG_END  0x3000u

/* GFX10.3 compute SH registers: GC_BASE (0x1260) + gc_10_3_0_offset.h */
#define BM_RDNA2_REG_COMPUTE_DISPATCH_INITIATOR 0x2E00u
#define BM_RDNA2_REG_COMPUTE_NUM_THREAD_X       0x2E07u
#define BM_RDNA2_REG_COMPUTE_NUM_THREAD_Y       0x2E08u
#define BM_RDNA2_REG_COMPUTE_NUM_THREAD_Z       0x2E09u
#define BM_RDNA2_REG_COMPUTE_PGM_LO             0x2E0Cu
#define BM_RDNA2_REG_COMPUTE_PGM_HI             0x2E0Du
#define BM_RDNA2_REG_COMPUTE_PGM_RSRC1          0x2E12u
#define BM_RDNA2_REG_COMPUTE_PGM_RSRC2          0x2E13u
#define BM_RDNA2_REG_COMPUTE_RESOURCE_LIMITS    0x2E15u
#define BM_RDNA2_REG_COMPUTE_TMPRING_SIZE       0x2E18u
#define BM_RDNA2_REG_COMPUTE_PGM_RSRC3          0x2E28u
#define BM_RDNA2_REG_COMPUTE_USER_DATA_0        0x2E40u
#define BM_RDNA2_MAX_USER_DATA                  16u

/* COMPUTE_DISPATCH_INITIATOR bitfields (gc_10_3_0_sh_mask.h) */
#define BM_RDNA2_COMPUTE_SHADER_EN     (1u << 0)
#define BM_RDNA2_PARTIAL_TG_EN         (1u << 1)
#define BM_RDNA2_FORCE_START_AT_000    (1u << 2)
#define BM_RDNA2_USE_THREAD_DIMENSIONS (1u << 5)
#define BM_RDNA2_ORDER_MODE            (1u << 6)
#define BM_RDNA2_CS_W32_EN             (1u << 15)

/* COMPUTE_PGM_RSRC1/2 helpers (gc_10_3_0_sh_mask.h) */
#define BM_RDNA2_RSRC1_VGPRS(x)      (((uint32_t)(x) & 0x3Fu) << 0)
#define BM_RDNA2_RSRC1_SGPRS(x)      (((uint32_t)(x) & 0x0Fu) << 6)
#define BM_RDNA2_RSRC1_FLOAT_MODE(x) (((uint32_t)(x) & 0xFFu) << 12)
#define BM_RDNA2_RSRC1_DX10_CLAMP    (1u << 21)
#define BM_RDNA2_RSRC1_IEEE_MODE     (1u << 23)
#define BM_RDNA2_RSRC1_WGP_MODE      (1u << 29)
#define BM_RDNA2_RSRC1_MEM_ORDERED   (1u << 30)
#define BM_RDNA2_RSRC1_FWD_PROGRESS  (1u << 31)

#define BM_RDNA2_RSRC2_SCRATCH_EN        (1u << 0)
#define BM_RDNA2_RSRC2_USER_SGPR(x)      (((uint32_t)(x) & 0x1Fu) << 1)
#define BM_RDNA2_RSRC2_TGID_X_EN         (1u << 7)
#define BM_RDNA2_RSRC2_TGID_Y_EN         (1u << 8)
#define BM_RDNA2_RSRC2_TGID_Z_EN         (1u << 9)
#define BM_RDNA2_RSRC2_TG_SIZE_EN        (1u << 10)
#define BM_RDNA2_RSRC2_TIDIG_COMP_CNT(x) (((uint32_t)(x) & 0x03u) << 11)
#define BM_RDNA2_RSRC2_LDS_SIZE(x)       (((uint32_t)(x) & 0x1FFu) << 15)

/* PACKET3_ACQUIRE_MEM GCR_CNTL bitfields [18:0] (nvd.h) */
#define BM_RDNA2_GCR_MASK           0x0007FFFFu
#define BM_RDNA2_GCR_GLI_INV(x)     (((uint32_t)(x) & 0x03u) << 0)
#define BM_RDNA2_GCR_GL1_RANGE(x)   (((uint32_t)(x) & 0x03u) << 2)
#define BM_RDNA2_GCR_GLM_WB         (1u << 4)
#define BM_RDNA2_GCR_GLM_INV        (1u << 5)
#define BM_RDNA2_GCR_GLK_WB         (1u << 6)
#define BM_RDNA2_GCR_GLK_INV        (1u << 7)
#define BM_RDNA2_GCR_GLV_INV        (1u << 8)
#define BM_RDNA2_GCR_GL1_INV        (1u << 9)
#define BM_RDNA2_GCR_GL2_US         (1u << 10)
#define BM_RDNA2_GCR_GL2_RANGE(x)   (((uint32_t)(x) & 0x03u) << 11)
#define BM_RDNA2_GCR_GL2_DISCARD    (1u << 13)
#define BM_RDNA2_GCR_GL2_INV        (1u << 14)
#define BM_RDNA2_GCR_GL2_WB         (1u << 15)
#define BM_RDNA2_GCR_SEQ(x)         (((uint32_t)(x) & 0x03u) << 16)
#define BM_RDNA2_GCR_RANGE_IS_PA    (1u << 18)

#define BM_RDNA2_GCR_COMPUTE_SYNC \
    (BM_RDNA2_GCR_GLI_INV(1u) | \
     BM_RDNA2_GCR_GLM_WB | \
     BM_RDNA2_GCR_GLM_INV | \
     BM_RDNA2_GCR_GLK_INV | \
     BM_RDNA2_GCR_GLV_INV | \
     BM_RDNA2_GCR_GL1_INV | \
     BM_RDNA2_GCR_GL2_INV | \
     BM_RDNA2_GCR_GL2_WB)

/* PACKET3_RELEASE_MEM event types & control bits (nvd.h + navi10_enum.h) */
#define BM_RDNA2_EVENT_CS_PARTIAL_FLUSH       0x07u
#define BM_RDNA2_EVENT_CACHE_FLUSH_AND_INV_TS 0x14u
#define BM_RDNA2_EVENT_CS_DONE                0x2Fu

#define BM_RDNA2_RELEASE_MEM_EVENT_TYPE(x)   (((uint32_t)(x) & 0x3Fu) << 0)
#define BM_RDNA2_RELEASE_MEM_EVENT_INDEX(x)  (((uint32_t)(x) & 0x0Fu) << 8)
#define BM_RDNA2_RELEASE_MEM_GCR_GLM_WB      (1u << 12)
#define BM_RDNA2_RELEASE_MEM_GCR_GLM_INV     (1u << 13)
#define BM_RDNA2_RELEASE_MEM_GCR_GLV_INV     (1u << 14)
#define BM_RDNA2_RELEASE_MEM_GCR_GL1_INV     (1u << 15)
#define BM_RDNA2_RELEASE_MEM_GCR_GL2_INV     (1u << 20)
#define BM_RDNA2_RELEASE_MEM_GCR_GL2_WB      (1u << 21)
#define BM_RDNA2_RELEASE_MEM_GCR_SEQ         (1u << 22)
#define BM_RDNA2_RELEASE_MEM_CACHE_POLICY(x) (((uint32_t)(x) & 0x03u) << 25)

#define BM_RDNA2_RELEASE_MEM_DST_SEL(x)      (((uint32_t)(x) & 0x03u) << 16)
#define BM_RDNA2_RELEASE_MEM_INT_SEL(x)      (((uint32_t)(x) & 0x07u) << 24)
#define BM_RDNA2_RELEASE_MEM_DATA_SEL(x)     (((uint32_t)(x) & 0x07u) << 29)

#define BM_RDNA2_RELEASE_MEM_EVENT_INDEX_EOP 5u
#define BM_RDNA2_RELEASE_MEM_DATA_SEL_IMM64  2u

/* CP_HQD_PQ_CONTROL bitfields (gc_10_1_0_sh_mask.h / gc_10_3_0_sh_mask.h) */
#define BM_RDNA2_PQ_CTRL_QUEUE_SIZE(x)      (((uint32_t)(x) & 0x3Fu) << 0)
#define BM_RDNA2_PQ_CTRL_RPTR_BLOCK_SIZE(x) (((uint32_t)(x) & 0x3Fu) << 8)
#define BM_RDNA2_PQ_CTRL_ENDIAN_SWAP(x)     (((uint32_t)(x) & 0x03u) << 16)
#define BM_RDNA2_PQ_CTRL_UNORD_DISPATCH     (1u << 28)
#define BM_RDNA2_PQ_CTRL_TUNNEL_DISPATCH    (1u << 29)
#define BM_RDNA2_PQ_CTRL_PRIV_STATE         (1u << 30)
#define BM_RDNA2_PQ_CTRL_KMD_QUEUE          (1u << 31)

/* CP_HQD_PQ_DOORBELL_CONTROL bitfields (gc_10_3_0_sh_mask.h) */
#define BM_RDNA2_DOORBELL_CTRL_OFFSET(x) (((uint32_t)(x) & 0x03FFFFFFu) << 2)
#define BM_RDNA2_DOORBELL_CTRL_SOURCE    (1u << 28)
#define BM_RDNA2_DOORBELL_CTRL_EN        (1u << 30)
#define BM_RDNA2_DOORBELL_CTRL_HIT       (1u << 31)

/* CP_HQD_IB_CONTROL & CP_HQD_EOP_CONTROL bitfields (gc_10_3_0_sh_mask.h) */
#define BM_RDNA2_IB_CTRL_MIN_IB_AVAIL_SIZE(x) (((uint32_t)(x) & 0x07u) << 20)
#define BM_RDNA2_EOP_CTRL_EOP_SIZE(x)         (((uint32_t)(x) & 0x3Fu) << 0)

/* MEC MQD & PM4 ring sizing constants */
#define BM_RDNA2_MQD_HEADER          0xC0310800u
#define BM_RDNA2_MQD_SIZE            2048u
#define BM_RDNA2_MQD_ALIGN           256u
#define BM_RDNA2_EOP_SIZE            2048u
#define BM_RDNA2_RING_DWORDS         1024u /* 4 KiB PM4 ring */
#define BM_RDNA2_RING_MIN_BYTES      256u
#define BM_RDNA2_RING_MAX_BYTES      (4u * 1024u * 1024u)
#define BM_RDNA2_DEFAULT_MMIO_SIZE   (512ull * 1024ull)
#define BM_RDNA2_MAX_WG_THREADS      1024u

/* Classified AMD RDNA2 PCIe BAR apertures */
struct bm_rdna2_apertures {
    uint64_t vram_base;
    uint64_t vram_size;
    uint64_t doorbell_base;
    uint64_t doorbell_size;
    uint64_t mmio_base;
    uint64_t mmio_size;
    uint32_t vram_valid;
    uint32_t doorbell_valid;
    uint32_t mmio_valid;
    uint32_t is_vangogh;
    uint32_t is_rdna2;
    uint32_t pad;
};

/*
 * Full 2048-byte (512-dword), 256-byte-aligned GFX10 MEC Compute MQD matching
 * upstream Linux drivers/gpu/drm/amd/include/v10_structs.h (struct v10_compute_mqd).
 */
struct bm_rdna2_mqd {
    _Alignas(256) uint32_t header;           /* dw 0 */
    uint32_t compute_dispatch_initiator;     /* dw 1 */
    uint32_t compute_dim_x;                  /* dw 2 */
    uint32_t compute_dim_y;                  /* dw 3 */
    uint32_t compute_dim_z;                  /* dw 4 */
    uint32_t compute_start_x;                /* dw 5 */
    uint32_t compute_start_y;                /* dw 6 */
    uint32_t compute_start_z;                /* dw 7 */
    uint32_t compute_num_thread_x;           /* dw 8 */
    uint32_t compute_num_thread_y;           /* dw 9 */
    uint32_t compute_num_thread_z;           /* dw 10 */
    uint32_t compute_pipelinestat_enable;    /* dw 11 */
    uint32_t compute_perfcount_enable;       /* dw 12 */
    uint32_t compute_pgm_lo;                 /* dw 13 */
    uint32_t compute_pgm_hi;                 /* dw 14 */
    uint32_t compute_tba_lo;                 /* dw 15 */
    uint32_t compute_tba_hi;                 /* dw 16 */
    uint32_t compute_tma_lo;                 /* dw 17 */
    uint32_t compute_tma_hi;                 /* dw 18 */
    uint32_t compute_pgm_rsrc1;              /* dw 19 */
    uint32_t compute_pgm_rsrc2;              /* dw 20 */
    uint32_t compute_vmid;                   /* dw 21 */
    uint32_t compute_resource_limits;        /* dw 22 */
    uint32_t compute_static_thread_mgmt_se0; /* dw 23 */
    uint32_t compute_static_thread_mgmt_se1; /* dw 24 */
    uint32_t compute_tmpring_size;           /* dw 25 */
    uint32_t compute_static_thread_mgmt_se2; /* dw 26 */
    uint32_t compute_static_thread_mgmt_se3; /* dw 27 */
    uint32_t compute_restart_x;              /* dw 28 */
    uint32_t compute_restart_y;              /* dw 29 */
    uint32_t compute_restart_z;              /* dw 30 */
    uint32_t compute_thread_trace_enable;    /* dw 31 */
    uint32_t compute_misc_reserved;          /* dw 32 */
    uint32_t compute_dispatch_id;            /* dw 33 */
    uint32_t compute_threadgroup_id;         /* dw 34 */
    uint32_t compute_relaunch;               /* dw 35 */
    uint32_t compute_wave_restore_addr_lo;   /* dw 36 */
    uint32_t compute_wave_restore_addr_hi;   /* dw 37 */
    uint32_t compute_wave_restore_control;   /* dw 38 */
    uint32_t reserved_39_64[26];             /* dw 39..64 */
    uint32_t compute_user_data[BM_RDNA2_MAX_USER_DATA]; /* dw 65..80 */
    uint32_t cp_compute_csinvoc_count_lo;    /* dw 81 */
    uint32_t cp_compute_csinvoc_count_hi;    /* dw 82 */
    uint32_t reserved_83_127[45];            /* dw 83..127 */
    uint32_t cp_mqd_base_addr_lo;            /* dw 128 */
    uint32_t cp_mqd_base_addr_hi;            /* dw 129 */
    uint32_t cp_hqd_active;                  /* dw 130 */
    uint32_t cp_hqd_vmid;                    /* dw 131 */
    uint32_t cp_hqd_persistent_state;        /* dw 132 */
    uint32_t cp_hqd_pipe_priority;           /* dw 133 */
    uint32_t cp_hqd_queue_priority;          /* dw 134 */
    uint32_t cp_hqd_quantum;                 /* dw 135 */
    uint32_t cp_hqd_pq_base_lo;              /* dw 136 */
    uint32_t cp_hqd_pq_base_hi;              /* dw 137 */
    uint32_t cp_hqd_pq_rptr;                 /* dw 138 */
    uint32_t cp_hqd_pq_rptr_report_addr_lo;  /* dw 139 */
    uint32_t cp_hqd_pq_rptr_report_addr_hi;  /* dw 140 */
    uint32_t cp_hqd_pq_wptr_poll_addr_lo;    /* dw 141 */
    uint32_t cp_hqd_pq_wptr_poll_addr_hi;    /* dw 142 */
    uint32_t cp_hqd_pq_doorbell_control;     /* dw 143 */
    uint32_t reserved_144;                   /* dw 144 */
    uint32_t cp_hqd_pq_control;              /* dw 145 */
    uint32_t cp_hqd_ib_base_addr_lo;         /* dw 146 */
    uint32_t cp_hqd_ib_base_addr_hi;         /* dw 147 */
    uint32_t cp_hqd_ib_rptr;                 /* dw 148 */
    uint32_t cp_hqd_ib_control;              /* dw 149 */
    uint32_t cp_hqd_iq_timer;                /* dw 150 */
    uint32_t cp_hqd_iq_rptr;                 /* dw 151 */
    uint32_t cp_hqd_dequeue_request;         /* dw 152 */
    uint32_t cp_hqd_dma_offload;             /* dw 153 */
    uint32_t cp_hqd_sema_cmd;                /* dw 154 */
    uint32_t cp_hqd_msg_type;                /* dw 155 */
    uint32_t cp_hqd_atomic0_preop_lo;        /* dw 156 */
    uint32_t cp_hqd_atomic0_preop_hi;        /* dw 157 */
    uint32_t cp_hqd_atomic1_preop_lo;        /* dw 158 */
    uint32_t cp_hqd_atomic1_preop_hi;        /* dw 159 */
    uint32_t cp_hqd_hq_scheduler0;           /* dw 160 */
    uint32_t cp_hqd_hq_scheduler1;           /* dw 161 */
    uint32_t cp_mqd_control;                 /* dw 162 */
    uint32_t cp_hqd_hq_status1;              /* dw 163 */
    uint32_t cp_hqd_hq_control1;             /* dw 164 */
    uint32_t cp_hqd_eop_base_addr_lo;        /* dw 165 */
    uint32_t cp_hqd_eop_base_addr_hi;        /* dw 166 */
    uint32_t cp_hqd_eop_control;             /* dw 167 */
    uint32_t cp_hqd_eop_rptr;                /* dw 168 */
    uint32_t cp_hqd_eop_wptr;                /* dw 169 */
    uint32_t cp_hqd_eop_done_events;         /* dw 170 */
    uint32_t cp_hqd_ctx_save_base_addr_lo;   /* dw 171 */
    uint32_t cp_hqd_ctx_save_base_addr_hi;   /* dw 172 */
    uint32_t cp_hqd_ctx_save_control;        /* dw 173 */
    uint32_t cp_hqd_cntl_stack_offset;       /* dw 174 */
    uint32_t cp_hqd_cntl_stack_size;         /* dw 175 */
    uint32_t cp_hqd_wg_state_offset;         /* dw 176 */
    uint32_t cp_hqd_ctx_save_size;           /* dw 177 */
    uint32_t cp_hqd_gds_resource_state;      /* dw 178 */
    uint32_t cp_hqd_error;                   /* dw 179 */
    uint32_t cp_hqd_eop_wptr_mem;            /* dw 180 */
    uint32_t cp_hqd_aql_control;             /* dw 181 */
    uint32_t cp_hqd_pq_wptr_lo;              /* dw 182 */
    uint32_t cp_hqd_pq_wptr_hi;              /* dw 183 */
    uint32_t cp_hqd_suspend_cntl_stack_offset; /* dw 184 */
    uint32_t cp_hqd_suspend_cntl_stack_dw_cnt; /* dw 185 */
    uint32_t cp_hqd_suspend_wg_state_offset;   /* dw 186 */
    uint32_t reserved_187_191[5];            /* dw 187..191 */
    uint32_t iqtimer_pkt_header;             /* dw 192 */
    uint32_t iqtimer_pkt_dw[32];             /* dw 193..224 */
    uint32_t reserved_225_227[3];            /* dw 225..227 */
    uint32_t set_resources_header;           /* dw 228 */
    uint32_t set_resources_dw[7];            /* dw 229..235 */
    uint32_t reserved_236_239[4];            /* dw 236..239 */
    uint32_t queue_doorbell_id[16];          /* dw 240..255 */
    uint32_t reserved_256_511[256];          /* dw 256..511 */
};

_Static_assert(sizeof(struct bm_rdna2_mqd) == BM_RDNA2_MQD_SIZE, "bm_rdna2_mqd must be 2048 bytes (512 dwords)");
_Static_assert(_Alignof(struct bm_rdna2_mqd) == BM_RDNA2_MQD_ALIGN, "bm_rdna2_mqd must be 256-byte aligned");
_Static_assert(offsetof(struct bm_rdna2_mqd, compute_user_data) == 65u * 4u, "v10_compute_mqd compute_user_data_0 dw65");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_mqd_base_addr_lo) == 128u * 4u, "v10_compute_mqd cp_mqd_base_addr_lo dw128");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_active) == 130u * 4u, "v10_compute_mqd cp_hqd_active dw130");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_vmid) == 131u * 4u, "v10_compute_mqd cp_hqd_vmid dw131");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_pq_base_lo) == 136u * 4u, "v10_compute_mqd cp_hqd_pq_base_lo dw136");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_pq_rptr_report_addr_lo) == 139u * 4u, "v10_compute_mqd rptr_report dw139");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_pq_wptr_poll_addr_lo) == 141u * 4u, "v10_compute_mqd wptr_poll dw141");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_pq_doorbell_control) == 143u * 4u, "v10_compute_mqd doorbell_ctrl dw143");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_pq_control) == 145u * 4u, "v10_compute_mqd pq_control dw145");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_ib_control) == 149u * 4u, "v10_compute_mqd ib_control dw149");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_mqd_control) == 162u * 4u, "v10_compute_mqd cp_mqd_control dw162");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_eop_base_addr_lo) == 165u * 4u, "v10_compute_mqd eop_base_lo dw165");
_Static_assert(offsetof(struct bm_rdna2_mqd, cp_hqd_pq_wptr_lo) == 182u * 4u, "v10_compute_mqd pq_wptr_lo dw182");

struct bm_rdna2_mqd_config {
    uint64_t mqd_gpu_va;
    uint64_t ring_gpu_va;
    uint32_t ring_size_bytes;
    uint32_t doorbell_offset;
    uint64_t rptr_report_gpu_va;
    uint64_t wptr_poll_gpu_va;
    uint64_t eop_gpu_va;
    uint32_t eop_size_bytes;
    uint32_t use_doorbell;
    uint32_t vmid;
    uint32_t active;
    uint32_t unord_dispatch;
    uint32_t endian_swap;
};

struct bm_rdna2_dispatch_desc {
    uint64_t shader_gpu_va;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint32_t rsrc3;
    uint32_t num_thread_x;
    uint32_t num_thread_y;
    uint32_t num_thread_z;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t dispatch_initiator;
    uint32_t gcr_cntl;
    uint32_t n_user_data;
    uint32_t user_data[BM_RDNA2_MAX_USER_DATA];
    uint64_t fence_gpu_va;
    uint64_t fence_val;
};

struct bm_rdna2_state {
    struct bm_rdna2_apertures apertures;
    uint64_t mqd_phys;
    uint64_t rptr_phys;
    uint64_t wptr_phys;
    uint64_t psp_ring_phys;
    uint64_t psp_tmr_phys;
    uint32_t mqd_ready;
    uint32_t pm4_ring_ready;
    uint32_t smoke_packets;
    uint32_t smoke_dwords;
    uint32_t psp_bundle_verified;
    uint32_t psp_components;
    uint32_t psp_cmds_staged;
    uint32_t psp_ring_ready;
};

/* Pre-assembled native RDNA2 (gfx1033) Wave32 compute kernels (256-byte aligned) */
#define BM_RDNA2_SHADER_NOOP_FENCE_DWORDS 1u
#define BM_RDNA2_SHADER_F32_SCALE_DWORDS  8u

extern const uint32_t bm_rdna2_shader_noop_fence[BM_RDNA2_SHADER_NOOP_FENCE_DWORDS];
extern const uint32_t bm_rdna2_shader_f32_scale[BM_RDNA2_SHADER_F32_SCALE_DWORDS];

/* Device & PCIe BAR aperture classification */
int bm_rdna2_is_rdna2_device(uint16_t vendor_id, uint16_t device_id);
int bm_rdna2_classify_bars(const struct bm_pci_device * dev, struct bm_rdna2_apertures * out);

/* MEC Compute MQD initialization */
int bm_rdna2_mqd_init(struct bm_rdna2_mqd * mqd, const struct bm_rdna2_mqd_config * cfg);

/* Atomic PM4 Type-3 packet encoders (fail-closed before mutating ring on OOM) */
int bm_rdna2_emit_nop(struct bm_gpu_ring * ring, uint32_t count);
int bm_rdna2_emit_set_sh_reg(
    struct bm_gpu_ring * ring,
    uint32_t reg_offset,
    const uint32_t * values,
    uint32_t n_values);
int bm_rdna2_emit_acquire_mem(struct bm_gpu_ring * ring, uint32_t gcr_cntl);
int bm_rdna2_emit_dispatch_direct(
    struct bm_gpu_ring * ring,
    uint32_t dim_x,
    uint32_t dim_y,
    uint32_t dim_z,
    uint32_t dispatch_initiator);
int bm_rdna2_emit_release_mem_fence(
    struct bm_gpu_ring * ring,
    uint64_t fence_gpu_va,
    uint64_t fence_val);

uint32_t bm_rdna2_compute_dispatch_dwords(uint32_t n_user_data);
int bm_rdna2_emit_compute_dispatch(
    struct bm_gpu_ring * ring,
    const struct bm_rdna2_dispatch_desc * desc);

#ifdef __cplusplus
}
#endif

#endif
