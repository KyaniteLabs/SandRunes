#ifndef SANDRUNE_BM_GPU_H
#define SANDRUNE_BM_GPU_H

#include "bm.h"
#include "amd_rdna2_pm4.h"
#include "amd_rdna2_psp.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BM_PCI_VENDOR_AMD    0x1002u
#define BM_PCI_VENDOR_NVIDIA 0x10DEu
#define BM_PCI_DEV_VANGOGH   0x163Fu

#define BM_PCI_CLASS_DISPLAY 0x03u
#define BM_PCI_MAX_DEVS      32u
#define BM_PCI_ECAM_MAX_BUS  16u

#define BM_GPU_FW_MAGIC      0x57465253u /* "SRFW" little-endian */
#define BM_GPU_FW_VERSION    1u
#define BM_GPU_FW_VERSION_V2 2u
#define BM_GPU_FW_HDR_SIZE   48u

enum bm_gpu_kind {
    BM_GPU_NONE = 0,
    BM_GPU_AMD_VANGOGH = 1,
    BM_GPU_AMD_RDNA = 2,
    BM_GPU_NVIDIA = 3
};

struct bm_pci_bar {
    uint64_t base;
    uint64_t size;
    uint32_t is_io;
    uint32_t is_64bit;
    uint32_t prefetchable;
    uint32_t valid;
};

struct bm_pci_device {
    uint16_t segment;
    uint8_t  bus;
    uint8_t  dev;
    uint8_t  fn;
    uint8_t  class_code;
    uint8_t  subclass;
    uint8_t  prog_if;
    uint16_t vendor_id;
    uint16_t device_id;
    uint16_t command;
    uint8_t  header_type;
    uint8_t  gpu_kind;
    struct bm_pci_bar bars[6];
};

struct bm_pci_scan_result {
    uint64_t ecam_base;
    uint32_t n_devices;
    uint32_t n_gpus;
    uint32_t scan_ok;
    uint32_t pad;
    struct bm_pci_device devices[BM_PCI_MAX_DEVS];
};

struct bm_gpu_fw_header {
    uint32_t magic;
    uint32_t version;
    uint16_t vendor_id;
    uint16_t device_id;
    uint32_t payload_size;
    uint8_t  sha256[32];
};

typedef struct bm_gpu_ring {
    volatile uint32_t * cmd_buf;
    volatile uint64_t * fence_mem;
    uint32_t capacity;
    uint32_t mask;
    uint32_t wptr;
    uint32_t rptr;
    uint64_t next_fence;
    uint64_t last_submitted;
} bm_gpu_ring_t;

struct bm_gpu_state {
    struct bm_pci_scan_result pci;
    uint32_t selected_gpu_kind;
    uint16_t selected_vendor;
    uint16_t selected_device;
    uint64_t mmio_base;
    uint64_t mmio_size;
    uint32_t mmio_mapped;
    uint32_t fw_verified;
    uint32_t gpu_ready;
    uint32_t pad;
    const char * fallback_reason;
    bm_gpu_ring_t ring;
    struct bm_rdna2_state rdna2;
};

/* Pure PCIe ECAM, BAR decoding & GPU classification (hosted-testable) */
int bm_pci_ecam_window(
    const struct bm_mcfg_entry * seg,
    uint32_t max_buses,
    uint64_t max_phys,
    uint64_t * out_start,
    uint64_t * out_end,
    uint8_t * out_mapped_end_bus);

uint64_t bm_pci_ecam_phys(
    const struct bm_mcfg_entry * seg,
    uint8_t bus,
    uint8_t dev,
    uint8_t fn,
    uint16_t reg);

int bm_pci_func_owns_gop(
    uint8_t base_class,
    uint16_t pci_command,
    const uint64_t bar_bases[6],
    const uint8_t bar_is_io[6],
    uint64_t gop_base,
    uint64_t gop_size);

int bm_pci_decode_bar(
    uint32_t bar_lo,
    uint32_t bar_hi,
    uint32_t mask_lo,
    uint32_t mask_hi,
    struct bm_pci_bar * out);

uint8_t bm_pci_classify_gpu(uint16_t vendor_id, uint16_t device_id, uint8_t class_code, uint8_t subclass);
const char * bm_gpu_kind_name(uint32_t kind);
const char * bm_gpu_fw_status_reason(uint32_t fw_status);

/* ECAM scanner (implemented in arch/x86_64/pci.c; safe stub on ARM64) */
int bm_pci_scan_ecam(const struct bm_boot * b, struct bm_pci_scan_result * out);
int bm_pci_enable_mmio_busmaster(const struct bm_boot * b, const struct bm_pci_device * dev);

/* SHA-256 verified firmware blob loader */
int bm_gpu_fw_verify(
    const uint8_t * blob,
    size_t len,
    uint16_t expected_vendor,
    uint16_t expected_device,
    const uint8_t * expected_file_sha256,
    struct bm_gpu_fw_header * out_hdr,
    const uint8_t ** out_payload);

/* DMA-coherent command ring & monotonic fence abstraction */
int bm_gpu_ring_init(
    bm_gpu_ring_t * ring,
    volatile uint32_t * cmd_buf,
    uint32_t capacity,
    volatile uint64_t * fence_mem);

uint32_t bm_gpu_ring_pending(const bm_gpu_ring_t * ring);
uint32_t bm_gpu_ring_space(const bm_gpu_ring_t * ring);
int bm_gpu_ring_push(bm_gpu_ring_t * ring, uint32_t dword);
int bm_gpu_ring_pop(bm_gpu_ring_t * ring, uint32_t * out_dword);
int bm_gpu_ring_submit_fence(bm_gpu_ring_t * ring, uint64_t * out_fence);
void bm_gpu_ring_signal_fence(bm_gpu_ring_t * ring, uint64_t fence_val);
int bm_gpu_ring_poll_fence(const bm_gpu_ring_t * ring, uint64_t fence_val);

/* End-to-end GPU probe + honest fallback to SMP CPU */
int bm_gpu_probe_and_init(struct bm_boot * b, struct bm_arena * arena, struct bm_gpu_state * out);

#ifdef __cplusplus
}
#endif

#endif
