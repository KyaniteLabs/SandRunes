# SandRunes Bare-Metal Mode -- Steam Deck Target (`--target steamdeck`)

Bootable, OS-less UEFI `x86_64` inference appliance targeting Valve Steam Deck (AMD Custom APU 0405 "Van Gogh": Zen 2 4C/8T with `AVX2 + FMA`, 16 GiB LPDDR5 UMA, RDNA2 8-CU iGPU `1002:163f`, native `1280x800` / `800x1280` UEFI GOP display).

## What Runs on Steam Deck Today (Honest Scope)

- **Boot & Memory Isolation:** Pure PE32+ UEFI application (`\EFI\BOOT\BOOTX64.EFI`, zero COFF imports, strict `W^X` sections, zero `outl`/`$0xf4` debug-exit opcodes in production builds). Retries `ExitBootServices` cleanly, discards UEFI services, builds private 4-level identity page tables with 2 MiB interior WB leaves, unmapped page 0 and stack/IST guard pages, and architectural `IA32_PAT` (`0x0007040100070406`).
- **Zen 2 Multi-Core AVX2+FMA SMP:** Discovers all logical processors via ACPI RSDP/XSDT -> MADT, boots APs through the relocatable real-mode -> 32-bit -> 64-bit trampoline with LAPIC INIT-SIPI-SIPI, verifies identical `AVX2 + FMA` and `PAT` state on every core, and shards matvec rows deterministically across cores (`0.000e+00` NMSE vs 1-core).
- **PCIe ECAM & Van Gogh RDNA2 PM4/MEC + PSP v11.5 Bring-Up (Phase 4 + Phase 5A/5B):** Parses ACPI `MCFG`, maps the ECAM window strictly Uncacheable (`UC`, `RW-NX`), scans PCIe buses, identifies AMD Van Gogh (`1002:163f` / `1002:1435`) or Navi2x RDNA2 / NVIDIA GPUs, classifies BAR0 (VRAM/UMA), BAR2 (Doorbell), and BAR5 (MMIO Register) apertures without destructively sizing active GOP BARs, verifies optional SHA-256 firmware blobs from `ESP:\SANDRUNE\FW\GPU.BIN` (`SRFW` v1 single blob or `SRFW` v2 multi-component Van Gogh bundle with independent per-component SHA-256, AMD `common_firmware_header` validation, and automatic 256-byte `psp_firmware_header_v1_0` unwrapping for real Linux `vangogh_toc.bin` / `vangogh_asd.bin`), maps BAR5 MMIO strictly `UC`, allocates a 256-byte-aligned 2048-byte `v10_compute_mqd`-compatible MEC Compute MQD (`struct bm_rdna2_mqd`) plus a 2 KiB EOP buffer and 4 KiB DMA-coherent PM4 command ring, stages and provides a bounded fail-closed BAR5 MP0 MMIO submitter (`C2PMSG_35/64/67/69/70/71`) for the 64-byte-aligned Van Gogh PSP v11.5 bring-up ring (`LOAD_TOC -> SETUP_TMR -> LOAD_ASD -> LOAD_IP_FW(RLC_G, CP_MEC_ME1, ...)`), and validates upstream-aligned GFX10 PM4 Type-3 compute packets (`PACKET3_NOP`, `PACKET3_SET_SH_REG`, `PACKET3_ACQUIRE_MEM`, `PACKET3_DISPATCH_DIRECT`, `PACKET3_RELEASE_MEM` 64-bit EOP fence) alongside pre-assembled `gfx1033` Wave32 compute smoke kernels (`s_endpgm` noop-fence and `global_load_dword`/`v_mul_f32`/`global_store_dword` scale).
- **Packing Van Gogh Firmware (`SRFW` v2, supports SteamOS `.bin.zst` directly):** Package signed Linux `/lib/firmware/amdgpu/vangogh_*.bin[.zst]` microcode into `GPU.BIN` with one command:
  ```sh
  python3 tools/sandrune/sandrune baremetal pack-fw \
    --from-dir /lib/firmware/amdgpu \
    --out /tmp/sd-bm/GPU.BIN
  ```
- **Honest Hardware Bring-Up Boundary:** Live GPU inference (`gpu_ready = 1`) is NEVER claimed until a verified AMD PSP/RLC/MEC microcode bundle brings up the MEC hardware and passes a live hardware EOP fence round-trip on physical silicon. Until then, verified AMD RDNA2 boots report `reason=rdna2_psp_v2_staged_hw_fence_pending` (for `SRFW` v2 bundles), `reason=rdna2_pm4_staged_psp_bringup_pending` (for `SRFW` v1 blobs), or `reason=no_fw` when no firmware blob is staged, and fall back cleanly and transparently to Zen 2 AVX2 SMP CPU so neither QEMU nor physical Steam Deck boots can hang or misreport.
- **No-COM1 Safe Display Output:** Probes the 16550A scratch register before touching ISA COM1 so Steam Deck hardware without a legacy `0x3F8` UART never stalls; renders hardware probe status and streamed tokens directly onto the UEFI GOP framebuffer.

## Build Commands

### 1. Build Steam Deck EFI Payloads + Manifest

```sh
python3 tools/sandrune/sandrune baremetal build --target steamdeck --out /tmp/sd-bm
```

Outputs:
- `/tmp/sd-bm/efi-x86_64-prod-steamdeck/BOOTX64.EFI` (production PE32+, audited for zero `outl`/`$0xf4` and strict `W^X`)
- `/tmp/sd-bm/efi-x86_64-ci-steamdeck/BOOTX64.EFI` (CI/QEMU build)
- `/tmp/sd-bm/host-build/sandrune_bm_ref` (host `RUN.BIN` generator & parity oracle)
- `/tmp/sd-bm/steamdeck-manifest.json` (target profile & SHA-256 receipts)

### 2. Build a Ready-to-Flash USB GPT/FAT32 ESP Image

Provide any supported Llama-architecture GGUF (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) directly to `build --target steamdeck --model ...` or `image --target steamdeck`:

```sh
python3 tools/sandrune/sandrune baremetal build \
  --target steamdeck \
  --model /path/to/model.gguf \
  --prompt "Once upon a time" \
  --ctx 256 \
  --tokens 64 \
  --out /tmp/sd-bm-usb
```

This creates `/tmp/sd-bm-usb/sandrune-steamdeck.img` (protective MBR + verified primary/backup GPT + FAT32 ESP containing `\EFI\BOOT\BOOTX64.EFI`, `\MODEL.GGUF`, and `\RUN.BIN`) and verifies every file's SHA-256 back out of the FAT32 image.

## Flashing to a USB-C Drive

> **WARNING:** `sandrune baremetal` intentionally refuses to write directly to `/dev/*` block devices. Verify your USB target carefully with `lsblk` before flashing so you never overwrite an internal NVMe or OS drive.

1. Insert a spare USB-C flash drive (or USB-A drive via hub) and identify its device path:
   ```sh
   lsblk -o NAME,SIZE,MODEL,TRAN,MOUNTPOINTS
   ```
2. Unmount any auto-mounted partitions on that USB drive (replace `/dev/sdX` with your verified USB device):
   ```sh
   sudo umount /dev/sdX?* 2>/dev/null || true
   ```
3. Write the GPT/FAT32 ESP image and sync:
   ```sh
   sudo dd if=/tmp/sd-bm-usb/sandrune-steamdeck.img of=/dev/sdX bs=4M status=progress conv=fsync
   sync
   ```

## Booting on Steam Deck (`Vol-` + Power)

1. Power off the Steam Deck completely (Steam button -> Power -> Shut Down).
2. Plug the flashed USB drive into the Steam Deck USB-C port.
3. Hold **Volume Down (`Vol-`)** and press **Power** once. Release `Vol-` after you hear the startup chime and see the **Boot Manager** menu.
4. Select your USB drive (`EFI USB Device ...`) with the D-pad and press **A**.
5. SandRunes Bare-Metal boots directly from UEFI into Zen 2 AVX2 SMP, prints the Steam Deck status header and Van Gogh PCIe probe result on the GOP display, and streams generated tokens on screen.
6. When finished, hold **Power** for 4 seconds (or tap Power to shut down) and remove the USB drive; SteamOS on internal NVMe is completely untouched.

## Safety Guarantees

- Never touches internal NVMe partitions, SteamOS rootfs, or UEFI NVRAM boot order.
- Never modifies Secure Boot keys (Steam Deck ships with Secure Boot disabled by default).
- Never writes to disk after `ExitBootServices`; all execution stays in RAM.

## Measured Comparison: Arch Linux (`7.3.8`) RADV Vulkan vs Bare-Metal Zen 2 SMP

Live head-to-head measurements captured on the same physical Valve Steam Deck (AMD Custom APU 0405 "Van Gogh", Zen 2 4C/8T AVX2+FMA, RDNA2 8-CU `1002:163f`, 16 GiB LPDDR5 UMA, Arch Linux kernel `7.3.8-arch1-1`). Because bare-metal Phase 4 RDNA2 PM4/MEC compute currently holds honestly at `gpu_ready = 0` (`rdna2_pm4_staged_psp_bringup_pending`) until verified AMD PSP/RLC/MEC microcode brings up MEC on silicon, bare-metal UEFI execution runs on the Zen 2 4C AVX2+FMA SMP backend whose cold DRAM bandwidth and inference ceiling are bounded by the CPU-only (`-ngl 0`) rows below:

| Execution Mode on Steam Deck | Cold DRAM Roof | `Qwen3.5-4B Q4_K_M` `pp512` | `Qwen3.5-4B Q4_K_M` `tg64` | `Qwen4-35B-A3B IQ2_XXS` `pp512` | `Qwen4-35B-A3B IQ2_XXS` `tg64` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Arch Linux + Mesa RADV Vulkan (`-ngl 99`)** | **84.11 GB/s** | **258.21 t/s** | **22.88 t/s** | **179.15 t/s** | **21.33 t/s** |
| **Zen 2 4C/4T AVX2+FMA (`-ngl 0 -t 4`, Bare-Metal CPU bound)** | 24.92 GB/s | 218.42 t/s | 6.06 t/s | -- | -- |
| Zen 2 4C/8T SMT (`-ngl 0 -t 8`) | 25.02 GB/s | 158.17 t/s | 5.91 t/s | -- | -- |

### Key Takeaways

- **Why Arch Linux RADV wins decode by `3.78x` (`22.88` vs `6.06 t/s`):** On Van Gogh UMA, the single-CCX Zen 2 CPU path saturates at **24.92 GB/s** (`read_med 24.83`, `copy 22.70`, `triad 23.76 GB/s` via 128 MiB 7-round STREAM), whereas the RDNA2 iGPU pulls **84.11 GB/s** (`3.38x` hardware bus ratio) and SandRunes Vulkan decode reaches `95.4%..98.5%` of that cold DRAM roof.
- **Why bare-metal SMP pins physical cores (`4T`) over SMT (`8T`):** Running 8 SMT threads regressed Zen 2 `pp512` by `-27.6%` (`218.42 -> 158.17 t/s`) due to shared FMA execution ports and L1/L2 thrashing; 4 physical cores match the bare-metal SMP sweet spot.
- **Bare-metal GPU status (`baremetal/gpu/amd_rdna2_pm4.{c,h}`):** Already landed on `main` with PCIe ECAM + BAR0/2/5 `UC` MMIO mapping, SHA-256 firmware verification, 2048-byte `v10_compute_mqd` + PM4 ring construction, and `gfx1033` Wave32 compute smoke shaders. Remaining gate to unlock `84 GB/s` RDNA2 compute under bare-metal UEFI is signed/verified AMD PSP/RLC/MEC microcode initialization and a physical EOP fence round-trip on Van Gogh silicon.
