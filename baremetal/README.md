# SandRunes Bare-Metal Mode (`baremetal/`)

Bootable x86-64 and ARM64 UEFI OS-less LLM inference engine (Phase 1 + Phase 2).

## Supported Profiles

- **x86-64 Target:** UEFI 2.x application (`BOOTX64.EFI`, PE32+ subsystem 10, zero imports, DIR64 relocations, strict W^X section separation, zero `outl`/`$0xf4` in production builds).
  - **Hardware / Firmware:** QEMU `q35` + OVMF (`4M`), `16550` COM1 serial (`115200 8N1`), linear `RGBx`/`BGRx` GOP framebuffer.
  - **CPU Paths:** `SSE2` baseline and runtime-verified `AVX2 + FMA` (`CPUID` + `OSXSAVE` + `XCR0` check + `vzeroupper`).
  - **SMP Multi-Core:** ACPI RSDP/XSDT/RSDT -> MADT LAPIC discovery, real-mode -> 32-bit -> 64-bit relocatable trampoline (strict RO+X under private CR3), LAPIC INIT-SIPI-SIPI bring-up, per-AP stacks/GDT/TSS/IDT, architectural PAT setup (`0x0007040100070406`) + readback verification on every core, and lockless cache-line-padded generation barrier (`bm_smp_parallel_for`) with disjoint row ownership (bit-identical logits across 1..N cores).
- **ARM64 Target:** UEFI 2.x application (`BOOTAA64.EFI`, PE32+ COFF-ARM64 subsystem 10, zero imports, DIR64 relocations, strict W^X).
  - **Hardware / Firmware:** QEMU `virt` + AAVMF + `-device ramfb`, PL011 UART (`0x09000000`), owned 4-level AArch64 identity page tables (`MAIR`/`TCR`/`TTBR0` with 2 MiB blocks, 4 KiB pages, unmapped guard pages), `VBAR_EL1`/`VBAR_EL2` exception vectors, `NEON` vectorized matvec kernels, PSCI `SYSTEM_OFF` clean exit in CI.
- **Model Profile:** Little-endian GGUF v3, dense `llama` architecture with GQA, adjacent-pair RoPE, RMSNorm, SiLU SwiGLU, `F32` KV cache, and `F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` weights (with IEEE-754 round-half-to-even `Q8_0`/`Q8_K` activation quantization).
- **Verified Fixtures:** Pinned `stories260K.gguf` (`F32`, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`), derived mixed `Q4_0`/`Q8_0`/`F32` derivative, and `Q8_0`/`Q4_K`/`Q6_K` `n_embd=256` Llama GGUF fixtures verified against `llama.cpp` CPU reference logits.

## Commands

```sh
python3 tools/sandrune/sandrune baremetal doctor --arch x86_64
python3 tools/sandrune/sandrune baremetal doctor --arch aarch64
python3 tools/sandrune/sandrune baremetal build --arch x86_64 --out /tmp/bm-out
python3 tools/sandrune/sandrune baremetal build --arch aarch64 --out /tmp/bm-out-arm64
python3 tools/sandrune/sandrune baremetal image --arch x86_64 --model /path/to/stories260K.gguf --prompt Once --tokens 4 --out /tmp/bm-img
python3 tools/sandrune/sandrune baremetal test --arch x86_64 --fixture /path/to/stories260K.gguf --out /tmp/bm-test
python3 tools/sandrune/sandrune baremetal test --arch aarch64 --fixture /path/to/stories260K.gguf --out /tmp/bm-test-arm64
```

## Security & Operational Boundaries

- Never writes to block devices or modifies Secure Boot / firmware variables.
- Never commits GGUF weights or generated disk images.
- All `ExitBootServices` calls retry on `EFI_INVALID_PARAMETER` up to a bounded limit; zero EFI Boot/Runtime Services are called after exit.
- Private page tables map page `0` and all BSP/AP stack and IST guard pages absent, `.text` and the AP trampoline as `R-X`, `.rodata` / `MODEL.GGUF` / `RUN.BIN` as `RO-NX`, private arena/stacks as `RW-NX`, LAPIC/PL011 MMIO as `UC`/`Device` `RW-NX`, and 2 MiB interior WB leaves where aligned and homogeneous.
