# SandRunes Bare-Metal Mode (`baremetal/`)

Bootable x86-64 UEFI OS-less LLM inference engine (Phase 1).

## Supported Profile (PR #34)

- **Target:** x86-64 UEFI 2.x application (`BOOTX64.EFI`, PE32+ subsystem 10, zero imports, DIR64 relocations, W^X section separation).
- **Hardware / Firmware:** QEMU `q35` + OVMF (`4M`), `16550` COM1 serial (`115200 8N1`), linear `RGBx`/`BGRx` GOP framebuffer.
- **CPU Paths:** `SSE2` baseline and runtime-verified `AVX2 + FMA` (`CPUID` + `OSXSAVE` + `XCR0` check + `vzeroupper`).
- **Model Profile:** Little-endian GGUF v3, dense `llama` architecture with GQA, adjacent-pair RoPE, RMSNorm, SiLU SwiGLU, `F32` KV cache, `F32`/`F16`/`Q4_0`/`Q8_0` weights.
- **Verified Fixtures:** Pinned `stories260K.gguf` (`F32`, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`) and derived mixed `Q4_0`/`Q8_0`/`F32` derivative.

## Commands

```sh
python3 tools/sandrune/sandrune baremetal doctor
python3 tools/sandrune/sandrune baremetal build --arch x86_64 --out /tmp/bm-out
python3 tools/sandrune/sandrune baremetal image --model /path/to/stories260K.gguf --prompt Once --tokens 4 --out /tmp/bm-img
python3 tools/sandrune/sandrune baremetal test --arch x86_64 --fixture /path/to/stories260K.gguf --out /tmp/bm-test
```

## Security & Operational Boundaries

- Never writes to block devices or modifies Secure Boot / firmware variables.
- Never commits GGUF weights or generated disk images.
- All `ExitBootServices` calls retry on `EFI_INVALID_PARAMETER` up to a bounded limit; zero EFI Boot/Runtime Services are called after exit.
- Private CR3 maps page `0` and stack/IST guard pages absent, `.text` as `R-X`, `.rodata` / `MODEL.GGUF` / `RUN.BIN` as `RO-NX`, private arena/stacks as `RW-NX`, and 2 MiB interior WB leaves where aligned and homogeneous.
