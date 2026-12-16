# Apple M4 Qwen4-35B-A3B-GSQ-RCO Vulkan Tuning Receipt (PR #58)

Live hardware verification receipt for PR #58 (merged into `main` at `e62d5da`, benchmarked `43d211b` baseline vs `ee95055` tuned) on Apple M4 macOS over both `MoltenVK` and `KosmicKrisp` Vulkan drivers.

## Test Hardware & Configuration

- **System:** Apple MacBook Air (Apple M4, 10-core GPU, `24 GiB` unified memory, `120.0 GB/s` LPDDR5X)
- **Vulkan SDK:** `1.4.363.1` (`MoltenVK` and `KosmicKrisp`, `-dev Vulkan0`)
- **Commits Compared:** `43d211b` (pre-PR #58 baseline) vs `ee95055` (PR #58 tuned, merged as `e62d5da`)
- **Model & Flags:** `Qwen4-35B-A3B-GSQ-RCO-Q3_K` (`mmap`, `-p 512 -n 64 -r 3 -ngl 99 -dev Vulkan0`)

## End-to-End `llama-bench` Results (`Qwen4-35B-A3B-GSQ-RCO-Q3_K`)

| Vulkan Driver | Schedule | Workload | Baseline (`43d211b`) | Tuned (`ee95055`) | Speedup / Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **MoltenVK** | Warm steady-state BAAB | `pp512` | `47.35 t/s` | **`75.48 t/s`** | **`+59.4%`** |
| **MoltenVK** | Warm steady-state BAAB | `tg64` | `7.44 t/s` | **`8.34 t/s`** | **`+12.2%`** |
| **KosmicKrisp** | ABBA | `pp512` | `29.91 t/s` | **`57.95 t/s`** | **`+93.8%`** |
| **KosmicKrisp** | ABBA | `tg64` | `8.49 t/s` | **`8.50 t/s`** | `+0.1%` (parity) |

## Kernel Micro-Op ABBA Results

| Vulkan Driver | Operator / Shape | Baseline (`43d211b`) | Tuned (`ee95055`) | Speedup / Delta |
| :--- | :--- | ---: | ---: | :--- |
| **MoltenVK** | `GATED_DELTA_NET 16h x 128 v_rep=2 T=512` | `18,466.2 us` | **`3,737.1 us`** | **`+394.1%` (`4.94x`)** |
| **MoltenVK** | `GATED_DELTA_NET 16h x 128 v_rep=2 T=1` | `70.91 us` | **`45.69 us`** | **`+55.2%`** |
| **MoltenVK** | `MUL_MAT_ID 256x8 q4_K n=1` | `153.86 us` | **`117.62 us`** | **`+30.8%`** |
| **MoltenVK** | `MUL_MAT_ID 256x8 q3_K n=1` | `112.93 us` | **`106.83 us`** | **`+5.7%`** |
| **KosmicKrisp** | `MUL_MAT_ID 256x8 q8_0` | baseline | tuned | **`+30.3%`** |
| **KosmicKrisp** | `MUL_MAT_ID 256x8 q3_K` | baseline | tuned | **`+14.9%`** |
| **KosmicKrisp** | `MUL_MAT_ID 256x8 q2_K` | baseline | tuned | **`+11.2%`** |
| **KosmicKrisp** | `MUL_MAT_ID 256x8 q4_K` | baseline | tuned | **`+7.8%`** |

## Correctness Verification (`ee95055`)

- **Targeted Operator Suite:** **`1,004 / 1,004` PASS** (`502 / 502` on MoltenVK + `502 / 502` on KosmicKrisp) covering `L2_NORM`, `RMS_NORM`, `GATED_DELTA_NET`, `MUL_MAT_ID`, and production `k=2048` shapes.
- **Full Matrix Reference (PR #53 `1f8fa00`):** **`8,456 / 8,456` PASS** (`2,913 / 2,913` `MUL_MAT` + `1,315 / 1,315` `MUL_MAT_ID` across both MoltenVK and KosmicKrisp).
- **Trimmed KosmicKrisp Regressions:** Live M4 ABBA caught KosmicKrisp regressions on `GATED_DELTA_NET` SLM prefill (`-15.9%` `T=512`), `rms_subgroups` (`-36.9%`), and `Q3_K` `n=1` FP16-B (`-31.4%`); all three were scoped off KosmicKrisp M4 before merge in `e62d5da` while remaining active on MoltenVK M4.
