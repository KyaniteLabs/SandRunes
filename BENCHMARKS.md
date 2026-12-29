# SandRunes Benchmarks (`v0.10.3`, December 2026)

**Real speeds across 12 verified silicon targets (`46` paired `N=12` cold-launch `ABCCBA` `-r 1` Holm-Bonferroni receipts, `436` rows, `301/301` stored Holm values reconciled).** Every active row below comes from uncontended live hardware runs with background GPU workloads paused (except where explicitly noted in the host notes), and every model family ships with its official manufacturer sampling profile checked with a live generation smoke test.

- **Active release line:** `v0.10.3` (12 verified silicon targets: Apple `M1`, `M1 Pro` Honeykrisp `0x6f` + scalar, `M4` Metal/MoltenVK/KosmicKrisp, AMD RDNA2 `RADV`, Intel UHD Gen9 `ANV`, NVIDIA `RTX 2060 Max-Q` CUDA + Vulkan, `GTX 1060 sm_61`, `Jetson Orin Nano sm_87`, `Tesla T4`/`T4x2 sm_75`, `L40S sm_89`, `RTX PRO 6000 sm_120`, and AMD `EPYC Zen 4` AVX-512 CPU)
- **Models tested:** `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `Inkling-2-Mini`, `LFM3-1.7B`, `Qwen3.5-4B`, `Bonsai-27B Q1_0`, `Qwen4-35B-A3B` (`IQ2_XXS-192E`, `GSQ-RCO IQ3_XXS`, `REAP-E176`, `Q4_K_M`), `Cascade-3-30B-A3B`, `Dory 2.0-4B`, `MiniCPM5-15B-A2.5B`, `LFM2.5-24B-A2B`, `LFM2.5-8B-A1B`, `Gemma4-E4B-it`, `Qwen3.5-9B`, `Qwen3-4B`, `kg2-2547`, and `LFM2.5-1.2B`
- **Reproduce or contribute a receipt:** `sandrunes prove <model.gguf> --compare-stock --markdown [--device-label ...]`, [`tools/sandrune/bench_matrix.py`](tools/sandrune/bench_matrix.py), [`tools/sandrune/bench_ledger_validate.py`](tools/sandrune/bench_ledger_validate.py), and [`site/benchmarks.json`](site/benchmarks.json)

## Visual Summary (`v0.10.3` Line)

Generated deterministically from [`site/benchmarks.json`](site/benchmarks.json) and documented empirical roof constants via [`tools/sandrune/generate_benchmark_svgs.py`](tools/sandrune/generate_benchmark_svgs.py) (`--check` enforced in `preflight_check.py`).

![Cross-Silicon Flagship Speedups (N=12 Cold ABCCBA, Holm-Bonferroni)](docs/sandrune/charts/v1-cross-silicon-speedup.svg)

![Qwen3.5-4B 7-Quant + q8_0 KV Cross-Backend Pareto](docs/sandrune/charts/v1-qwen35-7quant-pareto.svg)

![27B-30B Big-Dense Throughput and Verified VRAM Compression](docs/sandrune/charts/v1-big-dense-and-vram.svg)

![Empirical DRAM Bandwidth Roof Saturation](docs/sandrune/charts/v1-dram-roofline-saturation.svg)

---

<!-- OPTB_ZEROREG_START -->
## Option B & Zero-Regression Fair Iso-Config Verification (`c700721`, Version Held `0.10.3`)

Every row below comes from paired cold-launch `N=12` `ABCCBA` (`-r 1`, `5,000` bootstrap resamples at seed `20261227`), exact doubled-rank DP two-sided Wilcoxon, and Holm-Bonferroni `p_holm_primary` inside the audited ledger (`46` receipts, `436` rows, `416` active, `281` active verified `iso_config_engine`, `40` active `iso_declared_partial_evidence`, `24` quarantined `diagnostic_gate_failed`, `301/301` stored receipt Holm values reconciled with `0` mismatches, `0` serialized leaks). Candidate head: `c7007216a06180dac972f9d0c9425701d311e8b0` (`0.10.3` held).

### 1. Four-Host Zero-Regression Verification (`c700721`)

| Platform & Backend | Model | Baseline | `pp512` (ctrl -> `c700721`) | `tg64` (ctrl -> `c700721`) | Ratio (`pp` / `tg`) | `p_holm` (`pp` / `tg`) | Verdicts |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **Apple M1 Pro `0x6f` (`KHR_coopmat`)** | `Inkling-2-Mini` | `v0.10.3` | `140.26` -> **`140.73`** | `11.72` -> **`11.70`** | `1.0034x` / `0.9987x` | `0.000977` / `0.026855` | `WIN` / `REGRESSION` |
| **Apple M1 8 GiB (`Metal MTL0`)** | `Qwen3.5-4B Q4_K_M` | `v0.10.3` | `212.75` -> **`214.26`** | `19.26` -> **`19.21`** | `1.0075x` / `0.9974x` | `0.004883` / `0.151367` | `WIN` / `EQUIVALENT_2PCT` |
| **AMD RDNA2 (`RADV` 3-arm)** | `Qwen4-35B-A3B` | `v0.10.3` | `125.58` -> **`171.95`** | `19.87` -> **`21.57`** | `1.3698x` / `1.0872x` | `0.005859` / `0.005859` | `WIN` / `WIN` |
| **AMD RDNA2 (`RADV` 3-arm)** | `Qwen4-35B-A3B` | `upstream_stock` | `172.55` -> **`171.95`** | `21.09` -> **`21.57`** | `0.9969x` / `1.0212x` | `0.005859` / `0.006836` | `REGRESSION` / `WIN` |
| **AMD RDNA2 (`RADV` 3-arm)** | `Inkling-2-Mini` | `v0.10.3` | `66.55` -> **`73.19`** | `18.39` -> **`18.79`** | `1.0996x` / `1.0221x` | `0.005859` / `0.005859` | `WIN` / `WIN` |
| **AMD RDNA2 (`RADV` 3-arm)** | `Inkling-2-Mini` | `upstream_stock` | `68.91` -> **`73.19`** | `17.05` -> **`18.79`** | `1.0616x` / `1.1033x` | `0.005859` / `0.005859` | `WIN` / `WIN` |
| **RTX 2060 Max-Q (`Vulkan` `_bcol`)** | `Bonsai-27B Q1_0` | `v0.10.3` | `244.77` -> **`325.78`** | `35.43` -> **`35.12`** | `1.3314x` / `0.9891x` | `0.003906` / `0.016113` | `WIN` / `REGRESSION` |
| **RTX 2060 Max-Q (`Vulkan` `_bcol`)** | `Bonsai-27B Q1_0` | `upstream_stock` | `274.49` -> **`325.78`** | `13.84` -> **`35.12`** | `1.1871x` / `2.5367x` | `0.003906` / `0.003906` | `WIN` / `WIN` |
| **RTX 2060 Max-Q (`CUDA sm_75`)** | `Bonsai-27B Q1_0` | `v0.10.3` | `344.69` -> **`348.17`** | `20.76` -> **`21.62`** | `1.0097x` / `1.0403x` | `0.003906` / `0.003906` | `WIN` / `WIN` |
| **RTX 2060 Max-Q (`CUDA sm_75`)** | `Bonsai-27B Q1_0` | `upstream_stock` | `347.88` -> **`348.17`** | `21.72` -> **`21.62`** | `1.0014x` / `0.9980x` | `0.010254` / `0.010254` | `WIN` / `REGRESSION` |

### 2. `Qwen3.5-4B` 7-Quant + `q8_0` KV Sweep Across Three Paths (`pp512` / `tg128`, `N=12` cold `ABCCBA`)

The same 7 `Qwen3.5-4B` GGUFs (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M` `f16` + `q8_0` KV, `IQ4_XS`, `Q3_K_M`, `UD-IQ3_XXS`) ran on Apple M1 Pro Honeykrisp (both `0x6f KHR_coopmat` and stock Mesa scalar `matrix cores: none` for direct ablation), NVIDIA RTX 2060 Max-Q Vulkan, and NVIDIA RTX 2060 Max-Q CUDA.

#### Apple M1 Pro `16 GiB` Honeykrisp `0x6f` (`KHR_coopmat` enabled on all 3 arms, `-lm mmap`)

| Quant (KV) | `c700721` `pp512`/`tg128` | `v0.10.3` `pp512`/`tg128` | `stock` `pp512`/`tg128` | vs `stock` (`pp`/`tg` ratio, `p_holm`) | vs `v0.10.3` (`pp`/`tg` ratio, `p_holm`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `Q8_0` (`f16`) | **`350.50` / `25.56`** | `349.71` / `25.59` | `199.14` / `12.79` | `1.7599x`/`1.9987x` (`0.015625` / `0.015625`) | `1.0019x`/`0.9996x` (`0.015625` / `1.000000`) |
| `Q6_K` (`f16`) | **`343.61` / `25.97`** | `342.98` / `25.94` | `150.17` / `19.59` | `2.2881x`/`1.3238x` (`0.015625` / `0.015625`) | `1.0020x`/`1.0010x` (`0.341797` / `0.738281`) |
| `Q5_K_M` (`f16`) | **`341.90` / `25.25`** | `341.22` / `25.21` | `169.73` / `19.31` | `2.0148x`/`1.3075x` (`0.015625` / `0.015625`) | `1.0015x`/`1.0014x` (`0.088867` / `1.000000`) |
| `Q4_K_M` (`f16`) | **`344.22` / `28.46`** | `343.42` / `28.46` | `184.14` / `20.36` | `1.8692x`/`1.3978x` (`0.015625` / `0.015625`) | `1.0027x`/`0.9996x` (`0.088867` / `1.000000`) |
| `Q4_K_M` (`q8_0`) | **`345.17` / `27.68`** | `343.90` / `27.67` | `183.62` / `19.97` | `1.8794x`/`1.3819x` (`0.015625` / `0.015625`) | `1.0040x`/`1.0005x` (`0.015625` / `1.000000`) |
| `IQ4_XS` (`f16`) | **`336.57` / `28.97`** | `336.18` / `28.95` | `197.98` / `14.96` | `1.6997x`/`1.9364x` (`0.015625` / `0.015625`) | `1.0018x`/`1.0003x` (`0.694336` / `1.000000`) |
| `Q3_K_M` (`f16`) | **`345.87` / `29.19`** | `344.90` / `29.21` | `161.50` / `16.68` | `2.1428x`/`1.7476x` (`0.015625` / `0.015625`) | `1.0027x`/`0.9989x` (`0.102051` / `1.000000`) |
| `UD-IQ3_XXS` (`f16`) | **`342.52` / `27.76`** | `341.72` / `27.75` | `192.40` / `18.91` | `1.7808x`/`1.4689x` (`0.015625` / `0.015625`) | `1.0023x`/`0.9999x` (`0.020508` / `1.000000`) |

#### Apple M1 Pro `16 GiB` Honeykrisp Scalar (`matrix cores: none`, stock Mesa ICD ablation)

| Quant (KV) | `c700721` `pp512`/`tg128` | `v0.10.3` `pp512`/`tg128` | `stock` `pp512`/`tg128` | vs `stock` (`pp`/`tg` ratio, `p_holm`) | vs `v0.10.3` (`pp`/`tg` ratio, `p_holm`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `Q8_0` (`f16`) | **`216.17` / `25.14`** | `213.18` / `25.08` | `135.71` / `12.76` | `1.5915x`/`1.9705x` (`0.015625` / `0.015625`) | `1.0138x`/`1.0025x` (`0.015625` / `0.034180`) |
| `Q6_K` (`f16`) | **`209.02` / `25.88`** | `206.18` / `25.82` | `100.60` / `19.55` | `2.0766x`/`1.3217x` (`0.015625` / `0.015625`) | `1.0139x`/`1.0029x` (`0.015625` / `0.205078`) |
| `Q5_K_M` (`f16`) | **`210.22` / `24.78`** | `207.43` / `24.72` | `116.88` / `19.30` | `1.7980x`/`1.2840x` (`0.015625` / `0.015625`) | `1.0132x`/`1.0020x` (`0.015625` / `0.528809`) |
| `Q4_K_M` (`f16`) | **`212.43` / `27.60`** | `209.62` / `27.53` | `128.27` / `20.79` | `1.6565x`/`1.3275x` (`0.015625` / `0.015625`) | `1.0135x`/`1.0022x` (`0.015625` / `0.528809`) |
| `Q4_K_M` (`q8_0`) | **`212.62` / `27.14`** | `209.62` / `27.04` | `128.07` / `20.50` | `1.6584x`/`1.3227x` (`0.015625` / `0.015625`) | `1.0142x`/`1.0032x` (`0.015625` / `0.205078`) |
| `IQ4_XS` (`f16`) | **`211.53` / `28.44`** | `208.83` / `28.40` | `131.60` / `15.20` | `1.6064x`/`1.8698x` (`0.015625` / `0.015625`) | `1.0131x`/`1.0018x` (`0.015625` / `0.439453`) |
| `Q3_K_M` (`f16`) | **`187.89` / `28.05`** | `185.60` / `27.93` | `112.66` / `16.86` | `1.6676x`/`1.6629x` (`0.015625` / `0.015625`) | `1.0123x`/`1.0033x` (`0.015625` / `0.015625`) |
| `UD-IQ3_XXS` (`f16`) | **`208.22` / `27.32`** | `205.21` / `27.23` | `122.02` / `18.99` | `1.7066x`/`1.4389x` (`0.015625` / `0.015625`) | `1.0146x`/`1.0032x` (`0.015625` / `0.528809`) |

#### NVIDIA RTX 2060 Max-Q `6 GiB` Vulkan (`coopmat1`, `-lm none`)

| Quant (KV) | `c700721` `pp512`/`tg128` | `v0.10.3` `pp512`/`tg128` | `stock` `pp512`/`tg128` | vs `stock` (`pp`/`tg` ratio, `p_holm`) | vs `v0.10.3` (`pp`/`tg` ratio, `p_holm`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `Q8_0` (`f16`) | **`1165.34` / `43.18`** | `1158.98` / `43.08` | `1301.19` / `35.41` | `0.8957x`/`1.2198x` (`0.015625` / `0.015625`) | `1.0055x`/`1.0016x` (`0.015625` / `1.000000`) |
| `Q6_K` (`f16`) | **`1063.50` / `47.82`** | `1058.68` / `47.84` | `1083.13` / `49.81` | `0.9826x`/`0.9607x` (`0.015625` / `0.015625`) | `1.0070x`/`1.0001x` (`0.053711` / `1.000000`) |
| `Q5_K_M` (`f16`) | **`1121.10` / `50.03`** | `1114.29` / `50.13` | `1151.38` / `50.82` | `0.9739x`/`0.9866x` (`0.015625` / `0.015625`) | `1.0066x`/`1.0020x` (`0.015625` / `1.000000`) |
| `Q4_K_M` (`f16`) | **`1170.86` / `54.10`** | `1164.93` / `54.01` | `1210.12` / `54.35` | `0.9676x`/`0.9963x` (`0.015625` / `1.000000`) | `1.0050x`/`1.0024x` (`0.015625` / `1.000000`) |
| `Q4_K_M` (`q8_0`) | **`1161.87` / `53.55`** | `1153.48` / `53.68` | `1207.98` / `53.84` | `0.9619x`/`0.9967x` (`0.015625` / `1.000000`) | `1.0071x`/`0.9981x` (`0.015625` / `1.000000`) |
| `IQ4_XS` (`f16`) | **`1203.40` / `51.23`** | `1197.24` / `51.14` | `1253.25` / `39.82` | `0.9606x`/`1.2877x` (`0.015625` / `0.015625`) | `1.0050x`/`1.0026x` (`0.015625` / `1.000000`) |
| `Q3_K_M` (`f16`) | **`1110.75` / `52.78`** | `1105.01` / `52.39` | `1168.11` / `44.69` | `0.9508x`/`1.1797x` (`0.015625` / `0.015625`) | `1.0052x`/`1.0050x` (`0.015625` / `0.268555`) |
| `UD-IQ3_XXS` (`f16`) | **`1197.93` / `52.92`** | `1190.53` / `52.82` | `1317.41` / `46.40` | `0.9096x`/`1.1404x` (`0.015625` / `0.015625`) | `1.0068x`/`1.0014x` (`0.015625` / `1.000000`) |

#### NVIDIA RTX 2060 Max-Q `6 GiB` CUDA (`sm_75`, `-lm none`)

| Quant (KV) | `c700721` `pp512`/`tg128` | `v0.10.3` `pp512`/`tg128` | `stock` `pp512`/`tg128` | vs `stock` (`pp`/`tg` ratio, `p_holm`) | vs `v0.10.3` (`pp`/`tg` ratio, `p_holm`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `Q8_0` (`f16`) | **`1681.77` / `47.60`** | `1700.71` / `45.31` | `1682.32` / `47.31` | `0.9995x`/`1.0062x` (`1.000000` / `0.015625`) | `0.9885x`/`1.0505x` (`0.015625` / `0.015625`) |
| `Q6_K` (`f16`) | **`1539.44` / `54.39`** | `1549.90` / `52.78` | `1541.71` / `54.16` | `0.9986x`/`1.0047x` (`1.000000` / `0.015625`) | `0.9927x`/`1.0313x` (`0.015625` / `0.015625`) |
| `Q5_K_M` (`f16`) | **`1546.09` / `59.28`** | `1560.36` / `57.39` | `1547.23` / `59.23` | `0.9997x`/`0.9994x` (`1.000000` / `1.000000`) | `0.9921x`/`1.0356x` (`0.015625` / `0.015625`) |
| `Q4_K_M` (`f16`) | **`1600.89` / `66.21`** | `1592.02` / `64.30` | `1599.68` / `66.35` | `1.0005x`/`0.9980x` (`1.000000` / `0.039062`) | `1.0056x`/`1.0298x` (`0.016602` / `0.015625`) |
| `Q4_K_M` (`q8_0`) | **`1587.76` / `65.88`** | `1583.92` / `63.86` | `1588.96` / `66.01` | `0.9995x`/`0.9987x` (`1.000000` / `0.225586`) | `1.0024x`/`1.0317x` (`0.272949` / `0.015625`) |
| `IQ4_XS` (`f16`) | **`1741.68` / `73.15`** | `1742.14` / `68.09` | `1741.17` / `73.74` | `1.0000x`/`0.9917x` (`1.000000` / `0.015625`) | `0.9996x`/`1.0735x` (`1.000000` / `0.015625`) |
| `Q3_K_M` (`f16`) | **`1604.08` / `60.43`** | `1599.41` / `58.89` | `1602.05` / `59.81` | `1.0011x`/`1.0112x` (`1.000000` / `0.015625`) | `1.0029x`/`1.0276x` (`0.272949` / `0.015625`) |
| `UD-IQ3_XXS` (`f16`) | **`1587.78` / `51.67`** | `1592.51` / `50.54` | `1586.91` / `51.71` | `0.9995x`/`0.9991x` (`1.000000` / `0.703613`) | `0.9969x`/`1.0234x` (`0.183105` / `0.015625`) |

- **Root-caused RTX 2060 Vulkan vs CUDA trade-off (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`):** On the exact same RTX 2060 Max-Q, `c700721` CUDA recovers `+2.0%` to `+7.4%` decode lost in `v0.10.3` and tracks upstream `stock`. Pre-existing `v0.10.3` Turing Vulkan `Qwen3.5-4B` `pp512` trails `stock` (`525dba5`) by `-1.8%` to `-10.4%` across the 7 quants because `use_b_rm` (`ggml-vulkan.cpp:2996`) globally forces row-major `buf_b_rm` onto Turing `coopmat1` for every quant except `Q1_0` (which jumped `+33.14%` once excluded via `ggml_vk_nv_q1_0_bcol` at `:2951-2957`), compounded by `wt_nv_l` (`128x128 BK=64`, `1` WG/SM on Turing, `:5847-5863`). On Vulkan `tg128`, `Q6_K` (`-4.0%` vs `stock`) misses `nv_turing_q6_f16b_n1` (`:7349-7365`, `:14291`, `:14484-14492`, gated to `k >= 4096` vs `Qwen3.5-4B`'s `k=2560`/`m=9216`), and `Q5_K_M` (`-1.6%` vs `stock`) uses `SHMEM rows=8` (`:7653-7661`), while `IQ4_XS`/`Q8_0`/`Q3_K_M`/`UD-IQ3_XXS` beat `stock` decode by `+14.0%` to `+28.7%`.

### 3. `27B-30B` Big-Dense Cross-Silicon Sweep (`Qwen3.8-27B` & `Muse-Glimmer-1.5-30B`)

| Silicon & Backend | Model & Quant | `c700721` `pp512`/`tg` | `v0.10.3` `pp512`/`tg` | `stock` `pp512`/`tg` | Peak VRAM (`c700721` vs `v0.10.3`) | vs `stock` (`pp`/`tg` ratio, `p_holm`, verdict) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| RTX PRO 6000 `96 GiB` (`sm_120`, `CUDA 13.0`) | `Qwen3.8-27B` `Q8_0` | **`4793.76` / `50.67`** | `4713.07` / `49.15` | `4807.44` / `50.64` | `26963` vs `27335` MiB (`-372`) | `0.9970x`/`1.0006x` (`0.003906` `REGRESSION` / `0.003906` `WIN`) |
| RTX PRO 6000 `96 GiB` (`sm_120`, `CUDA 13.0`) | `Muse-Glimmer-1.5-30B` `Q8_0` | **`5055.62` / `49.66`** | `5104.72` / `48.71` | `5052.08` / `49.60` | `27715` vs `27991` MiB (`-276`) | `1.0004x`/`1.0013x` (`0.016113` `WIN` / `0.003906` `WIN`) |
| 2x Tesla T4 `sm_75` (`-sm layer -ts 1/1`) | `Qwen3.8-27B` `UD-Q4_K_XL` | **`304.28` / `12.88`** | `307.42` / `12.74` | `297.58` / `12.50` | `16686` vs `17058` MiB (`-372`) | `1.0150x`/`1.0235x` (`0.212402` `INCONCLUSIVE` / `0.212402` `INCONCLUSIVE`) |
| 2x Tesla T4 `sm_75` (`-sm layer -ts 1/1`) | `Muse-Glimmer-1.5-30B` `UD-Q4_K_XL` | **`322.32` / `15.02`** | `321.23` / `14.90` | `320.00` / `14.82` | `15078` vs `15330` MiB (`-252`) | `1.0063x`/`1.0127x` (`0.096680` `EQUIVALENT_2PCT` / `0.003906` `WIN`) |
| Apple M4 `16 GiB` (`Metal MTL0`, standing server active) | `Qwen3.8-27B` `UD-IQ3_XXS` | **`56.55` / `7.01`** | `56.06` / `6.84` | `56.34` / `6.94` | `11975` vs `12123` MiB (`-148`) | `1.0114x`/`1.0128x` (`1.000000` `INCONCLUSIVE` / `1.000000` `INCONCLUSIVE`) |
| Apple M4 `16 GiB` (`Metal MTL0`, standing server active) | `Muse-Glimmer-1.5-30B` `UD-IQ2_XS` | **`55.04` / `6.47`** | `55.01` / `6.16` | `52.92` / `6.32` | `12168` vs `12176` MiB (`-9`) | `1.0250x`/`1.0013x` (`0.769043` `INCONCLUSIVE` / `1.000000` `INCONCLUSIVE`) |

- **Apple M4 `16 GiB` host note:** The complete 2-cell M4 receipt ran while a standing server (`Qwen4-REAP-E176`) was resident alongside desktop apps, leaving wide `~25%` page-fault swings (`8/8 INCONCLUSIVE`). Standalone standing-server-paused Cell 1 (`Qwen3.8-27B UD-IQ3_XXS`) cross-check measured `53.80/6.69` (`head`) vs `54.78/6.72` (`v0.10.3`) and `53.02/6.55` (`stock`), confirming the flat band under external USB `mmap` latency.

### 4. Empirical Quant Selection & Cleanup Guide (`v1.0` / `v1.1` Recommendation)

- **Keep & test this 7-quant Pareto basis:** `Q8_0` (near-FP16 reference), `Q6_K` (high-precision sweet spot), `Q5_K_M` (balanced mid-size), `Q4_K_M` (default quality/speed pick), `IQ4_XS` (strongest small-footprint `tg128` on Honeykrisp `0x6f` & CUDA `sm_75`), `Q3_K_M` (sub-4-bit K-quant fallback), and `UD-IQ3_XXS` (dynamic-quantized minimal footprint).
- **Default KV cache:** Use `-ctk q8_0 -ctv q8_0` for long sessions; measured `Q4_K_M` `q8_0` KV stays within `~1-3%` of `f16` KV speed across Honeykrisp `0x6f`, RTX 2060 VK, and RTX 2060 CUDA while cutting KV RAM roughly in half.
- **Skip or clean up (dominated / redundant):** legacy non-K quants (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`), uncalibrated `Q2_K` without imatrix, and `IQ1_*` on dense models `<= 8B` (quality degrades faster than speed/size improves; reserve `Q1_0` for `Bonsai-27B` native 1-bit popcount).
- **Voluntary Community Silicon Receipts (privacy-preserving):** Have hardware we do not own (`Apple M5 / M5 Pro / M5 Max / M5 Ultra / M6 / M7+`, AMD RDNA3/4/Strix Halo, Intel Arc/Battlemage/Lunar Lake, NVIDIA Ada/Hopper/Blackwell, Qualcomm Snapdragon X, Arm/RISC-V SBCs)? Sharing is strictly voluntary with zero auto-upload. Strip home paths, usernames, hostnames, and private IPs before submitting a local JSON via `.github/ISSUE_TEMPLATE/050-silicon-receipt.yml`.
<!-- OPTB_ZEROREG_END -->

---

## `v0.10.3` Elastic Latent Recurrence: NVIDIA Dory 2.0 4B Receipts (December 2026)

Uncontended live silicon measurements for `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`Q4_K_M`, quantized by `Xylolabs`, `2.503 GiB`, `52` physical layers: `14` input / `24` recurrent / `14` output, expanding to `124` effective layers at `k=4`) at `8192` context, `f16` KV cache, FlashAttention enabled, and `0` competing GPU compute processes.

| Platform & Backend | Loops `k` | KV Mode | Compute / Peak FB (MiB) | Mean / Peak SM | Peak Mem BW | Prefill (`2437` tok) | Decode (`tok/s`) | Notes |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Apple M4 (`24 GiB`, macOS Metal `MTL0`)** | `1` | `last_loop` | unified | n/a | n/a | `282.18 tok/s` | `28.23 tok/s` | Upstream `dory2` baseline (`k=1`) |
| **Apple M4 (`24 GiB`, macOS Metal `MTL0`)** | `2` | `last_loop` | unified | n/a | n/a | n/a | **`15.30 tok/s`** | `SandRunes v0.10.2` hoisted `(i, k)` conditioning + graph reuse (`126` graphs reused, `+6.8%` vs `14.33 tok/s` without reuse) |
| **NVIDIA RTX 2060 Max-Q (`6 GiB`, CUDA `sm_75`)** | `1` | `last_loop` | `2822 / 2834` | `83.6% / 97%` | `65%` | `1309.90 tok/s` | `52.44 tok/s` | `3/4` pillars passed inside `4096/2048` cap |
| **NVIDIA RTX 2060 Max-Q (`6 GiB`, CUDA `sm_75`)** | `2` | `last_loop` | `2850 / 2862` | `88.2% / 95%` | `65%` | `899.93 tok/s` | `37.58 tok/s` | `-52%` HTML5 no-think output tokens vs `k=1` |
| **NVIDIA RTX 2060 Max-Q (`6 GiB`, CUDA `sm_75`)** | `2` | `per_loop` | `2946 / 2958` | `88.6% / 98%` | `65%` | `889.79 tok/s` | `37.21 tok/s` | `+96 MiB` KV overhead vs `last_loop` at `8192` ctx |
| **NVIDIA RTX 2060 Max-Q (`6 GiB`, CUDA `sm_75`)** | `4` | `last_loop` | `2902 / 2914` | `92.3% / 99%` | `65%` | `545.23 tok/s` | `23.68 tok/s` | `+80 MiB` state overhead vs `k=1`; `~2.8 GiB` free VRAM headroom; `3/4` pillars passed |

- **Memory scaling:** On the `6 GiB` RTX 2060 Max-Q, every tested loop count and KV mode remained under `2960 MiB` peak framebuffer. Moving `k=1 -> k=4` under `last_loop` added `+80 MiB`.
- **Reasoning compression:** Increasing `k=1 -> k=2/4` traded raw `tok/s` for shorter outputs (`-52%` and `-48%` HTML5 no-think tokens) and enabled `k=4` to complete valid Python code within the `2048`-token cap.

---

## `v1.0.0` Uncontended Physical-Ceiling Verification (December 2026)

Every row below ran uncontended (standing server stopped, zero competing GPU processes, restored to HTTP 200 `/health`) with paired symmetric ABBA (`A1-B1-B2-A2`, two-sided 95% CI). Full falsification table: [`docs/sandrune/FALSIFICATIONS.md`](docs/sandrune/FALSIFICATIONS.md).

| Platform & Backend | Workload | Before | After (`v1.0.0`) | Gain (95% CI) | Gate Matrix |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Apple M4 (`16 GiB`, Metal `MTL0`)** | `Qwen4-35B-A3B IQ2_XXS-192E` `tg128` (standalone) | `34.047 +- 0.664` t/s | **`35.289 +- 0.458` t/s** | **`+3.65%`** (`[+0.484, +2.000]`, `6/7`) | `MUL_MAT 2855/2855`, `MUL_MAT_ID 1278/1278`, `SSM_SCAN 52/52` |
| **AMD Custom APU 0405 (`16 GiB`, RDNA2 `RADV`)** | `Inkling-2-Mini-M4-v2` `tg64` (`Q2_0` DP4A) | `17.059 +- 0.026` t/s | **`18.302 +- 0.023` t/s** | **`+7.29%`** (`[+1.203, +1.283]`, `7/7`) | `MUL_MAT 2999/2999`, `MUL_MAT_ID 1376/1376`, `FA 6269/6269`, `SSM_SCAN 47/47` |
| **AMD Custom APU 0405 (`16 GiB`, RDNA2 `RADV`)** | `Inkling-2-Mini-M4-v2` `pp256` (`-ub 512` vs `128`) | `49.335 +- 0.027` t/s | **`51.920 +- 0.009` t/s** | **`+5.24%`** (`[+2.540, +2.629]`, `4/4`) | Same binary |
| **Apple M1 Pro (`16 GiB`, Honeykrisp `0x6f`)** | `Cascade-3-30B-A3B` `tg64` (`iq2xs_shmem_grid=0`) | `29.465 +- 0.085` t/s | **`29.671 +- 0.086` t/s** | **`+0.70%`** (`[+0.125, +0.286]`, `10/11`) | `MUL_MAT_ID 1364/1364`, `FA 6269/6269`, `SSM_SCAN 47/47` |
| **Apple M1 Pro (`16 GiB`, Honeykrisp `0x6f`)** | `MUL_MAT_ID iq2_xs n=4` (`m=768,k=2048,E=128,k_used=8`) | `620.47 us` (`162.2 GF`) | **`337.77 us` (`298.0 GF`)** | **`1.84x`** (`MMID_BATCH` exclusion) | `MUL_MAT_ID 1364/1364` |

---

## Late-December 2026 Pre-`v1.0` Multi-Vendor Paired `N=12` Verification (`v0.10.3` Line)

Every row below summarizes the `34`-receipt (`33` primary + `w2_fitq2_native_v1rc_t4x2_v5`; `256` rows, `250` active, `115` active verified `iso_config_engine`, `40` active `iso_declared_partial_evidence`, `24` quarantined in `diagnostic_gate_failed`, `0` serialized leaks) campaign held strictly at version `0.10.3`. Candidate builds vary by row: frozen PR `#438` (`3c4fb9bd`), same-binary `v0.10.3` (`54032621`) `0x6f` ICD isolation, targeted `91be8fb9` remediation builds, plus the final surgical patches (`fix_m4_reap_e176_residual.patch` on M4 Metal `v2` and `mmvq_small_k_fast.patch` on Colab `T4`). Exact control/candidate SHA, patch digest, and experiment design are listed per row. Paired cold-launch `N=12` `ABBA`/`ABCCBA` (`-r 1`, `5,000` bootstrap resamples at seed `20261227`), exact doubled-rank DP two-sided Wilcoxon, Holm-Bonferroni `p_holm_primary` (`129/129` stored receipt values reconciled, `0` mismatches).

| Platform & Backend | Workload | Control (SHA) | Candidate (SHA / Design) | Ratio (`p_holm_primary`) | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Apple M1 (`8 GiB`, `KosmicKrisp` Vulkan)** | `Qwen3.5-4B Q4_K_M` `pp512` / `tg64` | `36.98` / `15.33` (`stock` `525dba5`) | **`119.9` / `16.11`** (`3c4fb9bd` `iso_config_engine`) | **`3.2405x` / `1.0511x`** (`0.011719`) | `12/12` `WIN`; vs `v0.10.3`: `1.0072x` / `1.0025x` |
| **Apple M1 (`8 GiB`, Metal `MTL0`)** | `Qwen3.5-4B Q4_K_M` `pp512` / `tg64` | `213.0` / `19.26` (`54032621`) | **`214.8`** / `19.07` (`3c4fb9bd` `iso_config_engine`) | **`1.0085x`** / `0.9907x` (`0.023438` / `0.011719`) | `Nanbeige4.3-3B` & `Gemma4-E4B` `EQUIVALENT_2PCT` vs `stock` |
| **Apple M1 Pro (`15.6 GiB`, Honeykrisp `0x6f` `2x2`)** | `Cascade-3-30B-A3B (XS-IQ4NL-IQ2XS)` `pp512` / `tg64` | `106.8` / `29.58` (`54032621` scalar) | **`254.6` / `30.10`** (`54032621` `icd_driver_ablation`) | **`2.3831x` / `1.0174x`** (`0.009766` / `0.047852`) | Isolates `0x6f` coopmat (`54032621->3c4fb9bd`: `1.0003x` `EQUIVALENT_2PCT`) |
| **Apple M1 Pro (`15.6 GiB`, Honeykrisp `0x6f` `2x2`)** | `LFM3-1.7B-Q5_K_M` `pp512` / `tg64` | `327.8` / `43.14` (`stock` `525dba5`) | **`543.8` / `56.18`** (`3c4fb9bd` `iso_config_engine`) | **`1.6591x` / `1.3031x`** (`0.009766`) | `12/12` `WIN` (scalar vs `stock`) |
| **Apple M1 Pro (`15.6 GiB`, Honeykrisp `0x6f`)** | `Qwen4-35B-A3B` `pp512` / `tg64` (native `8x8`) | `141.2` / `18.29` (`54032621`) | **`191.3` / `19.92`** (`91be8fb9+sr_v1rc_fixes` `iso`) | **`1.3579x` / `1.0836x`** (`0.000977`) | No env workaround; server rows quarantined (prompt-order `151_vs_76`, `SelfForge eff` `0.001465`) |
| **Apple M1 Pro (`15.6 GiB`, Honeykrisp `0x6f`)** | `Inkling-2-Mini` v2 `pp512` / `tg64` | `66.85` / `8.842` (`stock` `525dba5`) | **`79.86` / `10.86`** (`91be8fb9+inkling2_v2` `iso`) | **`1.1949x` / `1.2269x`** (`0.000977`) | `12/12`; `2x2` `54032621->3c4fb9bd` `pp 0.9931x` |
| **AMD RDNA2 Handheld (`14 GiB`, `RADV` 3-arm)** | `Qwen4-35B-A3B` `pp512` / `tg64` | `125.8` / `19.83` (`54032621`) | **`164.9` / `21.57`** (`3c4fb9bd` `iso_config_engine`) | **`1.3101x` / `1.0860x`** (`0.006836`) | vs `stock`: `0.9556x pp / 1.0180x tg`; `Inkling-2` `0.9576x pp / 1.0750x tg` |
| **Apple M4 Mini (`16 GiB`, Metal `MTL0`, post-fix `v2`)** | `Qwen4-REAP-E176` + `--ple` `pp` / `tg` / `chat_256` | `276.3` / `32.74` / `29.03` (`54032621`) | `276.6` / `33.00` / **`29.78`** (`3c4fb9bd+5f699d7c` `iso`) | `0.9978x` / `1.0075x` / **`1.0221x`** (`1.0` / `1.0` / `0.003906`) | 3-culprit fix cured SSE residual (`cold64` `1.0169x`, `eff` `1.0017x`, `0` loops) |
| **NVIDIA RTX 2060 Max-Q (`6 GiB`, CUDA `sm_75`)** | `LFM3` / `Dory2` / `Qwen3-4B` / `Bonsai-27B` `tg64` | `149.8 / 27.84 / 71.17 / 20.91` (`54032621`) | **`153.7 / 28.41 / 73.20 / 21.50`** (`3c4fb9bd` `iso`) | **`1.0263 / 1.0203 / 1.0272 / 1.0287x`** (`0.003906`) | `12/12` `WIN` on all 4; `Dory2` `pp512 1.0355x`; `Q1_0` vs `stock`: `0.9867x` |
| **NVIDIA RTX 2060 Max-Q (`6 GiB`, Vulkan coopmat)** | `Bonsai-27B Q1_0` `pp512` / `tg64` | `276.1` / `14.09` (`stock` `525dba5`) | `246.9` / **`34.56`** (`3c4fb9bd` `iso_config_engine`) | `0.8942x` / **`2.4554x`** (`0.000977`) | `1.61x` faster decode than `CUDA0` (`21.50`), `-10.58%` `pp512` trade-off |
| **Intel UHD Graphics (`CML GT2`, `Vulkan0`)** | `Dory 2.0-4B` / `LFM3` `pp` / `tg` | `11.05/1.28`, `77.66/10.75` (`54032621`) | `11.09/1.28`, `77.99/10.77` (`3c4fb9bd` `iso`) | `0.9992-1.0037x` (`0.255859-1.0`) | `EQUIVALENT_2PCT`; `A9` opt-in fix (`N=6`, `91be8fb9+7abcf9f1`): `+42.80% pp / +57.68% tg` |
| **NVIDIA GTX 1060 (`6 GiB`, CUDA `sm_61`)** | `LFM3-1.7B Q4_K_M` `pp512` / `tg64` | `1,737` / `86.44` (`54032621`) | **`1,847` / `91.55`** (`91be8fb9+pascal_2d` `partial`) | **`1.0620x` / `1.0591x`** (`0.000977`) | `iso_declared_partial_evidence`, `MUL_MAT 3220/3220`; `A9` `Dory2` (`N=6`): `+44.60% pp / +34.51% tg` |
| **NVIDIA Jetson Orin Nano (`sm_87`, `NO_VMM`)** | `LFM3-1.7B Q4_K_M` `pp512` / `tg64` | `1,423` / `37.90` (`54032621`) | `1,417` / **`40.06`** (`91be8fb9+6f876e25` `partial`) | `0.9926x` / **`1.0580x`** (`0.092285` / `0.000977`) | `iso_declared_partial_evidence`, `12/12` `tg64`, `0` OOMs, `MUL_MAT 3220/3220` |
| **AMD EPYC Zen 4 (`AVX-512` CPU, vs `v0.10.3`)** | `LFM3` / `Dory2` / `Bonsai-27B` | `107.2/29.54`, `23.93/4.024`, `2.826/2.114` (`54032621`) | `107.3/28.05`, `23.84/3.970`, `2.900/2.008` (`3c4fb9bd` `iso`) | `0.9539-1.0370x` (primary `N=6` block-mean `0.875-1.0`; sec `N=12` `0.170898-1.0`) | `epyc_zen4_14` `UNDERPOWERED` (`N=6` block means; raw wins `1-8/12`); `11,279/11,279` CPU ops, `469/469` FITQ2, `192/192` OECP |
| **AMD EPYC Zen 4 (`AVX-512` CPU, vs `stock`)** | `LFM3` / `Bonsai-27B` (`Dory2` unsupported) | `105.2/28.76`, `2.837/2.133` (`a08d6ab7`) | `107.3/28.05`, `2.900/2.008` (`3c4fb9bd` `iso`) | `0.9436-1.0424x` (primary `N=6` block-mean `1.0`; sec `N=12` `0.444336-1.0`) | `epyc_zen4_14` `UNDERPOWERED` (`N=6` block means; raw wins `3-9/12`); `Dory2` `UNSUPPORTED_BASELINE` on `stock` |
| **NVIDIA L40S (`48 GiB`, CUDA `sm_89`)** | `Inkling-2-Mini` `pp2048` / `tg256` (`s1`) | `3,109` / `87.37` (`v0.10.3`, git SHA unrecorded) | **`5,101` / `110.6`** (`runner 814c06f2` `partial`) | **`1.6366x` / `1.2674x`** (`0.000977`) | `0.9928x` / `0.9992x` vs `stock` (`EQUIVALENT_2PCT`); `s2` `338.16/103.68`, `0` loops |
| **NVIDIA L40S (`48 GiB`, CUDA `sm_89`)** | `Qwen4-35B-A3B Q4_K_M` `s1` / `s2` | `5,032` / `123.7` (`s1`); `430.7/107.8` (`s2`) | `6,317` / `120.2` (`s1`); **`448.35/116.84`** (`s2`, `runner 814c06f2`) | `1.2544x` / `0.9722x` (`0.016113` / `0.000977`) | `s1` quarantined (`nvidia-smi` `>0.5s`); `s2` `ok=True`, `68.52%` util, beats `stock` `112.37 tg` |
| **NVIDIA L40S (`48 GiB`, CUDA `sm_89`)** | `Qwen4-35B-A3B` OECP KV splice `1K` / `4K` | `128.69` / `481.97 ms` cold | **`24.14` / `33.35 ms`** mem (`OECP`) | **`5.33x` / `14.45x`** | File `5.01x` / `12.09x`, `0` logit diff, UDS ping `19.80 us` |
| **NVIDIA Tesla `T4x2` (`sm_75`) & `EPYC Zen 4`** | `LFM3-1.7B` OECP KV splice `1K` / `4K` | `201.3/830.6` (`T4`), `10542/42404` (`CPU`) | **`11.31/19.05`** (`T4`), **`44.62/54.20`** (`CPU`) | **`17.80x/43.59x`** (`T4`), **`236.26x/782.39x`** (`CPU`) | `dmem == dfile` jumps at `1536 -> 1537` (`0.0 -> 0.206754`); `cpu_2048 = 0.458205` (`tok 55411`) |
| **NVIDIA Tesla `T4x2` (`sm_75`, `suite3_t4x2_v5`)** | `LFM3-1.7B` `FITQ 2.0` `fq4` / `fq2` VRAM | `4,577 MiB` (`F16` ctrl) | **`2,481` / `2,131 MiB`** (`fitq ee2a20dc`) | **`1.845x` / `2.148x`** (`PASS`) | PPL matches `F16` ctrl (`23.39/23.36`, `246.81/245.66`); `tg128`: `26.73` vs `90.42` `Q4_K_M`, `40.21` vs `111.24` `Q2_K`; `run_w2_fitq2_native.py` subprocess hit `timeout after 3600s` (`dory2_bf16` keys unpopulated, `2/4` keys) |
| **NVIDIA Colab `Tesla T4` (`sm_75`, `mmvq_fix`)** | `Gemma4-E4B` / `LFM3` `tg64` | `49.52` / `129.1` (`v0.10.3`) | `50.38` / `132.8` (`mmvq_small_k_fast.patch`, `runner 992e93a5`) | `1.0052x` / `1.0234x` (`0.053711`) | Quarantined (`util=48.63%`, `wall<2s`); `MUL_MAT 3220/3220`, `MUL_MAT_ID 1173/1173` |

- **Honest residuals:** `mmvq_small_k_fast.patch` cures the `L40S` `small_k=true` register cliff (`0/0` spills on `sm_75`/`sm_80`/`sm_89`) and is verified on `T4`, while full-VRAM `A100`/`L40S` `s1`/`s2` `Qwen4`/`SelfForge` re-runs await recovery from an external Colab non-T4 HTTP `503` outage; `RTX 2060 Vulkan` `Q1_0` trades `-10.58%` `pp512` for `+145.54%` `tg64`; `RDNA2` tuned-flag `Cascade-3` server preset trades `+8.095%` `ttft_ms` (`p_holm=0.014648`, `REGRESSION`) for `+4.015%` `effective_tps` (`p_holm=0.001953`, `WIN`); `OECP` `LFM3` drift at `ctx >= 2048` is backend-independent (`dmem == dfile` on CUDA and AVX-512 CPU); `M1 8GB` `Qwen3.5-4B` `tg64` (`0.9907x`), `M1 Pro` `Inkling-2` `pp512` (`0.9931x`), and `RDNA2` `Inkling-2` (`0.9930x`/`0.9955x`) sit under `1%` vs `v0.10.3`; `EPYC Zen 4` `Bonsai-27B` `tg32` (`N=6` block-mean primary `p_holm=0.875` vs `v0.10.3`, `1.0` vs `stock`; secondary `N=12` `0.170898`/`0.444336`, raw wins `1/12` and `3/12`) is `UNDERPOWERED`; `Dory 2.0` `k=2` `last_loop` is GGUF-metadata-only in `v1 RC`.

---

<details>
<summary>Archived v0.8.0 vs v0.7.0 Release Scorecard (08f1c76)</summary>

## `v0.8.0` (`08f1c76`) vs `v0.7.0` (`01875f0`) Uncontended Release Scorecard

### 1. Apple M1 Pro Linux (`15 GiB`, Mesa Honeykrisp: Stock Mesa vs `v0.7.0` vs `v0.8.0` Scalar vs `v0.8.0` + `0x6f`)

Correctness: `1,360 / 1,360` `MUL_MAT_ID` PASS (`08f1c76` + `0x6f`).

| Model | Size | Metric | Stock Mesa (`DISABLE_AGX`) | `v0.7.0` Scalar | `v0.8.0` Scalar (Stock Mesa) | `v0.8.0` + `0x6f` Coopmat | Headline Gain |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3-4B-Instruct Q4_K_M`** | 2.32 GiB | `pp512` | 161.12 | 161.33 | **217.26** | **390.37** | **2.42x** `0x6f` / **+34.8%** stock Mesa |
| **`Qwen3-4B-Instruct Q4_K_M`** | 2.32 GiB | `tg64` | 26.18 | 29.58 | **30.59** | **31.00** | **+18.4%** vs Stock Mesa |
| **`MiniCPM5-15B-A2.5B IQ4_XS`** | 8.03 GiB | `pp512` | 191.46 | 190.13 | **205.21** | **414.81** | **2.17x** `0x6f` / **+7.9%** scalar |
| **`MiniCPM5-15B-A2.5B IQ4_XS`** | 8.03 GiB | `tg64` | 30.03 | 30.35 | **31.61** | **32.67** | **+8.8%** vs Stock Mesa |
| **`LFM2.5-24B-A2B Q3_K_XL`** | 10.19 GiB | `pp512` | 164.48 | 165.43 | **180.40** | **347.94** | **2.12x** `0x6f` / **+9.7%** scalar |
| **`LFM2.5-24B-A2B Q3_K_XL`** | 10.19 GiB | `tg64` | 27.18 | 31.82 | **32.62** | **32.42** | **+20.0%** vs Stock Mesa |
| **`Qwen4-35B-A3B IQ2_XXS-192E`** | 10.26 GiB | `pp512` | 113.82 | 114.01 | **128.73** | **231.49** | **2.03x** `0x6f` / **+13.1%** scalar |
| **`Qwen4-35B-A3B IQ2_XXS-192E`** | 10.26 GiB | `tg64` | 14.15 | 19.32 | **19.58** | **20.15** | **+42.4%** vs Stock Mesa |
| **`Bonsai-27B Q1_0`** | 3.53 GiB | `pp512` | 46.69 | 46.78 | 46.16 | **61.99** | **+32.8%** `0x6f` |
| **`Bonsai-27B Q1_0`** | 3.53 GiB | `tg64` | 15.75 | 15.85 | **16.42** | **16.77** | **+6.5%** vs Stock Mesa |

### 2. Steam Deck (`14 GiB`, AMD RDNA2 `RADV`, `v0.7.0` -> `v0.8.0`: `10/10` Cells Positive)

Correctness: `1,372 / 1,372` `MUL_MAT_ID` PASS (`08f1c76`).

| Model | Size | `v0.7.0` `pp512` | `v0.8.0` `pp512` | `pp512` Delta | `v0.7.0` `tg64` | `v0.8.0` `tg64` | `tg64` Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-35B-A3B IQ2_XXS-192E`** | 10.26 GiB | 157.53 | **190.82** | **+21.1%** | 21.28 | **23.52** | **+10.5%** |
| **`MiniCPM5-15B-A2.5B IQ4_XS`** | 8.03 GiB | 287.39 | **291.14** | +1.3% | 33.40 | **35.57** | **+6.5%** |
| **`Gemma4-E4B-it Q4_K_M`** | 4.62 GiB | 405.58 | **415.67** | +2.5% | 21.82 | **23.46** | **+7.5%** |
| **`Qwen3.5-4B Q4_K_M`** | 2.54 GiB | 257.58 | **265.34** | +3.0% | 22.84 | **24.32** | **+6.5%** |
| **`Qwen3.5-9B Q4_K_M`** | 5.28 GiB | 144.06 | **144.90** | +0.6% | 13.75 | **14.47** | **+5.2%** |

### 3. Apple M4 Metal (`Apple9`: 24 GB M4 MacBook Air & Cooled 16 GB M4 Mac Mini)

Correctness: **`9,786 / 9,786`** (`MUL_MAT` `2,843` + `MUL_MAT_ID` `1,274` + `FLASH_ATTN_EXT` `5,669`) PASS on BOTH machines.

| Machine & Workload | `v0.7.0` (`01875f0`) | `v0.8.0` (`08f1c76`) | Delta / Gain |
| :--- | ---: | ---: | :--- |
| **M4 Air 24G:** `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` (`q8_0` KV) `pp512` / `tg64` | 224.00 / 21.73 t/s | **250.50 / 22.36 t/s** | **+11.8%** `pp512` / +2.9% `tg64` |
| **M4 Air 24G:** `kg2-2547-Q4_K_M` (`f16` KV) `pp512` / `tg64` | 447.72 / 45.15 t/s | **489.17 / 54.12 t/s** | **+9.3%** `pp512` / **+19.9%** `tg64` |
| **M4 Mac Mini 16G:** `LFM2.5-8B-A1B Q4_K_M` (`q4_0` KV @ `d=2048`) `tg64` | 77.19 t/s | **79.30 t/s** | **+2.7%** (matches `f16` `79.35 t/s` at 1/4 KV RAM) |
| **M4 Mac Mini 16G:** `Bonsai-27B Q1_0` (`26.9B`) `pp512` / `tg64` | 68.89 / 20.17 t/s | **68.95 / 20.30 t/s** | +0.6% `tg64` (1-bit 27B at 20.3 t/s) |
| **M4 Mac Mini 16G:** `MUL_MAT` `Q3_K` `4096x1x14336` (PR #108) | 510.25 us (230.2 GF) | **305.33 us (384.6 GF)** | **+67.1%** |
| **M4 Mac Mini 16G:** `FLASH_ATTN_EXT` `q4_0` `kv=2048 nb=4` (PR #114) | 301.94 us (444.5 GF) | **170.35 us (787.9 GF)** | **+77.3%** |
| **M4 Mac Mini 16G:** `FLASH_ATTN_EXT` `q4_0` `kv=4096 nb=4` (PR #114) | 484.74 us (553.8 GF) | **317.06 us (846.6 GF)** | **+52.9%** |
| **M4 Mac Mini 16G:** `FLASH_ATTN_EXT` `q8_0` `kv=4096 nb=4` (PR #114) | 430.47 us (623.6 GF) | **331.49 us (809.8 GF)** | **+29.9%** |

### 4. NVIDIA Jetson Orin Nano Super (`8 GB`, Linux CUDA `sm_87`, 8 SMs)

Correctness: `2,936 / 2,936` `MUL_MAT` PASS (`08f1c76`, including `12/12` `m=45` odd-M tests) + PR #119 `4,148/4,148` executed ops (`65,536/65,536` FP8 & `256/256` NVFP4 bit-exact) + `nvcc 12.6.68` `0` warnings across `sm_75;80;87;89`. *(Note: build with `-DGGML_CUDA_NO_VMM=ON` on 8 GB Jetson UMA to avoid `cuMemCreate` VMM over-reservation on large `MUL_MAT_ID` sweeps.)*

| Kernel (`CUDA0`, `sm_87` ABBA, PR #119) | Headline Speedup | Worst-vs-Best Pair Floor |
| :--- | ---: | ---: |
| `F8_E4M3` `N=1` | **+266.6%** | +263.3% |
| `Q5_1` `N=8` | **+70.2%** | +68.0% |
| `Q4_0` `N=8` | **+67.2%** | +66.7% |
| `Q4_1` `N=8` | **+64.5%** | +60.4% |
| `IQ4_XS` `N=5` | **+45.3%** | +42.5% |
| `Q5_0` `N=8` | **+41.4%** | +38.0% |
| `MXFP4` `N=1` | **+29.9%** | +29.9% |
| `NVFP4` `N=512` | **+19.4%** | +19.2% |
| `Q4_K` `N=2` / `N=3` | **+14.0% / +12.0%** | +12.6% / +10.1% |

### 5. Intel UHD Gen9 (`Dell XPS 17`, Linux Vulkan `ANV`, `i915` Hangcheck Fix)

Correctness: `1,372 / 1,372` `MUL_MAT_ID` PASS (`08f1c76`, `Vulkan0` Intel UHD CML GT2).

| Model | Size | `v0.7.0` `pp512` / `tg64` | `v0.8.0` `pp512` / `tg64` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`LFM2.5-1.2B Q8_0`** | 1.16 GiB | 107.52 / 7.08 t/s | **105.92 / 8.01 t/s** | **`+13.1%` `tg64`** (PR #98) |
| **`Gemma4-E4B-it Q4_K_M`** | 4.62 GiB | 43.11 / 3.93 t/s | **43.46 / 3.71 t/s** | Completes cleanly in 11.8 s |
| **`Qwen3.5-4B Q4_K_M`** | 2.80 GiB | 29.41 / 3.56 t/s | **28.34 / 3.54 t/s** | `0:0` GRF spills |
| **`Bonsai-27B Q1_0`** | 3.53 GiB | *25.29 (i915 20s kill!)* / 2.86 t/s | **5.66 / 2.92 t/s** | **PR #116 fixed silent 20s `ErrorDeviceLost` hang**; full 27.6 TFLOPs at 281-288 GFLOP/s |

</details>

---

## Measured Fleet Receipts (2026-12-20, `main` @ `1efa11b` with `MO-05` `#187`)

Symmetric ABBA, `-ngl 99 -fa 1`, 64K ctx, `--reps` paired; greedy output bit-exact with `MO-05` enabled vs disabled on both models (`EXACT_MATCH`). `MOE_REDUCE` logs `0` dispatches on these `tg64` runs because the mat-vec path (`n_tokens <= 8`, `max_tpe=2` on RDNA2) fuses on `MUL_MAT_ID_MUL` first; `MOE_REDUCE` is the batched/prefill complement (`pp512`, `tpe > 2`, BF16 or scaled experts).

| Hardware | Model | Quant | Metric | `MO-05` off (stock) | `MO-05` on | Delta |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **Steam Deck** (16 GB, Arch `RADV`) | `Cascade-3-30B-A3B` | `XS-IQ4NL/IQ2XS` | `pp512` | 168.91 | 169.05 | flat (noise) |
| **Steam Deck** (16 GB, Arch `RADV`) | `Cascade-3-30B-A3B` | `XS-IQ4NL/IQ2XS` | `tg64` | 25.87 | 25.84 | flat (noise) |
| **Steam Deck** (16 GB, Arch `RADV`) | `MiniCPM5-15B-A2.5B` | `IQ4_XS` | `pp512` | 295.55 | 295.58 | flat (noise) |
| **Steam Deck** (16 GB, Arch `RADV`) | `MiniCPM5-15B-A2.5B` | `IQ4_XS` | `tg64` | 35.92 | 35.69 | flat (noise) |
| **Apple M1 Pro** (16 GB, Asahi Linux, Honeykrisp `0x6f`) | `Cascade-3-30B-A3B` | `XS-IQ4NL/IQ2XS` | `tg64` | ~26-28 | ~26-28 | production target; no net gain |
| **Apple M1 Pro** (16 GB, Asahi Linux, Honeykrisp `0x6f`) | `Inkling-2-Mini` + `DSpark` / `Pi LoRA` | - | `tg64` | - | - | `Pi` adapter: no speed benefit; `DSpark`: slightly faster editing, slower coding (no numbers) |
| **Apple M4 Air** (24 GB, Metal) | `Qwen4-35B-A3B` | `IQ3_XXS` | `JSON_EXTRACT` / `FRESH_CODE` / `EDIT_REFACTOR` | `draft-mtp n=2 q8_0 KV`: 45.22 / 39.91 / 36.59 | **`draft-dflash2 n=3 q4_0 KV`: 46.66 / 40.88 / 36.60** (locked) | `n=7` worse: 43.94 / 34.72 / 32.20 |

Conclusion: `MO-05` is correctness-neutral and performance-neutral on decode (where it does not fire); its value is on batched MoE prefill, which still needs a `pp512` `SANDRUNES_PROF` receipt showing non-zero `MOE_REDUCE` dispatches.

---

## Measured Fleet Receipts (2026-12-21, Waves 0-6 + Structured Workflows + CUDA `#35144`)

Every row below comes from live hardware runs on `main` (PRs `#263`, `#266`, `#270`, `#271`, `#272`, `#274`), including exact symmetric ABBA pairs where applicable.

| Hardware | Workload / Multiplier | Baseline | SandRunes Measured | Delta / Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Apple M4 Air** (24 GB, Metal, `LLGuidance`) | `Qwen4-35B-A3B IQ3_XXS` + `DFlash-2` (`n_max=3` vs `n_max=6/8/12`) | `n_max=12`: 18.90 / 21.30 t/s | **`n_max=3`: 34.34 t/s JSON / 38.94 t/s fresh code** | **`78.7%`** of `49.50 t/s` DRAM roof (`acc=163/273`); larger `n_max` activates extra MoE experts |
| **Apple M4 Air** (24 GB, Metal) | `KV-01` cross-slot radix `seq_cp` (`SANDRUNES_RADIX_PREFIX=1`) | Cold prefill: 147.6 ms / 141.6 ms | **Warm `seq_cp`: 7.2 ms / 7.2 ms** | **`20.4x` / `19.6x`** prompt latency speedup across slots |
| **Apple M4 Air** (24 GB, Metal) | `KV-11` target `lm_head` shortlist (`SANDRUNES_TARGET_VOCAB_LIMIT`) | Full 151k/262k vocab | **+12.7% / +11.9% / +8.0% / +5.5%** decode | Zero-copy `ggml_view_2d` + `-INFINITY` tail pad |
| **Apple M1 Pro** (16 GB, Asahi Linux, `0x6f`) | `Cascade-3-30B-A3B` (`-ub 512` prefill tuning) | `-ub 128` | **`+33.1%` prefill** (`180.9 pp / 24.05 tg` live prod) | `0` spills; uncontended & prod-verified |
| **Apple M1 Mac mini** (8 GB, macOS, Metal + `LLGuidance`) | `Qwen3.5-4B Q4_K_M` (`-np 2`, 16K, `KV-01` + `KV-08`) | Idle node | **`35.9 pp / 18.94 tg`** live server | Verified with `SANDRUNES_RADIX_PREFIX=1` + `SANDRUNES_PREFIX_SNAPSHOTS=1` |
| **Steam Deck** (16 GB, AMD RDNA2 `RADV`) | `Cascade-3-30B-A3B` (`IQ2_XS` Part A `f16` vs Part B `sdot4` ABBA) | Part A `f16`: **25.64 +- 0.80 t/s** | Part B `sdot4`: 22.34 +- 0.58 t/s | **Falsified (`-12.9%`)**; `17/17` tests PASS, kept Part A `f16` default |
| **NVIDIA RTX 2060 Max-Q** (6 GB, CUDA `sm_75`) | `CUDA #35144` `Q3_K -> Q8_0` MMQ MMA (`m=4096, n=512, k=14336`) | - | **`16.79 TFLOPS`** (`3,582.31 us/run`) | **`67/67` `MUL_MAT` + `19/19` `MUL_MAT_ID` PASS** on `CUDA0` |

## Earlier Mid-December 2026 Multi-Driver Matrix (`e3b5c8f` Reference)

| Machine (RAM / Driver) | Real-World Model | Size | KV / Depth | Prompt (`pp512`) | Generation (`tg64`) | Notes |
| :--- | :--- | ---: | :---: | ---: | ---: | :--- |
| **Apple M4 MBA** (24 GB, macOS, Metal) | `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` | 34.74 GiB* | `f16` / `d=0` | **185.06 t/s** | **14.98 t/s** | Metal leads `d=0` (MVK `84.74 / 12.10 t/s`) |
| **Apple M4 MBA** (24 GB, macOS, **MoltenVK**) | `Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` | 34.74 GiB* | `iq4_nl` / `d=4096` | **98.50 t/s** | **13.56 t/s** | **2.03x `pp512`, +35.0% `tg64`** vs Metal @ `iq4_nl d=4096` (`48.60 / 10.04 t/s`) |
| **Apple M1 Pro** (16 GB, Asahi Linux, `0x6f`) | `Qwopus3.5-4B-Coder-MTP Q4_K_M` | 2.58 GiB | `f16` / `d=0` | **334.52 t/s** | **26.97 t/s** | **2.19x `pp512`** vs stock Mesa (`153.05 t/s`) |
| **Apple M1 Pro** (16 GB, Asahi Linux, `0x6f`) | `LFM3-1.7B Q4_K_M` | 1.02 GiB | `f16` / `d=0` | **957.39 t/s** | **58.61 t/s** | **2.29x `pp512`** vs stock Mesa (`417.42 t/s`) |
| **Steam Deck** (16 GB, Arch/SteamOS `RADV`) | **`Qwen4-35B-A3B IQ2_XXS-192E`** | **10.27 GiB** | `f16` / `d=0` | **157.68 t/s** | **21.31 t/s** | **35B MoE 100% on GPU in 16 GB RAM** |
| **Steam Deck** (16 GB, Arch/SteamOS `RADV`) | `MiniCPM5-15B-A2.5B IQ4_XS` | 8.03 GiB | `f16` / `d=0` | **286.27 t/s** | **33.77 t/s** | Fast daily-driver MoE on handheld |
| **Apple M1 Mini** (8 GB, macOS, MTL / MVK / KK) | `Qwen3.5-4B Q4_K_M` | 2.55 GiB | `f16` / `d=0` | **212.72** / 142.97 / 118.24 t/s | **19.19** / 12.65 / 15.96 t/s | KK beats MVK by **+26.2% `tg64`** |
| **Intel UHD Gen9** (Dell XPS 17, Mesa `ANV`) | `LFM3-1.7B Q4_K_M` | 1.02 GiB | `f16` / `d=0` | **37.45 t/s** | **10.79 t/s** | `0:0` GRF spills (non-DP4A iGPU) |
| **NVIDIA RTX 2060 Max-Q** (Dell XPS 17, 6 GB) | `Q5_K` `n=512` `cm1` / `n=1` decode* | kernel* | N/A | **11.38 TFLOPS** | **243.92 GB/s** | `v0.7.0` receipt (`98.7%` DRAM roof, `0` spills) |

*\*Notes: `Qwen4-35B-A3B-GSQ-RCO` is a two-shard GSQ-RCO build (distinct from the standalone `unsloth/Qwen4-35B-A3B-GGUF` catalog weights) where shard 2 (`20.27 GiB`) holds CPU-mmap Engram tables while active weights stay in 24 GB UMA. Intel UHD Gen9 and NVIDIA RTX 2060 Max-Q are dual GPUs in the same Dell XPS 17; the RTX 2060 Max-Q row cites verified `v0.7.0` kernel receipts because the GPU was otherwise allocated during the `e3b5c8f` sweep.*

---

## Running `Qwen4-35B-A3B` on 16 GB Hardware

Most people assume a 35B parameter model requires 24 GB or 32 GB of RAM. Because `Qwen4-35B-A3B` activates only 3B parameters per token, the 192-expert `IQ2_XXS` quant (`Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF`, two shards, **10.27 GiB total**) fits **100% on GPU** inside a standard 16 GB machine with headroom for 4K+ context.

### Live Steam Deck 16 GB Proof (`e3b5c8f`, Mesa `RADV`, `-ngl 99 -fa 1 -lm dio`)

| Config | KV Cache | Depth | `pp512` (t/s) | `tg64` (t/s) | Live Generation Smoke (Official Qwen4 Sampling) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| Short prompt | `f16` | `0` | **157.68 +/- 0.76** | **21.31 +/- 0.27** | PASS (`20.6 t/s`, clean Python `is_prime(n)`) |
| 4K context | `iq4_nl` | `4096` | **124.23 +/- 1.53** | **18.78 +/- 0.14** | 4K-context quantized KV stays above 18.7 t/s |

### Exact Command (With Official Qwen4 Thinking Sampling)

```bash
# Download both shards (10.27 GiB total) from Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF
sandrune serve ~/models/Qwen4-35B-A3B-12GB-IQ2XXS-192E-00001-of-00002.gguf \
  --ctx 8192 --kv-type iq4_nl --sampling auto

# Or run llama-cli directly with official Qwen4 Thinking parameters (explicit --min-p 0):
./build-sandrune/bin/llama-cli \
  -m ~/models/Qwen4-35B-A3B-12GB-IQ2XXS-192E-00001-of-00002.gguf \
  -ngl 99 -fa 1 -c 8192 -ctk iq4_nl -ctv iq4_nl \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 --reasoning on
```

---

## Apple M4 MacBook Air (24 GB): Metal vs MoltenVK vs KosmicKrisp

**Hardware:** Apple M4 (24 GB LPDDR5X, 120 GB/s), macOS 26.7.3, Vulkan SDK `1.4.363.1`, MoltenVK `1.4.2`, KosmicKrisp `26.2.99`, commit `e3b5c8f`, `-ngl 99 -fa 1 -r 3`.

At depth 0 (`f16` KV), native Metal leads prompt processing (with high run-to-run thermal/paging variance on the 35 GiB split-shard GSQ-RCO model; MoltenVK is `0.46x` Metal at `d=0`). **At 4K context with `iq4_nl` quantized KV, SandRunes MoltenVK beats native Metal by 1.99x to 2.03x on prefill and +35.0% to +48.4% on decode.**

| Model (`Qwen4-35B-A3B-GSQ-RCO`) | KV / Depth | Backend | `pp512` (t/s) | `tg64` (t/s) | vs Metal (same KV / depth) |
| :--- | :---: | :--- | ---: | ---: | :--- |
| **`IQ3_XXS`** (34.74 GiB*) | `f16` / `d=0` | Metal | **185.06 +/- 89.56** | **14.98 +/- 3.88** | baseline |
| **`IQ3_XXS`** (34.74 GiB*) | `f16` / `d=0` | MoltenVK | 84.74 +/- 26.59 | 12.10 +/- 0.24 | 0.46x pp / 0.81x tg |
| **`IQ3_XXS`** (34.74 GiB*) | `f16` / `d=0` | KosmicKrisp | 100.13 +/- 15.68 | 10.59 +/- 0.96 | 0.54x pp / 0.71x tg |
| **`IQ3_XXS`** (34.74 GiB*) | `iq4_nl` / `d=4096` | Metal | 48.60 +/- 0.23 | 10.04 +/- 0.21 | baseline |
| **`IQ3_XXS`** (34.74 GiB*) | `iq4_nl` / `d=4096` | **MoltenVK** | **98.50 +/- 7.62** | **13.56 +/- 1.07** | **2.03x pp / +35.0% tg** |
| **`IQ3_XXS`** (34.74 GiB*) | `iq4_nl` / `d=4096` | KosmicKrisp | 5.88 +/- 0.22 | 6.66 +/- 0.16 | quantized FA bottleneck |
| **`Q3_K`** (35.74 GiB*) | `f16` / `d=0` | Metal | **168.29 +/- 65.27** | 11.82 +/- 2.00 | baseline |
| **`Q3_K`** (35.74 GiB*) | `f16` / `d=0` | MoltenVK | 76.80 +/- 3.85 | 11.47 +/- 0.64 | 0.46x pp / 0.97x tg |
| **`Q3_K`** (35.74 GiB*) | `f16` / `d=0` | KosmicKrisp | 91.83 +/- 14.28 | **12.01 +/- 1.35** | 0.55x pp / **+1.6% tg** |
| **`Q3_K`** (35.74 GiB*) | `iq4_nl` / `d=4096` | Metal | 39.46 +/- 2.25 | 7.99 +/- 0.20 | baseline |
| **`Q3_K`** (35.74 GiB*) | `iq4_nl` / `d=4096` | **MoltenVK** | **78.62 +/- 11.81** | **11.86 +/- 0.89** | **1.99x pp / +48.4% tg** |
| **`Q3_K`** (35.74 GiB*) | `iq4_nl` / `d=4096` | KosmicKrisp | 5.55 +/- 0.05 | 8.36 +/- 0.87 | quantized FA bottleneck |

*Honest note on KosmicKrisp `iq4_nl` `d=4096`: KosmicKrisp drops to ~5.6-5.9 t/s `pp512` on quantized FlashAttention; a planned Vulkan `dequant_transpose` pre-pass for `Q4_0`/`IQ4_NL`/`SPH2_KV`/`SPH3_KV` targets this exact class of quantized-KV prefill stall.*

---

## Steam Deck (16 GB): Arch Linux (`RADV`) vs Bare-Metal UEFI

**Hardware:** Valve Steam Deck (AMD Van Gogh APU: Zen 2 4C/8T AVX2+FMA, RDNA2 8-CU `1002:163f`, 16 GiB LPDDR5 at 88.0 GB/s).

### 1. Arch / SteamOS Linux (`RADV` Vulkan, `int dot: 1`, `fp16: dot2`, `e3b5c8f`)

| Model | Quant | Size | KV / Depth | `pp512` (t/s) | `tg64` (t/s) | Sampling Smoke |
| :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| **`Qwen4-35B-A3B`** | `IQ2_XXS-192E` | 10.27 GiB | `f16` / `d=0` | **157.68 +/- 0.76** | **21.31 +/- 0.27** | PASS (`20.6 t/s`) |
| **`Qwen4-35B-A3B`** | `IQ2_XXS-192E` | 10.27 GiB | `iq4_nl` / `d=4096` | **124.23 +/- 1.53** | **18.78 +/- 0.14** | PASS |
| **`MiniCPM5-15B-A2.5B`** | `IQ4_XS` | 8.03 GiB | `f16` / `d=0` | **286.27 +/- 1.65** | **33.77 +/- 0.56** | PASS |
| **`Gemma4-E4B-it`** | `Q4_K_M` | 4.64 GiB | `f16` / `d=0` | **413.26 +/- 0.34** | **21.80 +/- 0.14** | PASS (`20.5 t/s`) |
| **`Qwen3.5-9B`** | `Q4_K_M` | 5.29 GiB | `f16` / `d=0` | **143.31 +/- 0.10** | **13.74 +/- 0.02** | PASS (`13.3 t/s`) |
| **`Qwen3.5-4B`** | `Q4_K_M` | 2.55 GiB | `f16` / `d=0` | **256.26 +/- 0.22** | **22.81 +/- 0.09** | PASS |

### 2. Arch Linux (`RADV`) vs OS-Less Bare-Metal UEFI (`--target steamdeck`)

| Dimension | Arch / SteamOS Linux (`RADV`) | Bare-Metal UEFI (`BOOTX64.EFI`) |
| :--- | :--- | :--- |
| **Compute backend today** | **Full RDNA2 GPU** (`RADV` Vulkan 1.4, `int dot`, `fp16: dot2`) | **Zen 2 4C/8T AVX2+FMA SMP CPU** (`0.000e+00` NMSE across 1 vs 4 cores) |
| **RDNA2 GPU bring-up status** | Production (91.1%-93.7% of 88.0 GB/s spec; 95.4%-99.5% empirical roof) | **Phase 4 shipped (PR #69, `8b79a70`):** ACPI MCFG / PCIe ECAM, BAR5 UC MMIO, 2048 B `v10_compute_mqd`, PM4 Type-3 compute packets, and pre-assembled/validated `gfx1033` Wave32 compute smoke kernels (not yet executed on GPU). **Pending:** signed AMD PSP -> RLC -> MEC microcode bring-up and live hardware EOP fence round-trip. |
| **Memory overhead** | Linux kernel + Mesa GEM + Wayland (~1.5-2.5 GiB OS overhead) | **Zero OS overhead** (all 16 GiB minus UEFI runtime regions stays in RAM; zero disk writes after `ExitBootServices`) |
| **Supported models** | Full GGUF ecosystem (`Qwen4`, `MiniCPM5`, `Gemma4`, `Qwen3.5`, `Bonsai`, `LFM3`) | Llama-arch `F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` GGUFs on USB FAT32 ESP |
| **When to use it** | **Every daily-driver workload today** (`157-413 t/s` prefill, `13.7-33.8 t/s` decode) | Offline zero-OS appliance research, UEFI bring-up, and freestanding CPU kernel verification ([guide](baremetal/docs/STEAMDECK-BAREMETAL.md)) |

*Honest scope: Bare-Metal mode never fakes `gpu_ready = 1`. Until a verified AMD PSP/RLC/MEC microcode bundle brings up MEC hardware and passes a live hardware EOP fence round-trip on physical Van Gogh silicon, bare-metal Steam Deck boots log `reason=rdna2_pm4_staged_psp_bringup_pending` and execute cleanly on Zen 2 AVX2+FMA SMP.*

---

## Apple M1 Pro (16 GB, Asahi / Omarchy Linux)

**Hardware:** Apple MacBook Pro 14" M1 Pro (`G13S C0`, 15.3 GiB UMA, 200 GB/s LPDDR5, 16 KiB pages), stock `Mesa 26.3.1` vs isolated `Mesa 27.0-dev` (`HK_ENABLE_COOPMAT=1` AGX `0x6f` matrix cores).

### Fresh `e3b5c8f` Matrix (`-ngl 99 -fa 1 -lm dio -p 512 -n 64 -r 3`)

| Model | Quant | Size | Stock Mesa (`pp512` / `tg64`) | `0x6f` `--coopmat` (`pp512` / `tg64`) | `pp512` Speedup |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`LFM3-1.7B`** | `Q4_K_M` | 1.02 GiB | 417.42 / **60.76 t/s** | **957.39** / 58.61 t/s | **2.29x** |
| **`Qwopus3.5-4B-Coder-MTP`** | `Q4_K_M` | 2.58 GiB | 153.05 / 26.57 t/s | **334.52** / **26.97 t/s** | **2.19x** (`+21.5%` vs `v0.7.0` `275.31 t/s`) |

### Verified `v0.7.0` Large-Model Receipts on the Same M1 Pro (`-ngl 99 -fa 1 -r 3`)

*(Kept from `v0.7.0`; host RAM was partially allocated during the `e3b5c8f` sweep, leaving ~5 GiB free GPU GEM.)*

| Model | Quant | Size | Stock Mesa (`pp512` / `tg64`) | `0x6f` `--coopmat` (`pp512` / `tg64`) | Notes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`MiniCPM5-15B-A2.5B`** | `Q4_K_M` | 8.49 GiB | 155.54 / 34.05 t/s | **205.60** / **35.20 t/s** | **1.32x** `pp512` |
| **`Bonsai-27B`** | `Q1_0` | 3.53 GiB | **50.52** / 15.53 t/s | 49.78 / **15.83 t/s** | **2.58x** `tg64` on stock Mesa vs upstream `6.03 t/s` (`2.63x` on `0x6f`) |
| **`Qwen3-4B-Instruct-2507`** | `Q4_K_M` | 2.32 GiB | 121.00 / 28.20 t/s | **321.07** / **29.23 t/s** | **2.65x** `pp512` |

---

## Apple M1 Mac Mini (8 GB, macOS)

**Hardware:** Apple M1 (8 GB LPDDR4X, 68.25 GB/s), macOS, commit `e3b5c8f`, `-ngl 99 -fa 1 -p 512 -n 64 -r 3`.

| Model | Quant | Size | Metal (`pp512` / `tg64`) | MoltenVK (`pp512` / `tg64`) | KosmicKrisp (`pp512` / `tg64`) | Notes |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3.5-4B`** | `Q4_K_M` | 2.55 GiB | **212.72** / **19.19 t/s** | 142.97 / 12.65 t/s | 118.24 / **15.96 t/s** | KK beats MVK by **+26.2% `tg64`** |
| **`Gemma4-E4B-it`** | `Q4_K_M` | 4.64 GiB | **342.12** / **18.14 t/s** | 221.33 / 11.73 t/s | *OOM (`ErrorDeviceLost`)* | Exceeds KosmicKrisp `4.1 GiB` cap on 8 GB macOS |
| **`Bonsai-27B`** | `Q1_0` | 3.53 GiB | **36.00** / **9.41 t/s** | **34.55** / 7.25 t/s | N/A | MVK reaches **96.0%** of Metal `pp512` |

All three models passed their official manufacturer sampling smoke tests (`Qwen3.5-4B` coding, `Gemma4-E4B-it`, and `Bonsai-27B`).

---

## Intel UHD Graphics Gen9 (Dell XPS 17, Mesa `ANV` Non-DP4A)

**Hardware:** Intel Comet Lake GT2 UHD Graphics (integrated, Mesa `ANV`, no integer dot product, 128-GRF register file), commit `e3b5c8f`, `-ngl 99 -fa 1 -lm dio -p 512 -n 64 -r 3`.

| Model | Quant | Size | `pp512` (t/s) | `tg64` (t/s) | Notes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`LFM3-1.7B`** | `Q4_K_M` | 1.02 GiB | **37.45 +/- 1.18** | **10.79 +/- 0.03** | Best responsive edge pick on Intel iGPU |
| **`Gemma4-E4B-it`** | `Q4_K_M` | 4.64 GiB | **25.41 +/- 0.06** | **4.09 +/- 0.04** | `0:0` GRF spills |
| **`Qwen3.5-4B`** | `Q4_K_M` | 2.55 GiB | **25.50 +/- 0.03** | **4.06 +/- 0.02** | `0:0` GRF spills |
| **`Bonsai-27B`** | `Q1_0` | 3.53 GiB | *25.49 (i915 20s kill; fixed to 5.66 full-exec in v0.8.0)* | **3.58 +/- 0.00** | Pre-PR #116 hit i915 20s hangcheck (`ErrorDeviceLost`); fixed in `v0.8.0` |

---

## NVIDIA RTX 2060 Max-Q (Dell XPS 17, 6 GB, Turing `DP4A` + `KHR_coopmat`)

Verified `v0.7.0` hardware receipts on Dell XPS 17 `Vulkan1` (`247.12 GB/s` empirical DRAM roof; fresh `e3b5c8f` end-to-end model runs deferred while the GPU was otherwise allocated):

| Workload (`4096xNx14336`) | Stock Vulkan | SandRunes | Gain / Roof |
| :--- | ---: | ---: | :--- |
| **`Q5_K` `cm1` prefill (`n=512`)** | 6.53 TFLOPS | **11.38 TFLOPS** | **+74.3%**, `0` spills |
| **`Q6_K` `cm1` prefill (`n=512`)** | 5.63 TFLOPS | **9.25 TFLOPS** | **+64.4%**, `0` spills |
| **`Q5_K` `n=1` decode** | 226.97 GB/s | **243.92 GB/s** | **98.7%** empirical DRAM roof |
| **`Q1_0` 1-bit `n=1` decode** | 190.10 us | **48.22 us** (`2.44 TF`) | **3.94x** |
| **Fused `SWIGLU_Q5_K` / MoE `MUL_MAT_ID` / Partial GQA FA** | Unfused / stock | **+17.6%** / up to **+95.6%** / **1.49x-3.24x** | `116/116` fusion + `183/183` GQA PASS |

---

## Official Manufacturer Sampling Parameters (Mid-December 2026)

Every parameter below is verified directly from the upstream Hugging Face model card or `generation_config.json` and wired automatically into `sandrune serve --sampling auto` and `tools/sandrune/model_recommender.py`.

> **Important (`--min-p 0`):** `llama.cpp` defaults to `--min-p 0.05` if omitted. Always pass `--min-p 0` explicitly (or use `sandrune serve --sampling auto`) for families whose manufacturer spec requires `min_p = 0`. `sandrune serve --sampling instruct` also emits `--reasoning off` so thinking-capable templates disable reasoning cleanly.

| Model Family | Mode | Temp | Top-P | Top-K | Min-P | Presence Penalty | Repeat Penalty | Official Source |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen4** | `thinking` | `1` | `0.95` | `20` | `0` | `0` | `1` | unsloth/Qwen4-35B-A3B-GGUF README (Qwen official) |
| **Qwen4** | `instruct` | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | unsloth/Qwen4-35B-A3B-GGUF README (Qwen official) |
| **Qwen3.5** | `thinking` | `1` | `0.95` | `20` | `0` | `1.5` | `1` | unsloth/Qwen3.5-*-GGUF README (Qwen official) |
| **Qwen3.5** | `coding` | `0.6` | `0.95` | `20` | `0` | `0` | `1` | unsloth/Qwen3.5-*-GGUF README (Qwen official) |
| **Qwen3.5** | `instruct` | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | unsloth/Qwen3.5-*-GGUF README (Qwen official) |
| **Gemma4** | `default` | `1` | `0.95` | `64` | `0` | `0` | `1` | unsloth/gemma-4-*-it-GGUF README (Google official) |
| **MiniCPM5** | `thinking` | `1` | `0.95` | `0` | `0` | `0` | `1` | openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official) |
| **MiniCPM5** | `instruct` | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official) |
| **Bonsai** | `default` | `0.7` | `0.95` | `20` | `0` | `0` | `1` | prism-ml/Bonsai-27B-gguf README (PrismML official) |
| **LFM3** | `default` | `0.1` | `1` | `50` | `0` | `0` | `1.1` | LiquidAI/LFM3-1.7B generation_config.json & README (LiquidAI official) |
| **LFM3** | `thinking` | `1` | `0.95` | `20` | `0` | `0` | `1` | LiquidAI/LFM3-1.7B-GGUF README (LiquidAI official) |
| **Dory 2.0** | `default` | `1` | `0.95` | `0` | `0` | `0` | `1` | nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 README (NVIDIA official) |

Print this exact table from the CLI at any time:

```bash
python3 tools/sandrune/bench_matrix.py sampling-table
```

---

## Late-December 2026 Multi-Hardware Optimization Receipts (PRs #93-#109)

All speedups below were verified by A/B or symmetric ABBA on live physical hardware before merge:

| Target Hardware | PR | Optimization | Real Workload / Kernel | Before -> After | Gain |
| :--- | :---: | :--- | :--- | :---: | ---: |
| **Apple M1 Metal** (`MTL0`) | `#99` | Evolve MSL `simdgroup_matrix` 8x8 (`f32acc`) | `f16` / `f32` `2048x512x2048` matmul | `33.7` -> `1,423.9` / `1,477.8 GFLOPS` | **42.3x / 43.8x** |
| **Apple M1 Metal** (`MTL0`) | `#103` | Cooperative 4-bit FP32 threadgroup LUT (`Q1_0`) | `Bonsai-27B-Q1_0` (`tg64`, `fa=1`) | `9.46 +/- 0.01` -> `11.37 +/- 0.01 t/s` | **+20.2%** |
| **Apple M1 Metal** (`MTL0`) | `#106` | Cooperative 4-bit FP32 threadgroup LUT (`Q2_0`) | `Q2_0` matvec (`m=4096, n=1, k=14336`) | `373.16` -> `320.06 us` (`314.7` -> `366.9 GFLOPS`) | **+16.6%** |
| **Apple M1 Metal** (`MTL0`) | `#108` | `Q3_K` coalescing (`ix=tiisg/8`, `NR0=4`) + 8 KiB TG-LUT staging (`IQ1_S`/`IQ1_M`/`IQ2_S`) | `IQ1_S` / `IQ2_S` / `IQ1_M` / `Q3_K` (`m=4096, n=1, k=14336`) | `499.6->424.3` / `578.6->503.2` / `540.3->472.8` / `564.3->497.6 us` | **+17.8% / +15.0% / +14.3% / +13.4%** |
| **Apple M1 Metal** (`MTL0`) | `#95` | Evolve MSL 128-bit coalesced loads + 64-bit idx | `f16` cold-roof matvec (`61.29 GB/s` roof) | `96.95%` -> `99.66%` roof (`565.1` -> `549.7 us`) | **+2.8%** |
| **Apple M1 Pro** (stock Honeykrisp) | `#97` `#107` | `ROLL_SCALAR_K` + 8-warp `WMITER=1` scalar `64x64`/`128x128` tiles + occupancy selector | `Qwopus3.5-4B` / `LFM3-1.7B` (`pp512`; `pp64` `LFM3` `+28.7%`); 10 quant families | `150.48` -> `203.00 t/s` / `405.18` -> `537.71 t/s` (`+18.3%..+30.7%` kernels) | **+34.9% / +32.7%** |
| **Steam Deck RDNA2** (`RADV`) | `#109` | 4-subgroup LDS sharing for IQ MoE matvec (`mult=4, nr=8`) + RDNA2 `max_tpe=2` | `MiniCPM5-15B-A2.5B IQ4_XS` (`pp64`/`pp32`) & `Qwen4-35B-A3B IQ2_XXS` (`pp128`/`pp64`/`tg64`) | `61.47->145.01` / `58.77->93.36`; `70.85->139.30` / `69.52->104.08` / `21.92->23.02 t/s` | **+135.9% / +96.6% (`+5.0%` `tg64`)** |
| **Steam Deck RDNA2** (`RADV`) | `#94` `#96` `#101` | SwiGLU decode + `m<=8192` lift + GDN LDS prefill + Qwen4 PLE `conv_2d_dw_direct` | `Qwen4-35B-A3B-IQ2XXS` (`pp512`, `d=0`) | `157.68` -> `191.18 +/- 0.55 t/s` | **+21.2% (`pp512`)** |
| **Steam Deck RDNA2** (`RADV`) | `#96` | `GATED_DELTA_NET` LDS chunked prefill (`SG=32/64`) | `Qwen3.5-4B` / `Qwen3.5-9B` (`pp2048`) | `250.80` -> `259.35 t/s` (`+3.41%` / `+2.58%`) | **+3.4% / +2.6%** |
| **Intel UHD Gen9** (`ANV`) | `#98` | `DMMV_WG_SIZE_SUBGROUP` above `m=512` (quantized) | `LFM2.5-1.2B Q8_0` / `LFM3-1.7B Q4_K_M` (`tg64`) | `7.26` -> `8.29 t/s` / `8.83` -> `9.80 t/s` | **+14.2% / +11.0%** |
| **Cross-Platform** | `#93` `#100` `#102` | Upstream `#34985/#34789/#34957/#34973/#34898/#34679/#34678/#34737/#34164/#34911/#34202` | Allocator, misaligned MMID, Snake, Metal FA, MoE cache, shared draft compute buffers | Correctness + VRAM sharing | Verified |

---

## Reproduce Any Benchmark

```bash
# Single model vs stock flags (same SandRunes binary)
python3 tools/sandrune/sandrune bench /path/to/model.gguf --pp 512 --tg 64 --reps 3 --compare-stock

# Full multi-model matrix + live official sampling smoke + JSON receipt
python3 tools/sandrune/bench_matrix.py run \
  --bench-bin ./build-sandrune/bin/llama-bench \
  --cli-bin ./build-sandrune/bin/llama-cli \
  --machine-id my-gpu --machine-label "My Machine" \
  --out-json /tmp/sandrune-bench-receipt.json \
  /path/to/model1.gguf /path/to/model2.gguf

# Render Markdown tables from one or more fleet JSON receipts
python3 tools/sandrune/bench_matrix.py render --include-sampling /tmp/sandrune-bench-receipt.json
```
