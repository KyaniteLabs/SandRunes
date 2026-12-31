# SandRunes SOP

SandRunes is a cross-vendor llama.cpp fork. It targets Apple Silicon (Metal, Honeykrisp Vulkan), AMD RDNA2/RDNA3, NVIDIA CUDA/Vulkan, Intel Xe, and Android ARM64/PowerVR. This SOP binds every change, PR, benchmark, and release.

## 1. Purpose and Scope

- Every change must compound toward quality, speed, memory efficiency, or a new silicon unlock. A change that serves none of these four goals does not land.
- Quality, speed, and memory claims are always measured at iso-condition: iso-quality, iso-bits, or iso-task. A gain that trades away the iso-condition is a different claim and must say so.
- A new silicon unlock means SandRunes runs a backend or instruction path it could not run before. Keep that path behind the same measurement and release gates as everything else.

## 2. Tier S Physics-First Admission Bar

Admission works like a physics review: the claim must be a step change, not a tweak. Roofline means how close a kernel already runs to the hardware's theoretical peak.

- Accept step-change work that meets at least one bar:
  - `>= 1.25x` solved tasks/sec at iso-quality.
  - `>= 25%` VRAM/KV memory cut at iso-quality.
  - A measurable quality jump at iso-bits.
  - A new silicon/architecture unlock.
- Reject `< 5%` micro-tweaks on dense kernels that already run above 90% of hardware roofline. The kernel has no headroom, so the tweak only adds noise and maintenance.
- Before coding, the author pre-checks known falsifications in `docs/sandrune/FALSIFICATIONS.md`. An idea already falsified there stays closed unless the author brings new evidence and says what changed.

## 3. Pre-Merge Measurement Gate (`--mode pr`)

The gate works like an audio ABBA listening test: run baseline A, candidate B, then B again, then A again, so slow drift (thermal, cache, load) pushes A and B equally in both orders.

- Use a paired ABBA design with `n_pairs >= 10` (`MIN_PAIRS_PR = 10`). Releases require `n_pairs >= 12` (`MIN_PAIRS_RELEASE = 12`).
- Why `n_pairs = 6` deadlocks Holm-Bonferroni: the two-sided Wilcoxon signed-rank test with 6 pairs has 2^6 = 64 equally likely sign patterns, so its minimum two-sided p is `2/64 = 0.03125`. Holm-Bonferroni multiplies the smallest p by the family size m, so for `m >= 2`, `p_holm >= 2 x 0.03125 = 0.0625`. Even a perfect sweep cannot pass, so 6 pairs can never clear a multi-family comparison.
- Run the frozen 24-task arena in `docs/sandrune/evals/sandrunes_arena_v1.json` with `--temp 0 --seed 1234`. Each task carries its own `max_tokens` and stop sequences. Do not edit tasks between baseline and candidate.
- Scope every claim with `quality_delta`:

  | `quality_delta` | Claim | Required evidence |
  | --- | --- | --- |
  | `false` | Lossless speed or memory | Greedy output token SHA-256 parity and non-decreasing `solved_count` |
  | `true` | Quality or rescue PR | Token-SHA parity exempt; non-decreasing `solved_count` and non-regression on KLD/top-p metrics when recorded |

- Decompose latency into `load_s`, `compute_s`, and `wall_s`, with `load_s >= 0`, `compute_s > 0`, and `wall_s >= compute_s`. Judge `compute_s` on its own. Do not hide kernel regressions behind cold-load time: a faster `load_s` never excuses a slower `compute_s`.
- Run host confounding checks pre, mid, and post run: load average, competing processes, and thermal/AC state (best-effort). Mark every contaminated pair `host_unconfounded: false` and exclude it from the statistic.

## 4. Unified Scoreboard and State-Machine Rules

One state machine, one of each component. No parallel duplicate stacks.

- Reuse the Wilcoxon engine in `tools/sandrune/stat_bench.py`: exact dynamic-programming distribution up to `m <= 60`, continuity-corrected normal fallback beyond. Do not fork a second engine or crash at `k > 20`.
- Apply within-host stratified Holm-Bonferroni grouped by `(host, baseline_arm)` or an explicit `holm_family`. Never pool raw timings across different hosts; a fast host must not vote for a slow one.
- Reuse `tools/sandrune/ratchet/broker.py`: the 12-field `MeasurementEpoch` cache key identifies a cached build, and `FencingLeaseStore` grants exclusive host locks with monotonic expiry plus a BUILDING lock, so two workers never build the same epoch twice or share a host mid-run.
- Build benchmark arms from real git worktrees that preserve `.git`. Never use `git archive` tar exports; they drop the commit identity the version check reads. Verify the binary `--version` commit and `binary_sha256` before and after every cache hit.
- Use process-group timeouts: `timeout -k 5s --signal=TERM`. A timed-out `llama-*` process must not survive into the next pair and steal cycles.

### 4.1 Mobile / Android ARM64 and External-Device Verification

- **Universal ARM64 Runtime Dispatch:** Android builds default to `GGML_BACKEND_DL=ON` + `GGML_CPU_ALL_VARIANTS=ON` (`build_android.sh --arch auto`), shipping ARMv8.0 through ARMv9.2 (`i8mm`/`sve2`) backend modules inside one APK and native archive so runtime feature probing (`ggml_backend_score`) selects the fastest legal variant without breaking older phones.
- **Fail-Closed Mobile Vulkan Guards:** Mobile Vulkan operators (such as `GATED_DELTA_NET`) must verify subgroup, descriptor, and shared-memory capabilities before advertising device support so constrained drivers (such as PowerVR) fall back cleanly to CPU instead of crashing.
- **Permanent CI Gates:** Android NDK CI verifies `llvm-objdump` `i8mm` opcode generation (`smmla`/`ummla`/`usmmla`) in `libggml-cpu-android_armv8.6_1.so`, APK packaging of the dynamic backend `.so`s, host C++ mobile autotune/sampler tests, and portability contracts; Silicon CI runs `Vulkan0:GATED_DELTA_NET` on Mesa Lavapipe plus native ARM64 CPU `GATED_DELTA_NET` and conditional native `i8mm` verification.
- **External-Device Receipts & Waivers:** When `android_mobile` is touched and no physical Android GPU is attached to the local fleet, record an explicit pre-run waiver (`tag: "android_mobile"`, `reason >= 12` chars, `approved_by`) in `release_<tag>_plan.json` and collect hardware receipts via `mobile/android/sandrune-android-verify.sh` (`--profile edge` or `--profile dory2`).

## 5. Non-Circular Release and Tag Sequence

The release must not grade its own homework: receipts come from a commit different from the one they certify.

- Release trigger is step-change only. Maintenance alone never justifies a minor/major bump; a bump needs a Tier S step change (Section 2).
- Tag commit `C_rel`. Run benchmarks and commit receipts in `C_rec`, strictly descending from `C_rel` (`C_rec != C_rel`), touching only `docs/sandrune/receipts/` or release docs. Alternatively, bind candidate identity via `source_tree_sha` that excludes `docs/sandrune/receipts/`, so receipts cannot change the tree they measure.
- Enforce surface coverage: `diff_surfaces <= (verified_counter_tags | preapproved_waived_surfaces)`. Every waiver in the pre-run `release_<tag>_plan.json` requires `tag` (or `surface`), `reason` (>= 12 chars), and `approved_by`. An unwaived, unverified surface blocks the release.
- Follow the irreversible-last release DAG: build/test -> release preflight -> GitHub Release/Homebrew/PyPI -> GHCR container publish (last). Gate SDK PyPI publishing after the main release workflow succeeds. Keep `release_preflight.py --publish` active on push and dispatch paths.

## 6. Zero-Trust Credentials and Public-Text Hygiene

- Publishing switches default OFF until an operator approves them explicitly. Never leak secrets, private IPs, usernames, or home paths into logs, receipts, PR text, or commits.
- Before opening any PR, run `python3 tools/sandrune/preflight_check.py` and `python3 tools/sandrune/check_public_text.py`. A failed check blocks the PR.
- Include an AI usage disclosure in every PR body. Keep ASCII comments in C/C++/GLSL so every compiler and reviewer reads them.
