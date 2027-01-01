# SandRunes Tool Catalog

Index of standalone guardrail and verification utilities under `tools/sandrune/`.

| Tool | Purpose | Tests / Invocation |
| :--- | :--- | :--- |
| `tools/sandrune/preflight_check.py` | Deterministic pre-PR and local pre-commit check covering AST, `pyflakes`, `PKGBUILD`, dash hygiene, doc sync, workflow YAML, and formal suites | `python3 tools/sandrune/preflight_check.py [--skip-formal]` |
| `tools/sandrune/operator_journey_gate.py` | End-to-end operator acceptance gate checking Web UI contracts, optional headless Playwright desktop and mobile flows, `sandrune chat` CLI, `sandrune-tui --once`, and fleet git-SHA parity | `python3 -m unittest tools/sandrune/test_operator_journey_gate.py` |
| `tools/sandrune/fleet_ops.py` | Pure-stdlib multi-host guardrail CLI providing `census`, `parity`, `check-route` hairpin detection, `ssh -n` stdin guard, `bounded-cmd` timeout wrapper, and `safe-rm` symlink plus SHA-256 manifest verification | `python3 -m unittest tools/sandrune/tests/test_fleet_ops.py` |
| `tools/sandrune/bench_ledger_validate.py` | Deterministic fail-closed benchmark ledger and Option B receipt validator covering exact Wilcoxon/Holm reconciliation, pair alignment, non-empty OECP, SHA-256 `patch_digest`, leak scan, and multi-quant confounding | `PYTHONPATH=tools/sandrune python3 -m unittest tools.sandrune.tests.test_bench_ledger_validate` |
| `tools/sandrune/bench_rigor_gate.py` | Fail-closed release benchmark rigor gate for `sandrunes.rigor_suite.v1` suites (legacy ledgers are inspected and every violation reported): 3-arm `upstream_stock`/`prior_release`/`candidate` `ABCCBA` cold-launch (`-r 1`) design, cross-cell SHA pinning, iso-config args, `n_pairs >= 12` (`>= 10` in `pr` mode), `--plan-only` pre-run manifest validation, recomputed exact Wilcoxon + deterministic paired bootstrap CI + full-suite Holm, dual decode roofline (`pin_peak_gbs`/`stream_copy_roof_gbs`), `Q8_0` weight-quant ceiling, task-arena rescue stratification, exercised-claim tags, git-diff surface coverage, and leak scan | `python3 tools/sandrune/bench_rigor_gate.py <suite.json> [--mode release\|pr\|micro-ablation] [--plan-only] [--allow-diagnostic-fp] [--git-repo <repo>] [--json]`; `PYTHONPATH=tools/sandrune python3 -m unittest tools.sandrune.tests.test_bench_rigor_gate` |
| `tools/sandrune/run_release_rigor_bench.py` | Cold 3-arm `ABCCBA` release rigor suite producer running real `llama-bench` and `llama-completion` processes across `upstream_stock`, `prior_release`, and `candidate` with pre-run binary commit and SHA-256 verification, observed `ctx`, incremental `runs.jsonl` and per-cell checkpoints, `--plan`, `--tasks-file`, `--smoke`, symmetric solvability pilot, per-run ARM Q2_K repack counts, elapsed time including failed attempts, external-load checks, exact Wilcoxon/bootstrap/Holm stats, and optional `--git-repo` surface validation | `python3 tools/sandrune/run_release_rigor_bench.py --model-q4 <q4.gguf> --model-q2 <q2.gguf> --bench-bin-dir <up-metal> --bench-bin-dir <prior-metal> --bench-bin-dir <cand-metal> --cpu-bench-bin-dir <up-cpu> --cpu-bench-bin-dir <prior-cpu> --cpu-bench-bin-dir <cand-cpu> --cli-bin-dir <up> --cli-bin-dir <prior> --cli-bin-dir <cand> --upstream-sha <sha> --prior-sha <sha> --candidate-sha <sha> [--plan <plan.json>] [--tasks-file <tasks.json>] [--smoke] [--git-repo <repo>] --out <suite.json> --raw-dir <dir>` |
| `tools/sandrune/generate_benchmark_svgs.py` | Pure-stdlib deterministic generator for the 4 light/dark Tufte SVG charts under `docs/sandrune/charts/` from `site/benchmarks.json` plus documented roofline constants (`--check` enforced by `preflight_check.py`) | `python3 tools/sandrune/generate_benchmark_svgs.py --check` |
| `tools/sandrune/ratchet/` | Monotonic Anti-Regression Ratchet Suite (Phases 0-4): historical replay battery, planning invariants, offline shader/SPIR-V matrix, metamorphic checks, impact classifier, PGO/BOLT plan, and CI workflow (`.github/workflows/sandrune-ratchet.yml`) | `python3 -m tools.sandrune.ratchet self-test` |
| `tools/sandrune/ratchet_evidence.py` | Fail-closed trusted evidence compiler for ratchet promotion gates verifying typed manifests, raw positive arms, direction-normalized Wilcoxon + sign-test IUT + Holm families, and EOS parity | `python3 -m unittest tools/sandrune/tests/test_ratchet_fail_closed.py` |
| `tools/sandrune/lab/quant_pareto_runner.py` | Empirical 14-quant per-silicon Pareto runner scoring WikiText-2 KLD tiers, exact `n=200` top-p agreement (Wilson 95% CI), and `N=12` cold paired ABBA comparisons | `python3 -m unittest tools/sandrune/tests/test_quant_pareto_runner.py` |
| `tools/sandrune/prove.py` | Voluntary privacy-scrubbed silicon receipt generator (`sandrunes prove`) emitting reproducible JSON, PNG card, and Issue-ready Markdown tables with optional `--device-label` | `sandrunes prove <model.gguf> --compare-stock --markdown [--device-label ...]` |
| `tools/sandrune/packaging/prepare_release_notes.py` | Rewrites relative links in `docs/sandrune/RELEASE-NOTES.md` to tag-pinned GitHub blob URLs and verifies all local targets exist (`--check` / `--out`, wired into `sandrune-release.yml`) | `python3 tools/sandrune/packaging/prepare_release_notes.py --tag v1.0.1 --check` |
| `tools/sandrune/packaging/release_preflight.py` | One-shot pre-tag release readiness gate checking version parity, `runtime_bootstrap` manifest, release-note links, GPU OCI runtime smoke guards, Blacksmith+ccache release workflows, org runners, secrets, `public-claims-gate`, and `bench_rigor_gate` verification; `--publish` additionally validates pre-agreed `release_<tag>_plan.json` and `release_<tag>_rigor.json` from `origin/main` against `HEAD` and the prior published release, verifies binary commit/SHA-256 identity, recomputes raw task and throughput observations, requires per-cell `host_unconfounded`, positive per-pair runtime counters, no post-hoc waivers, and zero significant prior-release regressions | `python3 tools/sandrune/packaging/release_preflight.py --tag v1.0.1 [--publish] [--bench-plan <path>] [--bench-ledger <path>] [--require-bench-rigor] [--check-org-runners] [--check-secrets]` |
| `tools/sandrune/install_git_hooks.sh` | Activates repo-managed `.githooks/` (`pre-commit`, `commit-msg`, `pre-push`) via `core.hooksPath` so public-text, preflight, diff-scoped tests, and `v*` tag release-preflight gates run locally before push | `bash tools/sandrune/install_git_hooks.sh [--check]` |

## Explicit Non-Entrypoint Module Registry (Enforced by `preflight_check.py`)

Every non-test `.py` file under `tools/sandrune/` that is not transitively imported by `{sandrune, sandrune-tui, preflight_check.py}` MUST appear below with an honest role tag. Zero unclassified or fake-runtime modules are allowed.

| Path | Role Tag | Honest Scope |
| :--- | :--- | :--- |
| `tools/sandrune/bench_ledger_validate.py` | `[CI-GATE]` | Standalone benchmark receipt & Wilcoxon/Holm validator |
| `tools/sandrune/bench_rigor_gate.py` | `[CI-GATE]` | Fail-closed 3-arm `ABCCBA` release/PR benchmark rigor validator (`--plan-only` + `release_preflight` hook) |
| `tools/sandrune/run_release_rigor_bench.py` | `[RELEASE-TOOL]` | Cold 3-arm ABCCBA release rigor suite measurement driver (llama-bench + llama-completion with ARM Q2_K repack logs) |
| `tools/sandrune/check_public_text.py` | `[CI-GATE]` | Pre-PR / public-text leak & AI-disclosure gate |
| `tools/sandrune/operator_journey_gate.py` | `[CI-GATE]` | End-to-end operator UI/CLI acceptance gate |
| `tools/sandrune/verifiers/verify_prefill_fusion.py` | `[CI-GATE]` | Standalone Vulkan prefill fusion verifier |
| `tools/sandrune/cuda_prebuild_bundle.py` | `[RELEASE-TOOL]` | SHA-256 verified Linux CUDA benchmark tar.gz pack/unpack utility |
| `tools/sandrune/fleet_ops.py` | `[RELEASE-TOOL]` | Multi-host census, route, timeout, and safe-rm CLI |
| `tools/sandrune/packaging/prepare_release_notes.py` | `[RELEASE-TOOL]` | Release-notes link rewriter and validator |
| `tools/sandrune/packaging/release_preflight.py` | `[RELEASE-TOOL]` | Pre-tag release readiness checker |
| `tools/sandrune/packaging/sync_release_manifests.py` | `[RELEASE-TOOL]` | Release manifest synchronizer |
| `tools/sandrune/packaging/verify_release_doors.py` | `[RELEASE-TOOL]` | Public release verifier: exact 13 release archives + SHA256SUMS, Homebrew, anonymous GHCR, PyPI, visible website release tag, tag parity, and `install.sh --dry-run` |
| `tools/sandrune/asahi_udmabuf_probe.py` | `[PROBE]` | Live Linux/Asahi `/dev/udmabuf` and page-size hardware probe |
| `tools/sandrune/engram_quant_bench.py` | `[PROBE]` | Offline `.keng` Engram table quantization micro-benchmark |
| `tools/sandrune/corpus_ngram.py` | `[OFFLINE-LAB]` | Offline corpus n-gram static cache builder for `--lookup-cache-static` |
| `tools/sandrune/hermes_local_router.py` | `[OFFLINE-LAB]` | Local fleet batch-routing snippet generator (not live server code) |
| `tools/sandrune/moe_capacity_flow.py` | `[OFFLINE-LAB]` | Dual-certified min-cost flow solver for offline MoE balance studies |
| `tools/sandrune/multipliers_wave6.py` | `[OFFLINE-LAB]` | Offline Wave-6 audit/simulator harness wrapping probes & solvers (not runtime) |
| `tools/sandrune/offline_exec.py` | `[OFFLINE-LAB]` | Safe dry-run/subprocess helper for offline quant/bench scripts |
| `tools/sandrune/trace_harvester.py` | `[OFFLINE-LAB]` | Sanitized local trace harvester for offline calibration |
| `tools/sandrune/evolve/_test_helpers.py` | `[TEST-HELPER]` | Shared fixtures for `tools/sandrune/evolve` tests |
| `tools/sandrune/lab/build_mtp_vocab_map.py` | `[OFFLINE-LAB]` | Offline MTP vocabulary map builder |
| `tools/sandrune/lab/d1_distiller.py` | `[OFFLINE-LAB]` | Offline drafter distillation experiment runner |
| `tools/sandrune/lab/gdn_state_envelope.py` | `[OFFLINE-LAB]` | Offline GDN recurrent-state numerical envelope analyzer |
| `tools/sandrune/lab/merge_lora_q8_inplace.py` | `[OFFLINE-LAB]` | Offline Q8 LoRA merge utility |
| `tools/sandrune/lab/prq_moonshot_eval.py` | `[OFFLINE-LAB]` | Offline PRQ quantization evaluation script |
| `tools/sandrune/lab/quant_pareto_runner.py` | `[OFFLINE-LAB]` | Offline 14-quant Pareto sweep runner |
| `tools/sandrune/lab/workload_harness.py` | `[OFFLINE-LAB]` | Offline synthetic workload driver |
| `tools/sandrune/m3_geom_kv/artifact_framing.py` | `[OFFLINE-SIMULATION]` | Python-only `m3_geom_kv` research framing helper (NOT C++/Vulkan runtime) |
| `tools/sandrune/m3_geom_kv/attention_hook.py` | `[OFFLINE-SIMULATION]` | Python-only PyTorch SDPA hook for `m3_geom_kv` (NOT C++/Vulkan runtime) |
| `tools/sandrune/m3_geom_kv/eval_m3.py` | `[OFFLINE-SIMULATION]` | Python-only `m3_geom_kv` eval driver (NOT C++/Vulkan runtime) |
| `tools/sandrune/m3_geom_kv/law23_rescue.py` | `[OFFLINE-SIMULATION]` | Python-only `D4-2b` rescue simulation (real C++ KV is `sph2_kv`/`sph3_kv`) |
| `tools/sandrune/m3_geom_kv/roofline_vulkan_fa.py` | `[OFFLINE-SIMULATION]` | Python-only Vulkan FA analytical roofline model (NOT C++/Vulkan runtime) |

## Staged C++17 Algorithm & Oracle Headers (ASan-Verified, Pending `libllama` Tensor Wiring)

Headers below have standalone ASan/UBSan test binaries in `tests/` (`CI_ASAN_UNIT_TESTS`) and are retained as verified algorithmic building blocks for `src/llama-kv-cache.cpp` / `src/models/` integration (never wired as synthetic `server-context` telemetry).

| Path | Role Tag | Honest Scope & Unit Test |
| :--- | :--- | :--- |
| `tools/server/server-kv-head-alloc.h` | `[LIBLLAMA-STAGED]` | KV-03 streaming Pebay/Terriberry 4th-moment kurtosis tracker and per-head `{F16, Q8_0, IQ4_NL, Q4_0}` dtype budget solver (`tests/test-server-kv-head-alloc.cpp`) |
| `tools/server/server-mla-latent.h` | `[LIBLLAMA-STAGED]` | KV-07 DeepSeek MLA absorbed-query projection, `Q8_0` packed latent cache, and materialized-vs-absorbed equivalence oracle (`tests/test-server-mla-latent.cpp`) |
| `tools/server/server-kv-crosslayer.h` | `[LIBLLAMA-STAGED]` | KV-13 YOCO / Cross-Layer Attention / hybrid-SWA producer-consumer topology planner and validator (`tests/test-server-kv-crosslayer.cpp`) |
