# `tools/sandrune/` Package Layout

Organized directory contract for SandRunes control-plane tooling, verification, tests, and packaging:

| Directory | Contents | Release Archive |
| :--- | :--- | :--- |
| `tools/sandrune/` (root) | CLI/TUI entrypoints (`sandrune`, `sandrunes`, `sandrune-tui`, `sandrunes-tui`), core runtime modules (`mesh*.py`, `ui_*.py`, `code_mode.py`, `hardware.py`, `preflight_check.py`, `verify_formal.py`, 23 live-imported planner modules), native probes (`vk_roof_probe.cpp`, CUDA/Metal probes), and 16 CI/mobile/guardrail-pinned `test_*.py` files | Non-test `*.py` / `*.json` + scripts |
| `verifiers/` | Consolidated Z3/SymPy/BFS formal verifier (`verify_invariants.py`), compacted AGX verifier (`verify_agx_pipeline.py`), and `verify_prefill_fusion.py` compatibility wrapper (`verify_formal.py` stays at root) | Included |
| `receipts/` | 4 top-level JSON evidence receipts (`gdn_chunk_oracle_receipt.json`, `mtp_tvd_receipt.json`, `mtp_varlen_receipt.json`, `sandrune_evolve_receipt.json`) | Included |
| `tests/` | 74 pure unit test modules (auto-discovered by `tools/sandrune/**/test_*.py` in CI) | Excluded |
| `lab/` | 8 standalone research/tooling scripts not imported by the core CLI or seccomp sandbox | Included |
| `evolve/` | `SandRunes-Evolve` engine, autotune DB, runners (`evolve/vk_runner.cpp` pinned by Android CMake) | Included (minus `test_*.py`) |
| `design_space/` | Device anchor catalog and roofline search helpers | Included (minus `test_*.py`) |
| `recipes/` | Declarative TOML serving presets | Included |
| `ui_assets/` | Web GUI HTML/CSS/JS payload | Included |
| `packaging/` | Cross-platform POSIX/PowerShell installers and WinGet/Scoop/Homebrew manifests | Included |
| `omarchy/` | Arch/Omarchy `PKGBUILD`, Waybar, and Hyprland drop-ins | Source-only |
| `m3_geom_kv/` | Geometric KV-cache experimental package | Separate CI |
| `verify_spirv/` | Compiled SPIR-V verification helpers | Source-only |

`tools/sandrune/preflight_check.py` enforces this layout: standalone `verify_*.py` scripts belong in `verifiers/` (keeping `verify_formal.py` at root) and `*_receipt.json` files belong in `receipts/`.

Pinned paths kept at root for external build compatibility: `vk_roof_probe.cpp` and `evolve/vk_runner.cpp` (Android CMake), `verify_formal.py` (docs/CI), and the 16 CI/mobile/guardrail-pinned test files (`test_ios_portability.py`, `test_android_portability.py`, `test_windows_portability.py`, `test_bench_{cuda,memory,metal}_roof.py`, `test_wave2_isa_and_profiles.py`, `test_mesh.py`, `test_universal_autotune.py`, `test_v1_features_compat.py`, and the 6 live `llama-server` suites).
