# SandRunes Tool Catalog

Index of standalone guardrail and verification utilities under `tools/sandrune/`.

| Tool | Purpose | Tests / Invocation |
| :--- | :--- | :--- |
| `tools/sandrune/preflight_check.py` | Deterministic pre-PR and local pre-commit check covering AST, `pyflakes`, `PKGBUILD`, dash hygiene, doc sync, workflow YAML, and formal suites | `python3 tools/sandrune/preflight_check.py [--skip-formal]` |
| `tools/sandrune/operator_journey_gate.py` | End-to-end operator acceptance gate checking Web UI contracts, optional headless Playwright desktop and mobile flows, `sandrune chat` CLI, `sandrune-tui --once`, and fleet git-SHA parity | `python3 -m unittest tools/sandrune/test_operator_journey_gate.py` |
| `tools/sandrune/fleet_ops.py` | Pure-stdlib multi-host guardrail CLI providing `census`, `parity`, `check-route` hairpin detection, `ssh -n` stdin guard, `bounded-cmd` timeout wrapper, and `safe-rm` symlink plus SHA-256 manifest verification | `python3 -m unittest tools/sandrune/tests/test_fleet_ops.py` |
| `tools/sandrune/bench_ledger_validate.py` | Deterministic fail-closed benchmark ledger and Option B receipt validator covering exact Wilcoxon/Holm reconciliation, pair alignment, non-empty OECP, SHA-256 `patch_digest`, leak scan, and multi-quant confounding | `PYTHONPATH=tools/sandrune python3 -m unittest tools.sandrune.tests.test_bench_ledger_validate` |
| `tools/sandrune/generate_benchmark_svgs.py` | Pure-stdlib deterministic generator for the 4 light/dark Tufte SVG charts under `docs/sandrune/charts/` from `site/benchmarks.json` plus documented roofline constants (`--check` enforced by `preflight_check.py`) | `python3 tools/sandrune/generate_benchmark_svgs.py --check` |
| `tools/sandrune/ratchet/` | Monotonic Anti-Regression Ratchet Suite (Phases 0-4): historical replay battery, planning invariants, offline shader/SPIR-V matrix, metamorphic checks, impact classifier, PGO/BOLT plan, and CI workflow (`.github/workflows/sandrune-ratchet.yml`) | `python3 -m tools.sandrune.ratchet self-test` |
| `tools/sandrune/ratchet_evidence.py` | Fail-closed trusted evidence compiler for ratchet promotion gates verifying typed manifests, raw positive arms, direction-normalized Wilcoxon + sign-test IUT + Holm families, and EOS parity | `python3 -m unittest tools/sandrune/tests/test_ratchet_fail_closed.py` |
| `tools/sandrune/lab/quant_pareto_runner.py` | Empirical 14-quant per-silicon Pareto runner scoring WikiText-2 KLD tiers, exact `n=200` top-p agreement (Wilson 95% CI), and `N=12` cold paired ABBA comparisons | `python3 -m unittest tools/sandrune/tests/test_quant_pareto_runner.py` |
| `tools/sandrune/prove.py` | Voluntary privacy-scrubbed silicon receipt generator (`sandrunes prove`) emitting reproducible JSON, PNG card, and Issue-ready Markdown tables with optional `--device-label` | `sandrunes prove <model.gguf> --compare-stock --markdown [--device-label ...]` |
