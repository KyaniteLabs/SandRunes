# SandRunes Tool Catalog

Index of standalone guardrail and verification utilities under `tools/sandrune/`.

| Tool | Purpose | Tests / Invocation |
| :--- | :--- | :--- |
| `tools/sandrune/preflight_check.py` | Deterministic pre-PR and local pre-commit check covering AST, `pyflakes`, `PKGBUILD`, dash hygiene, doc sync, workflow YAML, and formal suites | `python3 tools/sandrune/preflight_check.py [--skip-formal]` |
| `tools/sandrune/operator_journey_gate.py` | End-to-end operator acceptance gate checking Web UI contracts, optional headless Playwright desktop and mobile flows, `sandrune chat` CLI, `sandrune-tui --once`, and fleet git-SHA parity | `python3 -m unittest tools/sandrune/test_operator_journey_gate.py` |
| `tools/sandrune/fleet_ops.py` | Pure-stdlib multi-host guardrail CLI providing `census`, `parity`, `check-route` hairpin detection, `ssh -n` stdin guard, `bounded-cmd` timeout wrapper, and `safe-rm` symlink plus SHA-256 manifest verification | `python3 -m unittest tools/sandrune/tests/test_fleet_ops.py` |
| `tools/sandrune/bench_ledger_validate.py` | Deterministic fail-closed benchmark ledger and Option B receipt validator covering exact Wilcoxon/Holm reconciliation, pair alignment, non-empty OECP, SHA-256 `patch_digest`, leak scan, and multi-quant confounding | `PYTHONPATH=tools/sandrune python3 -m unittest tools.sandrune.tests.test_bench_ledger_validate` |
