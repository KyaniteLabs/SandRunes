# SandRunes Tool Catalog

Index of standalone guardrail and verification utilities under `tools/sandrune/`.

| Tool | Purpose | Tests / Invocation |
| :--- | :--- | :--- |
| `tools/sandrune/preflight_check.py` | Deterministic pre-PR and local pre-commit check covering AST, `pyflakes`, `PKGBUILD`, dash hygiene, doc sync, workflow YAML, and formal suites | `python3 tools/sandrune/preflight_check.py [--skip-formal]` |
| `tools/sandrune/operator_journey_gate.py` | End-to-end operator acceptance gate checking Web UI contracts, optional headless Playwright desktop and mobile flows, `sandrune chat` CLI, `sandrune-tui --once`, and fleet git-SHA parity | `python3 -m unittest tools/sandrune/test_operator_journey_gate.py` |
| `tools/sandrune/fleet_ops.py` | Pure-stdlib multi-host guardrail CLI providing `census`, `parity`, `check-route` hairpin detection, `ssh -n` stdin guard, and `safe-rm` symlink plus SHA-256 manifest verification | `python3 -m unittest tools/sandrune/test_fleet_ops.py` |
