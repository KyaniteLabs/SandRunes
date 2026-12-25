# SandRunes Python / `uv` Distribution (`packaging/pypi`)

Pure-stdlib wheel packaging for `uv tool install sandrunes`, `uvx sandrunes`, and `pip install sandrunes`, paired with a SHA-256-pinned on-demand runtime/cubin bootstrapper (`sandrunes-bootstrap`).

> Note: `sdk/python/` ships the standalone `sandrunes_sdk` HTTP client library. This directory builds the CLI/TUI control-plane wheel from `tools/sandrune/` without duplicating source files or bundling `test_*.py`.

## Build & Verify Locally (No PyPI Upload)

```bash
uv build --wheel --no-build-isolation packaging/pypi
# or:
python3 -m pip wheel --no-deps --no-build-isolation packaging/pypi -w dist-pypi
```

## Runtime Bootstrapper (CUDA / ROCm / Vulkan / Metal / CPU)

```bash
# Inspect planned download and pinned SHA-256 digest without downloading
sandrunes-bootstrap --dry-run --json

# Explicitly select a backend (auto, cuda, rocm, vulkan, metal, cpu)
sandrunes-bootstrap --backend cuda

# Show all pinned v0.10.3 release targets and digests
sandrunes-bootstrap manifest
```

`sandrunes-bootstrap` verifies every downloaded archive against its pinned `v0.10.3` SHA-256 digest (or an explicit 64-hex `--sha256` override), rejects path traversal and escaping symlinks/hardlinks, and installs atomically into `~/.cache/sandrunes/runtime/<version>/<target>/`.
