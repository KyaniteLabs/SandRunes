# SandRunes Python / `uv` Distribution (`packaging/pypi`)

Pure-stdlib wheel and sdist packaging for the `sandrunes` CLI/TUI control plane (**not yet published to PyPI** — build and install locally below until Trusted Publishing is enabled), paired with a SHA-256-pinned on-demand runtime/cubin bootstrapper (`sandrunes-bootstrap`).

> Note: `sdk/python/` ships the standalone `sandrunes_sdk` HTTP client library. This directory builds the CLI/TUI control-plane wheel from `tools/sandrune/` without duplicating source files or bundling `test_*.py`.

## Build & Verify Locally (No PyPI Upload)

```bash
python3 -m build packaging/pypi --outdir dist-pypi
# or wheel-only:
uv build --wheel --no-build-isolation packaging/pypi
```

## Runtime Bootstrapper (CUDA / ROCm / Vulkan / Metal / CPU)

```bash
# Inspect planned download and pinned SHA-256 digest without downloading
sandrunes-bootstrap --dry-run --json

# Explicitly select a backend (auto, cuda, rocm, vulkan, metal, cpu)
sandrunes-bootstrap --backend cuda

# Show pinned release targets and digests
sandrunes-bootstrap manifest --version v1.0.0
```

`sandrunes-bootstrap` defaults to the newest stable runtime with pinned checksums for every supported platform, verifies downloaded archives against a pinned SHA-256 digest when available, an explicit 64-hex `--sha256` override, or the release `SHA256SUMS.txt` fail-closed for unpinned tags, rejects path traversal and escaping symlinks/hardlinks, and installs atomically into `~/.cache/sandrunes/runtime/<version>/<target>/`.
