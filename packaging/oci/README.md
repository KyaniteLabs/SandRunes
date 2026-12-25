# SandRunes Multi-Target OCI Images (`ghcr.io/kyanitelabs/sandrunes`)

The root `Dockerfile` provides four build targets sharing a non-root (`uid 10001`) runtime base with `test_*.py` stripped:

| Target | Backends / Archs | Host Requirement |
| :--- | :--- | :--- |
| `cpu` | Portable x86-64 / ARM64 (`GGML_NATIVE=OFF`) | Any Linux kernel (isolates older host glibc `< 2.34`) |
| `vulkan` (default) | Multi-vendor Vulkan (RADV, ANV, Honeykrisp) | `/dev/dri` passed into container |
| `cuda` | NVIDIA CUDA 12.6 (`sm_61;75;80;86;89;90`) | NVIDIA Container Toolkit (`--gpus all`) |
| `rocm` | AMD ROCm 6.4.1 HIP (`gfx1030;1100;1101;1102;1151`) | `/dev/kfd` + `/dev/dri` passed into container |

## Build Locally

```bash
docker build --target cpu    -t ghcr.io/kyanitelabs/sandrunes:cpu .
docker build --target vulkan -t ghcr.io/kyanitelabs/sandrunes:vulkan .
docker build --target cuda   -t ghcr.io/kyanitelabs/sandrunes:cuda .
docker build --target rocm   -t ghcr.io/kyanitelabs/sandrunes:rocm .
```

## Older-glibc (`< 2.34`) Linux Servers

Prebuilt release tarballs compiled on Ubuntu 24.04 require glibc `>= 2.38`. On older hosts (Ubuntu 20.04 glibc `2.31`, Debian 11 glibc `2.31`, RHEL/CentOS 8 glibc `2.28`), run the OCI container directly — it bundles its own userspace glibc `2.39`. To cross-build host-extractable CPU or Vulkan binaries against an older glibc baseline, override `BASE_IMAGE`:

```bash
docker build --target cpu --build-arg BASE_IMAGE=ubuntu:22.04 -t sandrunes:cpu-glibc235 .
```

## CI Workflow Safety

`.github/workflows/sandrune-oci.yml` performs dry-run `docker build` checks only (`push_images: false` by default). Publishing to `ghcr.io/kyanitelabs/sandrunes` requires explicit manual dispatch with `push_images: true` and `packages: write` authority.
