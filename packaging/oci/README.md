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

Pull requests and manual runs with push_images: false are dry runs only. A release-tag push or explicit manual publish requires an existing tag whose peeled commit exactly matches the event source; the workflow pins every publish target to that immutable commit and rechecks the tag before each push. A manual publish from a branch requires main and an explicit matching tag. It will not publish a branch build under an unrelated release tag.

For a versioned image, the validated tag supplies the native SandRunes product version; the verified source supplies the build commit and OCI revision label. The workflow checks both labels, native sandrunes-fast --version and native server build commit before any push. Local builds without these optional arguments still use the public package metadata default. For a local checkout with a deliberately selected version and commit:

    docker build --target cpu \
      --build-arg SANDRUNES_BUILD_VERSION=1.0.0-rc1 \
      --build-arg SANDRUNES_SOURCE_COMMIT="$(git rev-parse HEAD)" \
      -t sandrunes:local-rc .

The source argument verifies the Git commit in the build context; it does not independently attest a dirty source tree. CI rejects tracked edits and untracked files before building, and supplies matching labels. This is independent of app-store/package publication and does not promote their public version metadata.
