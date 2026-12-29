# Multi-target SandRunes OCI image: cpu, cuda, rocm, and vulkan (default).
#
# Containerized glibc (Ubuntu 24.04, glibc 2.39) lets older-glibc (< 2.34)
# Linux servers (Ubuntu 20.04, Debian 11, RHEL/CentOS 8) run SandRunes cleanly.
# Override BASE_IMAGE (e.g. ubuntu:22.04 or debian:bullseye) when building
# host-extractable artifacts.
#
# Build examples:
#   docker build --target cpu    -t ghcr.io/kyanitelabs/sandrunes:cpu .
#   docker build --target vulkan -t ghcr.io/kyanitelabs/sandrunes:vulkan .
#   docker build --target cuda   -t ghcr.io/kyanitelabs/sandrunes:cuda .
#   docker build --target rocm   -t ghcr.io/kyanitelabs/sandrunes:rocm .
#
# Default final stage is `vulkan` for backward compatibility with `docker build .`.

ARG BASE_IMAGE=ubuntu:24.04
ARG CUDA_DEVEL_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu24.04

# ---------------------------------------------------------------------------
# Common runtime base (non-root user + CLI/TUI payload without test_*.py)
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS runtime-common
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash sandrunes \
    && mkdir -p /opt/sandrunes/bin /opt/sandrunes/tools/sandrune /models \
    && chown -R sandrunes:sandrunes /opt/sandrunes /models

COPY tools/sandrune/ /opt/sandrunes/tools/sandrune/
RUN rm -rf /opt/sandrunes/tools/sandrune/tests && find /opt/sandrunes/tools/sandrune -type f -name 'test_*.py' -delete \
    && chown -R sandrunes:sandrunes /opt/sandrunes/tools/sandrune

ENV SANDRUNES_BIN_DIR=/opt/sandrunes/bin \
    SANDRUNES_MODELS_DIR=/models \
    LD_LIBRARY_PATH=/opt/sandrunes/bin \
    PATH="/opt/sandrunes/bin:/opt/sandrunes/tools/sandrune:${PATH}"

WORKDIR /models
EXPOSE 8080 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)" || exit 1

ENTRYPOINT ["python3", "/opt/sandrunes/tools/sandrune/sandrune"]
CMD ["serve", "--router", "--host", "0.0.0.0", "--port", "8080", "--models-dir", "/models"]

# ---------------------------------------------------------------------------
# Target: cpu (portable x86-64/arm64, GGML_NATIVE=OFF, zero GPU runtime deps)
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS builder-cpu
ARG SANDRUNES_BUILD_VERSION=
ARG SANDRUNES_SOURCE_COMMIT=
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git ca-certificates python3 pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN SANDRUNES_BUILD_VERSION="${SANDRUNES_BUILD_VERSION}" SANDRUNES_SOURCE_COMMIT="${SANDRUNES_SOURCE_COMMIT}" bash packaging/oci/configure_identity.sh -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_VULKAN=OFF \
    -DGGML_RPC=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF && \
    cmake --build /build -j "$(nproc)" \
      --target llama-server llama-cli llama-bench llama-quantize ggml-rpc-server llama-perplexity llama-mtmd-cli sandrunes-fast

FROM runtime-common AS cpu
COPY --from=builder-cpu /build/bin/ /opt/sandrunes/bin/
USER sandrunes

# ---------------------------------------------------------------------------
# Target: cuda (Pascal sm_61 through Hopper sm_90, link-time libcuda stub)
# ---------------------------------------------------------------------------
FROM ${CUDA_DEVEL_IMAGE} AS builder-cuda
ARG SANDRUNES_BUILD_VERSION=
ARG SANDRUNES_SOURCE_COMMIT=
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git ca-certificates python3 pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    SANDRUNES_BUILD_VERSION="${SANDRUNES_BUILD_VERSION}" SANDRUNES_SOURCE_COMMIT="${SANDRUNES_SOURCE_COMMIT}" bash packaging/oci/configure_identity.sh -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF \
      -DGGML_CUDA=ON \
      -DGGML_RPC=ON \
      -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="61;75;80;86;89;90" \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
      -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TESTS=OFF && \
    cmake --build /build -j "$(nproc)" \
      --target llama-server llama-cli llama-bench llama-quantize ggml-rpc-server llama-perplexity llama-mtmd-cli sandrunes-fast

FROM ${CUDA_RUNTIME_IMAGE} AS cuda
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash sandrunes \
    && mkdir -p /opt/sandrunes/bin /opt/sandrunes/tools/sandrune /models \
    && chown -R sandrunes:sandrunes /opt/sandrunes /models

COPY --from=builder-cuda /build/bin/ /opt/sandrunes/bin/
# Keep link-time libcuda stub outside default LD_LIBRARY_PATH (only for CPU-only CI --version smoke tests).
COPY --from=builder-cuda /usr/local/cuda/lib64/stubs/libcuda.so /opt/sandrunes/cuda-stubs/libcuda.so.1
COPY tools/sandrune/ /opt/sandrunes/tools/sandrune/
RUN rm -rf /opt/sandrunes/tools/sandrune/tests && find /opt/sandrunes/tools/sandrune -type f -name 'test_*.py' -delete \
    && chown -R sandrunes:sandrunes /opt/sandrunes

ENV SANDRUNES_BIN_DIR=/opt/sandrunes/bin \
    SANDRUNES_MODELS_DIR=/models \
    LD_LIBRARY_PATH="/opt/sandrunes/bin:/usr/local/cuda/lib64" \
    PATH="/opt/sandrunes/bin:/opt/sandrunes/tools/sandrune:${PATH}"

USER sandrunes
WORKDIR /models
EXPOSE 8080 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)" || exit 1

ENTRYPOINT ["python3", "/opt/sandrunes/tools/sandrune/sandrune"]
CMD ["serve", "--router", "--host", "0.0.0.0", "--port", "8080", "--models-dir", "/models"]

# ---------------------------------------------------------------------------
# Target: rocm (AMD RDNA2/RDNA3/Strix Halo HIP, ROCm 6.4.1 slim APT packages)
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS builder-rocm
ARG SANDRUNES_BUILD_VERSION=
ARG SANDRUNES_SOURCE_COMMIT=
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl gnupg \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg \
    && printf 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/6.4.1 noble main\n' > /etc/apt/sources.list.d/rocm.list \
    && printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' > /etc/apt/preferences.d/rocm-pin-600 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       rocm-core rocm-device-libs rocm-llvm hip-dev hipblas-dev rocblas-dev rocm-cmake \
       cmake ninja-build build-essential pkg-config libssl-dev python3 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN ROCM_ROOT="$(find /opt -maxdepth 1 \( -type d -o -type l \) -name 'rocm*' | sort -V | tail -n 1)" && \
    HIP_CLANG="$(find -L "${ROCM_ROOT}" -path '*/llvm/bin/clang++' -print -quit)" && \
    ROCM_PATH="${ROCM_ROOT}" HIP_PATH="${ROCM_ROOT}" \
    SANDRUNES_BUILD_VERSION="${SANDRUNES_BUILD_VERSION}" SANDRUNES_SOURCE_COMMIT="${SANDRUNES_SOURCE_COMMIT}" bash packaging/oci/configure_identity.sh -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF \
      -DCMAKE_HIP_COMPILER="${HIP_CLANG}" \
      -DROCM_PATH="${ROCM_ROOT}" \
      -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
      -DGGML_HIP=ON \
      -DGGML_VULKAN=OFF \
      -DGGML_RPC=ON \
      -DBUILD_SHARED_LIBS=ON \
      -DAMDGPU_TARGETS="gfx1030;gfx1100;gfx1101;gfx1102;gfx1151" \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TESTS=OFF && \
    cmake --build /build -j "$(nproc)" \
      --target llama-server llama-cli llama-bench llama-quantize ggml-rpc-server llama-perplexity llama-mtmd-cli sandrunes-fast

FROM runtime-common AS rocm
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl gnupg \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg \
    && printf 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/6.4.1 noble main\n' > /etc/apt/sources.list.d/rocm.list \
    && printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' > /etc/apt/preferences.d/rocm-pin-600 \
    && apt-get update \
    && apt-get install -y --no-install-recommends rocm-core hip-runtime-amd hipblas rocblas \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder-rocm /build/bin/ /opt/sandrunes/bin/
ENV LD_LIBRARY_PATH="/opt/sandrunes/bin:/opt/rocm/lib"
USER sandrunes

# ---------------------------------------------------------------------------
# Target: vulkan (default final stage; multi-vendor RADV / ANV / Honeykrisp)
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS builder-vulkan
ARG SANDRUNES_BUILD_VERSION=
ARG SANDRUNES_SOURCE_COMMIT=
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git ca-certificates python3 pkg-config libssl-dev \
    libvulkan-dev glslc glslang-tools spirv-headers \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN SANDRUNES_BUILD_VERSION="${SANDRUNES_BUILD_VERSION}" SANDRUNES_SOURCE_COMMIT="${SANDRUNES_SOURCE_COMMIT}" bash packaging/oci/configure_identity.sh -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_VULKAN=ON \
    -DGGML_RPC=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF && \
    cmake --build /build -j "$(nproc)" \
      --target llama-server llama-cli llama-bench llama-quantize ggml-rpc-server llama-perplexity llama-mtmd-cli sandrunes-fast

FROM runtime-common AS vulkan
RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan1 mesa-vulkan-drivers vulkan-tools \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder-vulkan /build/bin/ /opt/sandrunes/bin/
USER sandrunes
