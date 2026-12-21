# Multi-stage SandRunes OCI image (CPU + Vulkan ready, multi-arch amd64/arm64).
# Build:
#   docker build -t ghcr.io/kyanitelabs/sandrunes:latest .
# Run (multi-model LRU router mode):
#   docker run --rm -p 8080:8080 -v ~/.cache/llama.cpp:/models ghcr.io/kyanitelabs/sandrunes:latest
ARG GGML_VULKAN=ON

FROM ubuntu:24.04 AS builder
ARG GGML_VULKAN
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates python3 \
    libvulkan-dev glslc glslang-tools spirv-headers \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -B /build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=${GGML_VULKAN} \
    -DGGML_RPC=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF && \
    cmake --build /build -j "$(nproc)" \
      --target llama-server llama-cli llama-bench llama-quantize ggml-rpc-server llama-perplexity llama-mtmd-cli

FROM ubuntu:24.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3 libvulkan1 mesa-vulkan-drivers vulkan-tools libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash sandrunes \
    && mkdir -p /opt/sandrunes/bin /opt/sandrunes/tools/sandrune /models \
    && chown -R sandrunes:sandrunes /opt/sandrunes /models

COPY --from=builder /build/bin/ /opt/sandrunes/bin/
COPY tools/sandrune/ /opt/sandrunes/tools/sandrune/

ENV SANDRUNES_BIN_DIR=/opt/sandrunes/bin \
    SANDRUNES_MODELS_DIR=/models \
    LD_LIBRARY_PATH=/opt/sandrunes/bin \
    PATH="/opt/sandrunes/bin:/opt/sandrunes/tools/sandrune:${PATH}"

USER sandrunes
WORKDIR /models
EXPOSE 8080 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)" || exit 1

ENTRYPOINT ["python3", "/opt/sandrunes/tools/sandrune/sandrune"]
CMD ["serve", "--router", "--host", "0.0.0.0", "--port", "8080", "--models-dir", "/models"]
