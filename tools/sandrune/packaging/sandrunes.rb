# Homebrew tap formula for kyanitelabs/tap/sandrunes.
# Checksums verified against SHA256SUMS.txt from the v1.0.0 GitHub Release.
class Sandrunes < Formula
  desc "Cross-vendor Apple Silicon, Vulkan, Metal, and CUDA local LLM inference engine"
  homepage "https://github.com/KyaniteLabs/SandRunes"
  version "1.0.0"
  license "MIT"

  head do
    url "https://github.com/KyaniteLabs/SandRunes.git", branch: "main"
    depends_on "cmake" => :build
  end

  on_macos do
    depends_on "openssl@4"

    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-macos-arm64-metal.tar.gz"
      sha256 "9728f3bb688407250883c6d3af9ff4b2f3c70ed831dde86de2cf2d451373efe3"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-arm64-vulkan.tar.gz"
      sha256 "40289cf8a3241d5115c4134a02696425ae6ad2e49508930f34a9d89f5d7b9d85"
    end

    on_intel do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-x86_64-vulkan.tar.gz"
      sha256 "3a82f70b25fe3b4d11dfb297a560d17fc83a8fa26fa06534acc4a6f77498d901"
    end
  end

  depends_on "python@3"

  def install
    if build.head?
      cmake_args = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_NATIVE=OFF",
        "-DGGML_RPC=ON",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
      ]
      if OS.mac?
        cmake_args << "-DGGML_METAL=ON"
        cmake_args << "-DGGML_VULKAN=OFF"
      else
        cmake_args << "-DGGML_VULKAN=ON"
      end

      system "cmake", "-S", ".", "-B", "build", *cmake_args
      system "cmake", "--build", "build", "--target",
             "llama-server", "llama-bench", "llama-cli", "llama-quantize",
             "ggml-rpc-server", "llama-perplexity", "llama-mtmd-cli",
             "sandrunes-fast"

      (libexec/"bin").install Dir["build/bin/*"]
    else
      (libexec/"bin").install Dir["bin/*"]
    end

    (libexec/"tools/sandrune").install Dir["tools/sandrune/*"]

    (bin/"sandrunes").write <<~EOS
      #!/bin/sh
      export SANDRUNE_BIN_DIR="#{libexec}/bin"
      export SANDRUNES_BIN_DIR="#{libexec}/bin"
      if [ -x "#{libexec}/bin/sandrunes-fast" ]; then
        exec "#{libexec}/bin/sandrunes-fast" "$@"
      fi
      exec python3 "#{libexec}/tools/sandrune/sandrune" "$@"
    EOS
    chmod 0755, bin/"sandrunes"
    (bin/"sandrunes-tui").write_env_script(
      libexec/"tools/sandrune/sandrune-tui",
      SANDRUNE_BIN_DIR: libexec/"bin",
      SANDRUNES_BIN_DIR: libexec/"bin",
    )
    bin.install_symlink "sandrunes" => "sandrune"
    bin.install_symlink "sandrunes-tui" => "sandrune-tui"
  end

  test do
    assert_match "sandrune", shell_output("#{bin}/sandrunes --help")
    assert_match "schema", shell_output("#{bin}/sandrunes receipt --json")
  end
end
