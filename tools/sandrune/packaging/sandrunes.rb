# Homebrew tap formula for kyanitelabs/tap/sandrunes.
# Checksums verified against SHA256SUMS.txt from the v1.0.1 GitHub Release.
class Sandrunes < Formula
  desc "Cross-vendor Apple Silicon, Vulkan, Metal, and CUDA local LLM inference engine"
  homepage "https://github.com/KyaniteLabs/SandRunes"
  version "1.0.1"
  license "MIT"

  head do
    url "https://github.com/KyaniteLabs/SandRunes.git", branch: "main"
    depends_on "cmake" => :build
  end

  on_macos do
    depends_on "openssl@4"

    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-macos-arm64-metal.tar.gz"
      sha256 "6a77c93cb0695bbc0a9f1ed9beddcf140410bbf03331ba0d86e6b25909f2db38"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-arm64-vulkan.tar.gz"
      sha256 "f49333d8ca8d6723b9f00a454a143c7fd9e22c040075d2b19a65682bd1b5cf45"
    end

    on_intel do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-x86_64-vulkan.tar.gz"
      sha256 "7f44f3134c70307da8932a872e81016e19634be57923796e9bd2273280863a8a"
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
