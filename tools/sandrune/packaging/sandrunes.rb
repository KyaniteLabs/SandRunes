# Homebrew tap formula for kyanitelabs/tap/sandrunes.
# Checksums verified against SHA256SUMS.txt from the v0.10.3 GitHub Release.
class Sandrunes < Formula
  desc "Cross-vendor Apple Silicon, Vulkan, Metal, and CUDA local LLM inference engine"
  homepage "https://github.com/KyaniteLabs/SandRunes"
  version "0.10.3"
  license "MIT"

  head do
    url "https://github.com/KyaniteLabs/SandRunes.git", branch: "main"
    depends_on "cmake" => :build
  end

  on_macos do
    depends_on "openssl@4"

    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-macos-arm64-metal.tar.gz"
      sha256 "cc7fc81204a3993fbcf333acfc51a15a9c71017126f309b08e00911a6a6a7e0f"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-arm64-vulkan.tar.gz"
      sha256 "5b5326c6511c345a6e27609f51e022e92ef490f26d5cc47fcdc516f2ee8e7d07"
    end

    on_intel do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-x86_64-vulkan.tar.gz"
      sha256 "b25ff1576739abc054e0913ba1b7e65c296032e5a26b510bed41163e389caacc"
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
