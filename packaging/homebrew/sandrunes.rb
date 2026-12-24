# Homebrew tap formula for kyanitelabs/tap/sandrunes.
# Checksums verified against SHA256SUMS.txt from the v0.10.2 GitHub Release.
class Sandrunes < Formula
  desc "Cross-vendor Apple Silicon, Vulkan, Metal, and CUDA local LLM inference engine"
  homepage "https://github.com/KyaniteLabs/SandRunes"
  version "0.10.2"
  license "MIT"

  head do
    url "https://github.com/KyaniteLabs/SandRunes.git", branch: "main"
    depends_on "cmake" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-macos-arm64-metal.tar.gz"
      sha256 "b52d104c91d6cb3657855802a2e61e8952483695b2646a9c8aa5ee6f19d9057b"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-arm64-vulkan.tar.gz"
      sha256 "1b511e4e6e2e4c4d117c3bf4cf7c26162fe2e3a117e464403f8f60b8d2862460"
    end

    on_intel do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-x86_64-vulkan.tar.gz"
      sha256 "70c9c7524415cc93d3c09cbb5497e311bbbbafe49b405760357b8533d2b48845"
    end
  end

  depends_on "python@3.12"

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
             "ggml-rpc-server", "llama-perplexity", "llama-mtmd-cli"

      (libexec/"bin").install Dir["build/bin/*"]
    else
      (libexec/"bin").install Dir["bin/*"]
    end

    (libexec/"tools/sandrune").install Dir["tools/sandrune/*"]

    (bin/"sandrunes").write_env_script(
      libexec/"tools/sandrune/sandrune",
      SANDRUNE_BIN_DIR: libexec/"bin",
      SANDRUNES_BIN_DIR: libexec/"bin",
    )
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
