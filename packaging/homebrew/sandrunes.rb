# Homebrew tap formula template for kyanitelabs/tap/sandrunes.
# Replace each REPLACE_WITH_* placeholder with the matching value from
# SHA256SUMS.txt after the GitHub Release for v0.10.1 is published.
class Sandrunes < Formula
  desc "Cross-vendor Apple Silicon, Vulkan, Metal, and CUDA local LLM inference engine"
  homepage "https://github.com/KyaniteLabs/SandRunes"
  version "0.10.1"
  license "MIT"

  head do
    url "https://github.com/KyaniteLabs/SandRunes.git", branch: "main"
    depends_on "cmake" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-macos-arm64-metal.tar.gz"
      sha256 "REPLACE_WITH_SANDRUNES_V0_10_1_MACOS_ARM64_METAL_SHA256"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-arm64-vulkan.tar.gz"
      sha256 "REPLACE_WITH_SANDRUNES_V0_10_1_LINUX_ARM64_VULKAN_SHA256"
    end

    on_intel do
      url "https://github.com/KyaniteLabs/SandRunes/releases/download/v#{version}/sandrunes-v#{version}-linux-x86_64-vulkan.tar.gz"
      sha256 "REPLACE_WITH_SANDRUNES_V0_10_1_LINUX_X86_64_VULKAN_SHA256"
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
