class Sandrunes < Formula
  desc "Cross-vendor Apple Silicon, Vulkan, Metal & CUDA local LLM inference engine"
  homepage "https://github.com/KyaniteLabs/SandRunes"
  url "https://github.com/KyaniteLabs/SandRunes/archive/refs/tags/v0.10.3.tar.gz"
  license "MIT"
  head "https://github.com/KyaniteLabs/SandRunes.git", branch: "main"

  depends_on "cmake" => :build
  depends_on "python@3"

  def install
    cmake_args = [
      "-DCMAKE_BUILD_TYPE=Release",
      "-DBUILD_SHARED_LIBS=ON",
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

    libexec.install Dir["build/bin/*"]
    (libexec/"tools/sandrune").install Dir["tools/sandrune/*"]

    (bin/"sandrunes").write <<~EOS
      #!/bin/sh
      export SANDRUNE_BIN_DIR="#{libexec}"
      export SANDRUNES_BIN_DIR="#{libexec}"
      if [ -x "#{libexec}/sandrunes-fast" ]; then
        exec "#{libexec}/sandrunes-fast" "$@"
      fi
      exec python3 "#{libexec}/tools/sandrune/sandrune" "$@"
    EOS
    chmod 0755, bin/"sandrunes"
    (bin/"sandrunes-tui").write_env_script(
      libexec/"tools/sandrune/sandrune-tui",
      SANDRUNES_BIN_DIR: libexec,
    )
    bin.install_symlink "sandrunes" => "sandrune"
    bin.install_symlink "sandrunes-tui" => "sandrune-tui"
  end

  test do
    assert_match "sandrunes", shell_output("#{bin}/sandrunes --help")
    assert_match "schema", shell_output("#{bin}/sandrunes receipt --json")
  end
end
