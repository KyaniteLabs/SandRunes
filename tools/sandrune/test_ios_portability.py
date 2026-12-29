#!/usr/bin/env python3
"""Host-side portability and contract verification tests for Sandrune iOS/iPadOS support."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
IOS_DIR = REPO / "mobile/ios"
BUILD_SCRIPT = IOS_DIR / "build_xcframework.sh"
HEADER_FILE = IOS_DIR / "include/sandrune_ios.h"
MODULEMAP_FILE = IOS_DIR / "include/module.modulemap"
BRIDGE_FILE = IOS_DIR / "src/sandrune_ios.mm"
PACKAGE_SWIFT = IOS_DIR / "Package.swift"
ENGINE_SWIFT = IOS_DIR / "Sources/SandruneKit/SandruneEngine.swift"
TESTS_SWIFT = IOS_DIR / "Tests/SandruneKitTests/SandruneKitTests.swift"
IOS_WORKFLOW = REPO / ".github/workflows/sandrune-ios.yml"

UINT64_MAX = (1 << 64) - 1
DEFAULT_SAFETY_HEADROOM_BYTES = 512 * 1024 * 1024
DEFAULT_CONTEXT_SIZE = 2048
DEFAULT_KV_BYTES_PER_TOKEN = 131072


def evaluate_jetsam_budget(
    *, model_bytes: int, context_size: int = DEFAULT_CONTEXT_SIZE,
    kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
    safety_headroom_bytes: int = DEFAULT_SAFETY_HEADROOM_BYTES,
    physical_memory_bytes: int, jetsam_available_bytes: int, metal_working_set_bytes: int,
) -> dict[str, int | bool]:
    eff_ctx = DEFAULT_CONTEXT_SIZE if context_size == 0 else context_size
    eff_kv = DEFAULT_KV_BYTES_PER_TOKEN if kv_bytes_per_token == 0 else kv_bytes_per_token
    eff_headroom = DEFAULT_SAFETY_HEADROOM_BYTES if safety_headroom_bytes == 0 else safety_headroom_bytes
    if jetsam_available_bytes > 0 and metal_working_set_bytes > 0:
        limit = min(jetsam_available_bytes, metal_working_set_bytes)
    elif jetsam_available_bytes > 0 or metal_working_set_bytes > 0:
        limit = jetsam_available_bytes or metal_working_set_bytes
    else:
        limit = (physical_memory_bytes // 10) * 6
    est_kv = min(UINT64_MAX, eff_ctx * eff_kv)
    est_total = min(UINT64_MAX, min(UINT64_MAX, model_bytes + est_kv) + eff_headroom)
    return {
        "effective_limit_bytes": limit, "safety_headroom_bytes": eff_headroom,
        "estimated_kv_cache_bytes": est_kv, "estimated_model_bytes": model_bytes,
        "estimated_total_bytes": est_total, "fits_in_budget": limit > 0 and est_total <= limit,
    }


class TestIOSBuildScript(unittest.TestCase):
    def test_script_and_dry_run_guards(self) -> None:
        self.assertTrue(BUILD_SCRIPT.is_file())
        self.assertTrue(bool(BUILD_SCRIPT.stat().st_mode & stat.S_IXUSR))
        text = BUILD_SCRIPT.read_text(encoding="utf-8")
        self.assertEqual(text.splitlines()[0], "#!/usr/bin/env bash")
        self.assertIn("set -euo pipefail", text)
        self.assertEqual(subprocess.run(["bash", "-n", str(BUILD_SCRIPT)], cwd=REPO, text=True, capture_output=True).returncode, 0)
        for needle in ('find "${slice_build}/src" "${slice_build}/ggml/src"', "! -path '*/CMakeFiles/*'", "! -name 'libsandrune.a'", "libllama.a", "libggml.a", "libggml-base.a", "libggml-cpu.a", "libggml-metal.a", "libggml-blas.a", "! nm -gU", "_main$", "_info_compiler$"):
            self.assertIn(needle, text)
        res = subprocess.run([str(BUILD_SCRIPT), "--dry-run", "--deployment-target", "16.0"], cwd=REPO, text=True, capture_output=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        for needle in ("OS64", "SIMULATORARM64", "iphoneos", "iphonesimulator", "arm64-apple-ios16.0", "arm64-apple-ios16.0-simulator", "-DCMAKE_SYSTEM_NAME=iOS", "-DCMAKE_OSX_ARCHITECTURES=arm64", "-DGGML_METAL=ON", "-DGGML_VULKAN=OFF", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DBUILD_SHARED_LIBS=OFF", "sandrune_ios.mm", "libggml-blas.a", "libtool", "xcodebuild", "-create-xcframework", "Sandrune.xcframework"):
            self.assertIn(needle, res.stdout)
        for bad_args in (["--unknown-flag-xyz"], ["--dry-run", "--deployment-target", "16.0;rm"], ["--dry-run", "--deployment-target", "15.0"], ["--dry-run", "--deployment-target", "15.5"], ["--dry-run", "--deployment-target", "14.0"]):
            with self.subTest(args=bad_args):
                self.assertNotEqual(subprocess.run([str(BUILD_SCRIPT), *bad_args], cwd=REPO, text=True, capture_output=True).returncode, 0)


class TestIOSBridgeAndABISymmetry(unittest.TestCase):
    def test_c_header_bridge_swift_abi_and_guards(self) -> None:
        header, bridge = HEADER_FILE.read_text(encoding="utf-8"), BRIDGE_FILE.read_text(encoding="utf-8")
        swift, modulemap = ENGINE_SWIFT.read_text(encoding="utf-8"), MODULEMAP_FILE.read_text(encoding="utf-8")
        self.assertIn('header "sandrune_ios.h"', modulemap)
        self.assertIn("module Sandrune", modulemap)
        syms = ("sandrune_ios_ctx_t", "sandrune_ios_default_config", "sandrune_ios_memory_budget", "sandrune_ios_init", "sandrune_ios_generate", "sandrune_ios_free", "sandrune_ios_status_string", "SANDRUNE_IOS_ERR_OOM_HEADROOM")
        for sym in syms:
            self.assertIn(sym, header)
            self.assertIn(sym, bridge)
            if sym != "sandrune_ios_ctx_t":
                self.assertIn(sym, swift)
        for tok in ("<os/proc.h>", "os_proc_available_memory()", "TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR", "@available(iOS 16.0, *)", "NSProcessInfo", "physicalMemory", "recommendedMaxWorkingSetSize", "mparams.engram_path", "llama_n_batch(lctx)", "SANDRUNE_IOS_ERR_OOM_HEADROOM", "65536U", "try {", "catch (...)"):
            self.assertIn(tok, bridge)
        self.assertGreaterEqual(bridge.count("TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR"), 2)
        self.assertGreaterEqual(bridge.count("catch (...)"), 4)
        for bad in ("setenv(", "unsetenv("):
            self.assertNotIn(bad, bridge)
        init_body = bridge[bridge.index("sandrune_ios_init("):]
        self.assertLess(init_body.index("return SANDRUNE_IOS_ERR_OOM_HEADROOM;"), init_body.index("llama_model_load_from_file("))

    def test_swift_package_actor_and_posix_contracts(self) -> None:
        pkg, swift, tests_swift = PACKAGE_SWIFT.read_text(encoding="utf-8"), ENGINE_SWIFT.read_text(encoding="utf-8"), TESTS_SWIFT.read_text(encoding="utf-8")
        for tok in ("// swift-tools-version: 5.9", ".iOS(.v16)", ".binaryTarget(", 'name: "Sandrune"', 'path: "build/Sandrune.xcframework"', 'name: "SandruneKit"', 'name: "SandruneKitTests"', '.linkedLibrary("c++")', *(f'.linkedFramework("{fw}")' for fw in ("Foundation", "Metal", "MetalKit", "Accelerate"))):
            self.assertIn(tok, pkg)
        for tok in ("public actor SandruneEngine", "public enum SandruneError", "public func load(", "modelURL: URL", "contextSize: UInt32", "engramURL: URL?", "public func generate(", "prompt: String", "maxTokens: Int32", "public func availableMemoryBytes() async -> UInt64", "deinit {", "262_144", "UnsafeRawBufferPointer", "String(decoding:", "UTF8.self", "FileManager.default.fileExists", "engramPath: String?"):
            self.assertIn(tok, swift)
        self.assertNotIn("String(cString: buffer)", swift)
        for tok in ("XCTestCase", "testJetsamBudget", "testEngineLifecycle", "testViewModelClearsLoadedModelIDWhenReplacementLoadFails", "testImportLocalModelAcceptsValidGGUFMagicAndPopulatesCatalog", "testImportLocalModelRejectsInvalidGGUFMagicBytes", "testImportLocalModelRejectsPathTraversalAndBadFilenames"):
            self.assertIn(tok, tests_swift)
        state_swift = (IOS_DIR / "Sources/SandruneKit/UI/SandruneMobileState.swift").read_text(encoding="utf-8")
        mc = re.search(r"public\s+func\s+loadModel\b.*?catch\s*\{(?P<body>.*?)\}", state_swift, re.S)
        self.assertIsNotNone(mc)
        self.assertIn("loadedModelID = nil", mc.group("body") if mc else "")
        for tok in ("startAccessingSecurityScopedResource()", "stopAccessingSecurityScopedResource()", "validateGGUFMagic", "sanitizeImportedFilename", "stageImportedModel", "importLocalModel(from url: URL)", "importCopyHandler", "0x47, 0x47, 0x55, 0x46", "applicationSupportDirectory"):
            self.assertIn(tok, state_swift)
        app_swift = (IOS_DIR / "Sources/SandruneKit/UI/SandruneMobileAppView.swift").read_text(encoding="utf-8")
        for tok in ("#if canImport(UniformTypeIdentifiers)", "import UniformTypeIdentifiers", ".fileImporter(", "allowedContentTypes: [.data, .item]", "allowsMultipleSelection: false", '"Import GGUF"', "viewModel.importLocalModel(from:"):
            self.assertIn(tok, app_swift)
        loader = (REPO / "src/llama-model-loader.cpp").read_text(encoding="utf-8")
        pos = loader.find("posix_fadvise(")
        self.assertGreater(pos, 0)
        self.assertIn("#if defined(__linux__)", loader[max(0, pos - 1500):pos])
        engram = (REPO / "src/models/kyanite_engram_v2.hpp").read_text(encoding="utf-8")
        self.assertIn("defined(__APPLE__)", engram)
        for bad in ("posix_fadvise", "MAP_POPULATE"):
            self.assertNotIn(bad, engram)


class TestJetsamHeadroomMath(unittest.TestCase):
    def test_jetsam_budget_cases(self) -> None:
        gib, mib = 1024 ** 3, 1024 ** 2
        cases = (
            (dict(model_bytes=2 * gib, context_size=2048, kv_bytes_per_token=128 * 1024, safety_headroom_bytes=512 * mib, physical_memory_bytes=6 * gib, jetsam_available_bytes=3 * gib, metal_working_set_bytes=4 * gib),
             {"effective_limit_bytes": 3 * gib, "estimated_kv_cache_bytes": 256 * mib, "estimated_total_bytes": 2 * gib + 768 * mib, "fits_in_budget": True}),
            (dict(model_bytes=2 * gib + 256 * mib, context_size=2048, kv_bytes_per_token=128 * 1024, safety_headroom_bytes=512 * mib, physical_memory_bytes=6 * gib, jetsam_available_bytes=3 * gib, metal_working_set_bytes=3 * gib), {"fits_in_budget": True}),
            (dict(model_bytes=2 * gib + 256 * mib + 1, context_size=2048, kv_bytes_per_token=128 * 1024, safety_headroom_bytes=512 * mib, physical_memory_bytes=6 * gib, jetsam_available_bytes=3 * gib, metal_working_set_bytes=3 * gib), {"fits_in_budget": False}),
            (dict(model_bytes=gib, physical_memory_bytes=8 * gib, jetsam_available_bytes=0, metal_working_set_bytes=4 * gib), {"effective_limit_bytes": 4 * gib, "fits_in_budget": True}),
            (dict(model_bytes=gib, physical_memory_bytes=10 * gib, jetsam_available_bytes=0, metal_working_set_bytes=0), {"effective_limit_bytes": 6 * gib, "fits_in_budget": True}),
            (dict(model_bytes=UINT64_MAX - 1024, context_size=4096, kv_bytes_per_token=128 * 1024, safety_headroom_bytes=512 * mib, physical_memory_bytes=8 * gib, jetsam_available_bytes=4 * gib, metal_working_set_bytes=4 * gib), {"estimated_total_bytes": UINT64_MAX, "fits_in_budget": False}),
        )
        for kw, exp in cases:
            with self.subTest(model_bytes=kw["model_bytes"], jetsam=kw["jetsam_available_bytes"]):
                got = evaluate_jetsam_budget(**kw)
                for k, v in exp.items():
                    self.assertEqual(got[k], v)


class TestIOSWorkflowAndContracts(unittest.TestCase):
    def test_workflow_pins_and_ascii(self) -> None:
        wf = IOS_WORKFLOW.read_text(encoding="utf-8")
        self.assertRegex(wf, r"(?m)^permissions:\s*\n\s+contents:\s*read\b")
        self.assertNotIn("write-all", wf)
        self.assertRegex(wf, r"(?m)^\s*runs-on:.*macos-15\b")
        self.assertIn("bash -euo pipefail", wf)
        uses = re.findall(r"^\s*uses:\s*([^\s#]+)", wf, re.M)
        self.assertGreaterEqual(len(uses), 2)
        for ref in uses:
            self.assertRegex(ref, r"^[^@]+@[0-9a-f]{40}$")
        self.assertTrue("mobile/ios/**" in wf or ("mobile/ios/" in wf and "needs.changes.outputs.run == 'true'" in wf))
        self.assertTrue(".github/workflows/sandrune-ios.yml" in wf or r"\.github/workflows/sandrune-ios\.yml" in wf)
        for needle in ("build_xcframework.sh", "Sandrune.xcframework", "lipo -info", "swift package dump-package", "xcodebuild build-for-testing", "-scheme SandruneKit", "generic/platform=iOS Simulator", "xcrun simctl list devices available", "xcodebuild test", "python3 -m unittest -v tools/sandrune/test_ios_portability.py", "python3 -O -m unittest -v tools/sandrune/test_ios_portability.py"):
            self.assertIn(needle, wf)
        for path in (IOS_DIR / ".gitignore", HEADER_FILE, MODULEMAP_FILE, BRIDGE_FILE, BUILD_SCRIPT, PACKAGE_SWIFT, ENGINE_SWIFT, TESTS_SWIFT, IOS_WORKFLOW, Path(__file__).resolve()):
            self.assertEqual(len([b for b in path.read_bytes() if b >= 128]), 0, str(path.relative_to(REPO)))

    def test_thermal_gate_mutex_and_heat_wait(self) -> None:
        header = (IOS_DIR / "src/ThermalGate.hpp").read_text(encoding="utf-8")
        self.assertIn("std::mutex", header)
        self.assertIn("std::lock_guard<std::mutex>", header)
        bridge = BRIDGE_FILE.read_text(encoding="utf-8")
        body = bridge[bridge.index("int32_t sandrune_ios_heat_wait(void)"):][:1200]
        self.assertIn("return SANDRUNE_IOS_ERR_HEAT;", body)
        self.assertIn("heat_check(-1);", body)
        self.assertNotIn("return 0;\n    }\n}", body)
        cxx = shutil.which("clang++") or shutil.which("g++")
        if cxx is not None:
            test_cpp = IOS_DIR / "Tests/Native/thermal.cpp"
            with tempfile.TemporaryDirectory() as td:
                exe, tsan_exe = Path(td) / "thermal_test", Path(td) / "thermal_test_tsan"
                self.assertEqual(subprocess.run([cxx, "-std=c++17", "-pthread", "-Wall", "-Wextra", str(test_cpp), "-o", str(exe)], capture_output=True, text=True).returncode, 0)
                self.assertEqual(subprocess.run([str(exe)], capture_output=True, text=True).returncode, 0)
                if subprocess.run([cxx, "-std=c++17", "-O1", "-g", "-fsanitize=thread", "-pthread", str(test_cpp), "-o", str(tsan_exe)], capture_output=True, text=True).returncode == 0:
                    setarch = shutil.which("setarch")
                    cmd = [setarch, os.uname().machine, "-R", str(tsan_exe)] if (setarch and hasattr(os, "uname") and sys.platform == "linux") else [str(tsan_exe)]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertEqual(res.returncode, 0, f"TSan failed:\n{res.stdout}\n{res.stderr}")

    def test_mesh_ssrf_and_portability_contracts(self) -> None:
        vec_path = REPO / "tests/mesh_ssrf_vectors.json"
        raw_vec = vec_path.read_bytes()
        self.assertFalse(any(b >= 128 for b in raw_vec))
        vectors = json.loads(raw_vec.decode("utf-8"))
        for key, minimum in (("allowed_hosts", 10), ("rejected_hosts", 15), ("peer_ids", 4), ("http_framing_rejected", 4)):
            self.assertGreaterEqual(len(vectors[key]), minimum)
        mesh_swift = (IOS_DIR / "Sources/SandruneKit/Mesh/SandruneMesh.swift").read_text(encoding="utf-8")
        self.assertNotIn("0xcbf29ce484222325", mesh_swift)
        for tok in ("SandruneChunkStreamDelegate", "private static func sha256Bytes(", '"%"', "validateHTTPRequestFraming(", "public init(from decoder: Decoder) throws", "private enum CodingKeys: String, CodingKey", "let c = try decoder.container(keyedBy: CodingKeys.self)", "try c.decode(String.self, forKey: .host)", "decodeIfPresent(Bool.self, forKey: .rpcActive) ?? false", "decodeIfPresent(Bool.self, forKey: .rdmaCapable) ?? false", "decodeIfPresent(Int.self, forKey: .beaconPort)", "decodeIfPresent(Double.self, forKey: .thermalC)", 'public static let nodeServiceType = "_sandrune-node._tcp"', "_sandrune-node._tcp"):
            self.assertIn(tok, mesh_swift)
        self.assertGreaterEqual(mesh_swift.count("decodeIfPresent"), 10)
        self.assertLess(mesh_swift.index("try SandruneMeshValidator.validateHTTPRequestFraming("), mesh_swift.index('var reqText = "\\(method) \\(path) HTTP/1.1'))
        probe = mesh_swift[mesh_swift.index("static func probeNodeManifest"):]
        probe = probe[:probe.index("static func", 20)]
        for tok in ("streamBoundedBytes(session: session, request: req, maxBytes: 262_144)", "262_144", "SandruneRemoteChatClient.sendPinnedHTTPSRequest(", "pinnedIP: resolved.pinnedIP", "sniHost: resolved.canonicalHost", "canImport(Network)", "canImport(Security)"):
            self.assertIn(tok, probe)
        for bad in ("try await session.data(for:", "try? await session.data(for:"):
            self.assertNotIn(bad, probe)
        fn = mesh_swift[mesh_swift.index("static func sendPinnedHTTPSRequest("):]
        fn = fn[:fn.index("\n    static func", 20)] if "\n    static func" in fn[20:] else fn[:4000]
        for tok in ("NWConnection(", "sniHost.withCString", "sec_protocol_options_set_tls_server_name"):
            self.assertIn(tok, fn)
        gen_idx = mesh_swift.index("guard peer.role != .clientOnly else {")
        self.assertIn("throw SandruneMeshError.peerUnavailable(\"client-only node:", mesh_swift[gen_idx:gen_idx + 220])
        self.assertIn("meshPeers.filter { $0.role != .clientOnly }", (IOS_DIR / "Sources/SandruneKit/UI/SandruneMobileState.swift").read_text(encoding="utf-8"))
        tests_swift = TESTS_SWIFT.read_text(encoding="utf-8")
        for tok in ("validateHTTPRequestFraming", "fe80::1%eth0", *(c["expected"] for c in vectors["peer_ids"][:2])):
            self.assertIn(tok, tests_swift)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
