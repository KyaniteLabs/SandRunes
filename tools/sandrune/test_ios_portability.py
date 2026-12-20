#!/usr/bin/env python3
"""Host-side portability and contract verification tests for Sandrune iOS/iPadOS support."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
IOS_DIR = REPO / "mobile" / "ios"
BUILD_SCRIPT = IOS_DIR / "build_xcframework.sh"
HEADER_FILE = IOS_DIR / "include" / "sandrune_ios.h"
MODULEMAP_FILE = IOS_DIR / "include" / "module.modulemap"
BRIDGE_FILE = IOS_DIR / "src" / "sandrune_ios.mm"
PACKAGE_SWIFT = IOS_DIR / "Package.swift"
ENGINE_SWIFT = IOS_DIR / "Sources" / "SandruneKit" / "SandruneEngine.swift"
TESTS_SWIFT = IOS_DIR / "Tests" / "SandruneKitTests" / "SandruneKitTests.swift"
IOS_WORKFLOW = REPO / ".github" / "workflows" / "sandrune-ios.yml"
MODEL_LOADER_CPP = REPO / "src" / "llama-model-loader.cpp"
ENGRAM_V2_HPP = REPO / "src" / "models" / "kyanite_engram_v2.hpp"

UINT64_MAX = (1 << 64) - 1
DEFAULT_SAFETY_HEADROOM_BYTES = 512 * 1024 * 1024
DEFAULT_CONTEXT_SIZE = 2048
DEFAULT_KV_BYTES_PER_TOKEN = 131072


def sat_add_u64(a: int, b: int) -> int:
    res = a + b
    return UINT64_MAX if res > UINT64_MAX else res


def sat_mul_u64(a: int, b: int) -> int:
    res = a * b
    return UINT64_MAX if res > UINT64_MAX else res


def evaluate_jetsam_budget(
    *,
    model_bytes: int,
    context_size: int = DEFAULT_CONTEXT_SIZE,
    kv_bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
    safety_headroom_bytes: int = DEFAULT_SAFETY_HEADROOM_BYTES,
    physical_memory_bytes: int,
    jetsam_available_bytes: int,
    metal_working_set_bytes: int,
) -> dict[str, int | bool]:
    """Reference model matching sandrune_ios.mm and SandruneMemoryBudget.evaluate."""
    eff_ctx = DEFAULT_CONTEXT_SIZE if context_size == 0 else context_size
    eff_kv = DEFAULT_KV_BYTES_PER_TOKEN if kv_bytes_per_token == 0 else kv_bytes_per_token
    eff_headroom = (
        DEFAULT_SAFETY_HEADROOM_BYTES if safety_headroom_bytes == 0 else safety_headroom_bytes
    )

    if jetsam_available_bytes > 0 and metal_working_set_bytes > 0:
        effective_limit = min(jetsam_available_bytes, metal_working_set_bytes)
    elif jetsam_available_bytes > 0:
        effective_limit = jetsam_available_bytes
    elif metal_working_set_bytes > 0:
        effective_limit = metal_working_set_bytes
    else:
        effective_limit = (physical_memory_bytes // 10) * 6

    est_kv = sat_mul_u64(eff_ctx, eff_kv)
    est_total = sat_add_u64(sat_add_u64(model_bytes, est_kv), eff_headroom)
    fits = effective_limit > 0 and est_total <= effective_limit

    return {
        "effective_limit_bytes": effective_limit,
        "safety_headroom_bytes": eff_headroom,
        "estimated_kv_cache_bytes": est_kv,
        "estimated_model_bytes": model_bytes,
        "estimated_total_bytes": est_total,
        "fits_in_budget": fits,
    }


class TestIOSBuildScript(unittest.TestCase):
    def test_script_exists_executable_and_strict_bash(self) -> None:
        self.assertTrue(BUILD_SCRIPT.is_file(), f"Missing {BUILD_SCRIPT}")
        mode = BUILD_SCRIPT.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), "build_xcframework.sh must be executable")
        text = BUILD_SCRIPT.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertGreaterEqual(len(lines), 2)
        self.assertEqual(lines[0], "#!/usr/bin/env bash")
        self.assertIn("set -euo pipefail", text)

        syntax = subprocess.run(
            ["bash", "-n", str(BUILD_SCRIPT)],
            cwd=REPO,
            text=True,
            capture_output=True,
        )
        self.assertEqual(syntax.returncode, 0, f"bash -n failed: {syntax.stderr}")

    def test_dry_run_emits_both_slices_and_required_flags(self) -> None:
        res = subprocess.run(
            [str(BUILD_SCRIPT), "--dry-run", "--deployment-target", "16.0"],
            cwd=REPO,
            text=True,
            capture_output=True,
        )
        self.assertEqual(res.returncode, 0, f"--dry-run failed: {res.stderr}")
        out = res.stdout

        for needle in (
            "OS64",
            "SIMULATORARM64",
            "iphoneos",
            "iphonesimulator",
            "arm64-apple-ios16.0",
            "arm64-apple-ios16.0-simulator",
            "-DCMAKE_SYSTEM_NAME=iOS",
            "-DCMAKE_OSX_ARCHITECTURES=arm64",
            "-DGGML_METAL=ON",
            "-DGGML_VULKAN=OFF",
            "-DGGML_METAL_EMBED_LIBRARY=ON",
            "-DBUILD_SHARED_LIBS=OFF",
            "sandrune_ios.mm",
            "libggml-blas.a",
            "libtool",
            "xcodebuild",
            "-create-xcframework",
            "Sandrune.xcframework",
        ):
            self.assertIn(needle, out, f"Missing expected dry-run token: {needle}")

    def test_build_script_scopes_static_libs_and_blocks_cmake_main_symbols(self) -> None:
        text = BUILD_SCRIPT.read_text(encoding="utf-8")
        for needle in (
            'find "${slice_build}/src" "${slice_build}/ggml/src"',
            "! -path '*/CMakeFiles/*'",
            "! -name 'libsandrune.a'",
            "libllama.a",
            "libggml.a",
            "libggml-base.a",
            "libggml-cpu.a",
            "libggml-metal.a",
            "libggml-blas.a",
            "! nm -gU",
            "_main$",
            "_info_compiler$",
        ):
            self.assertIn(needle, text, f"Missing expected build_xcframework.sh guard: {needle}")

    def test_unknown_flag_fails_closed(self) -> None:
        res = subprocess.run(
            [str(BUILD_SCRIPT), "--unknown-flag-xyz"],
            cwd=REPO,
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(res.returncode, 0, "Unknown option must exit non-zero")

    def test_invalid_deployment_target_fails_closed(self) -> None:
        for bad_target in ("16.0;rm", "15.0", "15.5", "14.0"):
            res = subprocess.run(
                [str(BUILD_SCRIPT), "--dry-run", "--deployment-target", bad_target],
                cwd=REPO,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(
                res.returncode,
                0,
                f"Deployment target {bad_target!r} must fail closed",
            )


class TestIOSBridgeAndABISymmetry(unittest.TestCase):
    def test_c_header_bridge_and_swift_abi_symmetry(self) -> None:
        header = HEADER_FILE.read_text(encoding="utf-8")
        bridge = BRIDGE_FILE.read_text(encoding="utf-8")
        swift = ENGINE_SWIFT.read_text(encoding="utf-8")
        modulemap = MODULEMAP_FILE.read_text(encoding="utf-8")

        self.assertIn('header "sandrune_ios.h"', modulemap)
        self.assertIn("module Sandrune", modulemap)

        required_c_symbols = (
            "sandrune_ios_ctx_t",
            "sandrune_ios_default_config",
            "sandrune_ios_memory_budget",
            "sandrune_ios_init",
            "sandrune_ios_generate",
            "sandrune_ios_free",
            "sandrune_ios_status_string",
            "SANDRUNE_IOS_ERR_OOM_HEADROOM",
        )
        for sym in required_c_symbols:
            self.assertIn(sym, header, f"Missing {sym} in sandrune_ios.h")
            self.assertIn(sym, bridge, f"Missing {sym} in sandrune_ios.mm")

        for sym in (
            "sandrune_ios_default_config",
            "sandrune_ios_memory_budget",
            "sandrune_ios_init",
            "sandrune_ios_generate",
            "sandrune_ios_free",
            "sandrune_ios_status_string",
            "SANDRUNE_IOS_ERR_OOM_HEADROOM",
        ):
            self.assertIn(sym, swift, f"Missing C ABI binding {sym} in SandruneEngine.swift")

    def test_jetsam_guard_runs_before_model_load(self) -> None:
        bridge = BRIDGE_FILE.read_text(encoding="utf-8")
        for token in (
            "<os/proc.h>",
            "os_proc_available_memory()",
            "TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR",
            "@available(iOS 16.0, *)",
            "NSProcessInfo",
            "physicalMemory",
            "recommendedMaxWorkingSetSize",
            "mparams.engram_path",
            "llama_n_batch(lctx)",
            "SANDRUNE_IOS_ERR_OOM_HEADROOM",
            "65536U",
            "try {",
            "catch (...)",
        ):
            self.assertIn(token, bridge, f"Missing Jetsam/Metal/Engram/ABI token in bridge: {token}")

        self.assertGreaterEqual(
            bridge.count("TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR"),
            2,
            "Both <os/proc.h> include and os_proc_available_memory() call must exclude Simulator",
        )
        self.assertGreaterEqual(
            bridge.count("catch (...)"),
            4,
            "All 4 throwing extern C entrypoints (memory_budget, init, generate, free) must catch C++ exceptions",
        )
        self.assertNotIn("setenv(", bridge, "iOS bridge must pass engram_path via llama_model_params, never setenv()")
        self.assertNotIn("unsetenv(", bridge, "iOS bridge must pass engram_path via llama_model_params, never unsetenv()")

        init_idx = bridge.index("sandrune_ios_init(")
        init_body = bridge[init_idx:]
        oom_idx = init_body.index("return SANDRUNE_IOS_ERR_OOM_HEADROOM;")
        load_idx = init_body.index("llama_model_load_from_file(")
        self.assertLess(
            oom_idx,
            load_idx,
            "Jetsam OOM headroom guard MUST execute before llama_model_load_from_file",
        )

    def test_swift_package_and_actor_contracts(self) -> None:
        pkg = PACKAGE_SWIFT.read_text(encoding="utf-8")
        self.assertIn("// swift-tools-version: 5.9", pkg)
        self.assertIn(".iOS(.v16)", pkg)
        self.assertIn('.binaryTarget(', pkg)
        self.assertIn('name: "Sandrune"', pkg)
        self.assertIn('path: "build/Sandrune.xcframework"', pkg)
        self.assertIn('name: "SandruneKit"', pkg)
        self.assertIn('name: "SandruneKitTests"', pkg)
        for fw in ("Foundation", "Metal", "MetalKit", "Accelerate"):
            self.assertIn(f'.linkedFramework("{fw}")', pkg)
        self.assertIn('.linkedLibrary("c++")', pkg)

        swift = ENGINE_SWIFT.read_text(encoding="utf-8")
        for token in (
            "public actor SandruneEngine",
            "public enum SandruneError",
            "public func load(",
            "modelURL: URL",
            "contextSize: UInt32",
            "engramURL: URL?",
            "public func generate(",
            "prompt: String",
            "maxTokens: Int32",
            "public func availableMemoryBytes() async -> UInt64",
            "deinit {",
            "262_144",
            "UnsafeRawBufferPointer",
            "String(decoding:",
            "UTF8.self",
            "FileManager.default.fileExists",
            "engramPath: String?",
        ):
            self.assertIn(token, swift, f"Missing Swift API contract token: {token}")
        self.assertNotIn(
            "String(cString: buffer)",
            swift,
            "generateText must decode exact byte count via UTF8, not NUL-truncated String(cString:)",
        )

        tests_swift = TESTS_SWIFT.read_text(encoding="utf-8")
        self.assertIn("XCTestCase", tests_swift)
        self.assertIn("testJetsamBudget", tests_swift)
        self.assertIn("testEngineLifecycle", tests_swift)
        self.assertIn("testViewModelClearsLoadedModelIDWhenReplacementLoadFails", tests_swift)
        self.assertIn("testImportLocalModelAcceptsValidGGUFMagicAndPopulatesCatalog", tests_swift)
        self.assertIn("testImportLocalModelRejectsInvalidGGUFMagicBytes", tests_swift)
        self.assertIn("testImportLocalModelRejectsPathTraversalAndBadFilenames", tests_swift)

        state_swift = (IOS_DIR / "Sources" / "SandruneKit" / "UI" / "SandruneMobileState.swift").read_text(
            encoding="utf-8"
        )
        m_load_catch = re.search(
            r"public\s+func\s+loadModel\b.*?catch\s*\{(?P<catch_body>.*?)\}",
            state_swift,
            re.S,
        )
        self.assertIsNotNone(m_load_catch, "Missing catch block in SandruneMobileState.swift loadModel")
        self.assertIn(
            "loadedModelID = nil",
            m_load_catch.group("catch_body") if m_load_catch is not None else "",
            "loadModel catch block must clear loadedModelID = nil after failed replacement load",
        )

        for tok in (
            "startAccessingSecurityScopedResource()",
            "stopAccessingSecurityScopedResource()",
            "validateGGUFMagic",
            "sanitizeImportedFilename",
            "stageImportedModel",
            "importLocalModel(from url: URL)",
            "importCopyHandler",
            "0x47, 0x47, 0x55, 0x46",
            "applicationSupportDirectory",
        ):
            self.assertIn(tok, state_swift, f"Missing iOS file-import contract token in SandruneMobileState.swift: {tok}")

        app_swift = (IOS_DIR / "Sources" / "SandruneKit" / "UI" / "SandruneMobileAppView.swift").read_text(
            encoding="utf-8"
        )
        for tok in (
            "#if canImport(UniformTypeIdentifiers)",
            "import UniformTypeIdentifiers",
            ".fileImporter(",
            "allowedContentTypes: [.data, .item]",
            "allowsMultipleSelection: false",
            '"Import GGUF"',
            "viewModel.importLocalModel(from:",
        ):
            self.assertIn(tok, app_swift, f"Missing iOS fileImporter token in SandruneMobileAppView.swift: {tok}")

    def test_ios_posix_compatibility_guards(self) -> None:
        loader = MODEL_LOADER_CPP.read_text(encoding="utf-8")
        fadvise_pos = loader.find("posix_fadvise(")
        self.assertGreater(fadvise_pos, 0)
        preceding = loader[max(0, fadvise_pos - 1500) : fadvise_pos]
        self.assertIn("#if defined(__linux__)", preceding)

        engram = ENGRAM_V2_HPP.read_text(encoding="utf-8")
        self.assertIn("defined(__APPLE__)", engram)
        self.assertNotIn("posix_fadvise", engram)
        self.assertNotIn("MAP_POPULATE", engram)


class TestJetsamHeadroomMath(unittest.TestCase):
    def test_fits_inside_jetsam_and_metal_cap(self) -> None:
        gib = 1024 * 1024 * 1024
        mib = 1024 * 1024
        res = evaluate_jetsam_budget(
            model_bytes=2 * gib,
            context_size=2048,
            kv_bytes_per_token=128 * 1024,
            safety_headroom_bytes=512 * mib,
            physical_memory_bytes=6 * gib,
            jetsam_available_bytes=3 * gib,
            metal_working_set_bytes=4 * gib,
        )
        self.assertEqual(res["effective_limit_bytes"], 3 * gib)
        self.assertEqual(res["estimated_kv_cache_bytes"], 256 * mib)
        self.assertEqual(res["estimated_total_bytes"], 2 * gib + 768 * mib)
        self.assertTrue(res["fits_in_budget"])

    def test_exact_boundary_fits_and_one_byte_over_rejects(self) -> None:
        gib = 1024 * 1024 * 1024
        mib = 1024 * 1024
        exact = evaluate_jetsam_budget(
            model_bytes=2 * gib + 256 * mib,
            context_size=2048,
            kv_bytes_per_token=128 * 1024,
            safety_headroom_bytes=512 * mib,
            physical_memory_bytes=6 * gib,
            jetsam_available_bytes=3 * gib,
            metal_working_set_bytes=3 * gib,
        )
        self.assertTrue(exact["fits_in_budget"])

        over = evaluate_jetsam_budget(
            model_bytes=2 * gib + 256 * mib + 1,
            context_size=2048,
            kv_bytes_per_token=128 * 1024,
            safety_headroom_bytes=512 * mib,
            physical_memory_bytes=6 * gib,
            jetsam_available_bytes=3 * gib,
            metal_working_set_bytes=3 * gib,
        )
        self.assertFalse(over["fits_in_budget"])

    def test_simulator_zero_jetsam_falls_back_cleanly(self) -> None:
        gib = 1024 * 1024 * 1024
        metal_fb = evaluate_jetsam_budget(
            model_bytes=gib,
            physical_memory_bytes=8 * gib,
            jetsam_available_bytes=0,
            metal_working_set_bytes=4 * gib,
        )
        self.assertEqual(metal_fb["effective_limit_bytes"], 4 * gib)
        self.assertTrue(metal_fb["fits_in_budget"])

        phys_fb = evaluate_jetsam_budget(
            model_bytes=gib,
            physical_memory_bytes=10 * gib,
            jetsam_available_bytes=0,
            metal_working_set_bytes=0,
        )
        self.assertEqual(phys_fb["effective_limit_bytes"], 6 * gib)
        self.assertTrue(phys_fb["fits_in_budget"])

    def test_uint64_overflow_saturates_and_never_bypasses_guard(self) -> None:
        gib = 1024 * 1024 * 1024
        res = evaluate_jetsam_budget(
            model_bytes=UINT64_MAX - 1024,
            context_size=4096,
            kv_bytes_per_token=128 * 1024,
            safety_headroom_bytes=512 * 1024 * 1024,
            physical_memory_bytes=8 * gib,
            jetsam_available_bytes=4 * gib,
            metal_working_set_bytes=4 * gib,
        )
        self.assertEqual(res["estimated_total_bytes"], UINT64_MAX)
        self.assertFalse(res["fits_in_budget"])


class TestIOSWorkflowSupplyChainAndASCII(unittest.TestCase):
    def test_workflow_permissions_pins_and_fail_closed_steps(self) -> None:
        wf = IOS_WORKFLOW.read_text(encoding="utf-8")

        self.assertRegex(wf, r"(?m)^permissions:\s*\n\s+contents:\s*read\b")
        self.assertNotIn("write-all", wf)
        self.assertIn("runs-on: macos-15", wf)
        self.assertIn("bash -euo pipefail", wf)

        uses_refs = re.findall(r"^\s*uses:\s*([^\s#]+)", wf, re.M)
        self.assertGreaterEqual(len(uses_refs), 2, "Expected pinned checkout and setup-python")
        sha_pat = re.compile(r"^[^@]+@[0-9a-f]{40}$")
        for ref in uses_refs:
            self.assertRegex(ref, sha_pat, f"Action reference is not 40-char SHA-pinned: {ref}")

        for needle in (
            "mobile/ios/**",
            ".github/workflows/sandrune-ios.yml",
            "build_xcframework.sh",
            "Sandrune.xcframework",
            "lipo -info",
            "swift package dump-package",
            "xcodebuild build-for-testing",
            "-scheme SandruneKit",
            "generic/platform=iOS Simulator",
            "xcrun simctl list devices available",
            "xcodebuild test",
            "python3 -m unittest -v tools/sandrune/test_ios_portability.py",
            "python3 -O -m unittest -v tools/sandrune/test_ios_portability.py",
        ):
            self.assertIn(needle, wf, f"Missing expected workflow step/check: {needle}")

    def test_all_ios_deliverables_are_strictly_ascii(self) -> None:
        files = [
            IOS_DIR / ".gitignore",
            HEADER_FILE,
            MODULEMAP_FILE,
            BRIDGE_FILE,
            BUILD_SCRIPT,
            PACKAGE_SWIFT,
            ENGINE_SWIFT,
            TESTS_SWIFT,
            IOS_WORKFLOW,
            Path(__file__).resolve(),
        ]
        for path in files:
            raw = path.read_bytes()
            non_ascii = [b for b in raw if b >= 128]
            self.assertEqual(
                len(non_ascii),
                0,
                f"Non-ASCII byte(s) found in {path.relative_to(REPO)}",
            )

    def test_thermal_gate_mutex_and_native_stress_test(self) -> None:
        import shutil
        import sys
        import tempfile

        header = (IOS_DIR / "src" / "ThermalGate.hpp").read_text(encoding="utf-8")
        self.assertIn("std::mutex", header)
        self.assertIn("std::lock_guard<std::mutex>", header)
        cxx = shutil.which("clang++") or shutil.which("g++")
        if cxx is not None:
            test_cpp = IOS_DIR / "Tests" / "Native" / "thermal.cpp"
            with tempfile.TemporaryDirectory() as td:
                exe = Path(td) / "thermal_test"
                res = subprocess.run(
                    [cxx, "-std=c++17", "-pthread", "-Wall", "-Wextra", str(test_cpp), "-o", str(exe)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                run_res = subprocess.run([str(exe)], capture_output=True, text=True)
                self.assertEqual(run_res.returncode, 0, run_res.stderr)
                tsan_exe = Path(td) / "thermal_test_tsan"
                tsan_res = subprocess.run(
                    [cxx, "-std=c++17", "-O1", "-g", "-fsanitize=thread", "-pthread", str(test_cpp), "-o", str(tsan_exe)],
                    capture_output=True,
                    text=True,
                )
                if tsan_res.returncode == 0:
                    setarch = shutil.which("setarch")
                    run_cmd = [setarch, os.uname().machine, "-R", str(tsan_exe)] if (setarch and hasattr(os, "uname") and sys.platform == "linux") else [str(tsan_exe)]
                    tsan_run = subprocess.run(run_cmd, capture_output=True, text=True)
                    self.assertEqual(tsan_run.returncode, 0, f"TSan failed:\n{tsan_run.stdout}\n{tsan_run.stderr}")

    def test_mesh_ssrf_vectors_and_swift_parity_guards(self) -> None:
        import json

        vec_path = REPO / "tests" / "mesh_ssrf_vectors.json"
        self.assertTrue(vec_path.is_file(), f"Missing shared vectors: {vec_path}")
        raw_vec = vec_path.read_bytes()
        self.assertFalse(any(b >= 128 for b in raw_vec), "mesh_ssrf_vectors.json must be strict ASCII")
        vectors = json.loads(raw_vec.decode("utf-8"))
        self.assertGreaterEqual(len(vectors["allowed_hosts"]), 10)
        self.assertGreaterEqual(len(vectors["rejected_hosts"]), 15)
        self.assertGreaterEqual(len(vectors["peer_ids"]), 4)
        self.assertGreaterEqual(len(vectors["http_framing_rejected"]), 4)

        mesh_swift = (IOS_DIR / "Sources" / "SandruneKit" / "Mesh" / "SandruneMesh.swift").read_text(encoding="utf-8")
        self.assertNotIn("0xcbf29ce484222325", mesh_swift, "FNV-1a fallback must be removed")
        self.assertIn("private static func sha256Bytes(", mesh_swift)
        self.assertIn('"%"', mesh_swift)
        self.assertIn("validateHTTPRequestFraming(", mesh_swift)
        guard_idx = mesh_swift.index("try SandruneMeshValidator.validateHTTPRequestFraming(")
        interp_idx = mesh_swift.index('var reqText = "\\(method) \\(path) HTTP/1.1')
        self.assertLess(guard_idx, interp_idx)

        tests_swift = TESTS_SWIFT.read_text(encoding="utf-8")
        self.assertIn("validateHTTPRequestFraming", tests_swift)
        self.assertIn("fe80::1%eth0", tests_swift)
        for case in vectors["peer_ids"][:2]:
            self.assertIn(case["expected"], tests_swift)

    def test_heat_wait_fails_closed_on_exception(self) -> None:
        bridge = BRIDGE_FILE.read_text(encoding="utf-8")
        idx = bridge.index("int32_t sandrune_ios_heat_wait(void)")
        body = bridge[idx : idx + 1200]
        self.assertIn("return SANDRUNE_IOS_ERR_HEAT;", body)
        self.assertIn("heat_check(-1);", body)
        self.assertNotIn("return 0;\n    }\n}", body)


class TestIOSMeshPortabilityContracts(unittest.TestCase):
    """Mesh client portability: forward-compatible decode, streamed manifest cap, SNI pinning, roles."""

    def _mesh_swift(self) -> str:
        return (IOS_DIR / "Sources" / "SandruneKit" / "Mesh" / "SandruneMesh.swift").read_text(encoding="utf-8")

    def test_manifest_forward_compatible_decode(self) -> None:
        mesh_swift = self._mesh_swift()
        self.assertIn("public init(from decoder: Decoder) throws", mesh_swift)
        self.assertIn("private enum CodingKeys: String, CodingKey", mesh_swift)
        self.assertIn("let c = try decoder.container(keyedBy: CodingKeys.self)", mesh_swift)
        # New optional manifest fields must decode with defaults instead of failing the whole manifest.
        self.assertGreaterEqual(mesh_swift.count("decodeIfPresent"), 10)
        for token in (
            "try c.decode(String.self, forKey: .host)",
            "decodeIfPresent(Bool.self, forKey: .rpcActive) ?? false",
            "decodeIfPresent(Bool.self, forKey: .rdmaCapable) ?? false",
            "decodeIfPresent(Int.self, forKey: .beaconPort)",
            "decodeIfPresent(Double.self, forKey: .thermalC)",
        ):
            self.assertIn(token, mesh_swift)

    def test_probe_node_manifest_streams_under_cap_and_pins_sni(self) -> None:
        mesh_swift = self._mesh_swift()
        start = mesh_swift.index("static func probeNodeManifest")
        probe = mesh_swift[start:]
        probe = probe[: probe.index("static func", 20)]
        # Streams bytes incrementally against a 256 KiB cap instead of buffering session.data(for:).
        self.assertIn("session.bytes(for: req)", probe)
        self.assertIn("262_144", probe)
        self.assertNotIn("try await session.data(for:", probe)
        self.assertNotIn("try? await session.data(for:", probe)
        # Hostname HTTPS uses NWConnection with TLS SNI pinned to the canonical host.
        self.assertIn("SandruneRemoteChatClient.sendPinnedHTTPSRequest(", probe)
        self.assertIn("pinnedIP: resolved.pinnedIP", probe)
        self.assertIn("sniHost: resolved.canonicalHost", probe)
        self.assertIn("canImport(Network)", probe)
        self.assertIn("canImport(Security)", probe)

    def test_send_pinned_https_request_uses_nwconnection_sni(self) -> None:
        mesh_swift = self._mesh_swift()
        start = mesh_swift.index("static func sendPinnedHTTPSRequest(")
        fn = mesh_swift[start:]
        fn = fn[: fn.index("\n    static func", 20)] if "\n    static func" in fn[20:] else fn[:4000]
        self.assertIn("NWConnection(", fn)
        self.assertIn("sniHost.withCString", fn)
        self.assertIn("sec_protocol_options_set_tls_server_name", fn)

    def test_node_beacon_browsing_and_client_only_exclusion(self) -> None:
        mesh_swift = self._mesh_swift()
        self.assertIn('public static let nodeServiceType = "_sandrune-node._tcp"', mesh_swift)
        self.assertIn("_sandrune-node._tcp", mesh_swift)
        # generate() refuses client-only nodes before opening any socket.
        gen_idx = mesh_swift.index("guard peer.role != .clientOnly else {")
        self.assertIn("throw SandruneMeshError.peerUnavailable(\"client-only node:", mesh_swift[gen_idx : gen_idx + 220])
        state_swift = (IOS_DIR / "Sources" / "SandruneKit" / "UI" / "SandruneMobileState.swift").read_text(
            encoding="utf-8"
        )
        self.assertIn("meshPeers.filter { $0.role != .clientOnly }", state_swift)


if __name__ == "__main__":
    # Honor PYTHONDONTWRITEBYTECODE cleanly when run directly.
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
