#!/usr/bin/env python3
"""Deterministic structural, parity, and hygiene tests for SandRunes v4.1 Mobile GUIs."""

from __future__ import annotations

import os
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MOBILE_DIR = REPO / "mobile"
IOS_DIR = MOBILE_DIR / "ios"
ANDROID_DIR = MOBILE_DIR / "android"

IOS_UI_DIR = IOS_DIR / "Sources" / "SandruneKit" / "UI"
ANDROID_UI_DIR = ANDROID_DIR / "kotlin" / "tech" / "kyanitelabs" / "sandrune" / "ui"

IOS_REQUIRED_FILES = [
    IOS_UI_DIR / "SilicaTheme.swift",
    IOS_UI_DIR / "ChladniWaveView.swift",
    IOS_UI_DIR / "SiliconRoofGaugeView.swift",
    IOS_UI_DIR / "SandruneMobileState.swift",
    IOS_UI_DIR / "SandruneMobileAppView.swift",
]

ANDROID_REQUIRED_FILES = [
    ANDROID_UI_DIR / "SilicaTheme.kt",
    ANDROID_UI_DIR / "LocalSpeechDictation.kt",
    ANDROID_UI_DIR / "ChladniWaveCanvas.kt",
    ANDROID_UI_DIR / "SiliconRoofGauge.kt",
    ANDROID_UI_DIR / "SandruneMobileState.kt",
    ANDROID_UI_DIR / "SandruneMobileApp.kt",
]

SHARED_SILICA_HEX_TOKENS = {
    "dark_background": "#0E1013",
    "dark_surface": "#15181E",
    "light_background": "#F6F4EF",
    "light_surface": "#FFFFFF",
    "dark_copper_accent": "#D48454",
    "light_copper_accent": "#B25E31",
    "dark_emerald_roof": "#39B980",
    "light_emerald_roof": "#167F53",
    "slc_amber": "#E2A441",
}

BANNED_CODENAME_TERMS = (
    "elder futhark",
    "rune cast",
    "runestone",
    "sandstorm",
    "arcane",
    "grimoire",
    "sorcery",
    "enchanted",
    "mystic",
    "alchemy",
    "mana pool",
)


def check_balanced_delimiters(source: str, *, is_swift: bool = False) -> list[str]:
    """Verify balanced {}, (), [] while skipping comments and string literals."""
    errors: list[str] = []
    stack: list[tuple[str, int]] = []
    matching = {"}": "{", ")": "(", "]": "["}
    i = 0
    n = len(source)
    line = 1
    block_comment_depth = 0

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "\n":
            line += 1
            i += 1
            continue

        if block_comment_depth > 0:
            if ch == "/" and nxt == "*":
                block_comment_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_comment_depth -= 1
                i += 2
            else:
                i += 1
            continue

        # Single-line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Multi-line comment (Swift and Kotlin support nested block comments)
        if ch == "/" and nxt == "*":
            block_comment_depth = 1
            i += 2
            continue

        # Triple-quoted raw string literal
        if source[i : i + 3] == '"""':
            i += 3
            while i < n:
                if source[i] == "\n":
                    line += 1
                if source[i : i + 3] == '"""':
                    i += 3
                    break
                i += 1
            continue

        # Double-quoted string literal (handles escapes and Swift \(...) interpolations)
        if ch == '"':
            i += 1
            while i < n:
                sc = source[i]
                if sc == "\n":
                    line += 1
                    i += 1
                    break
                if sc == "\\":
                    if is_swift and i + 1 < n and source[i + 1] == "(":
                        # Skip balanced Swift interpolation expression inside string
                        i += 2
                        interp_depth = 1
                        while i < n and interp_depth > 0:
                            ic = source[i]
                            if ic == "\n":
                                line += 1
                            elif ic == '"':
                                i += 1
                                while i < n and source[i] != '"':
                                    if source[i] == "\\":
                                        i += 2
                                    else:
                                        i += 1
                            elif ic == "(":
                                interp_depth += 1
                            elif ic == ")":
                                interp_depth -= 1
                            i += 1
                        continue
                    i += 2
                    continue
                if sc == '"':
                    i += 1
                    break
                i += 1
            continue

        # Single-quoted char literal in Kotlin
        if not is_swift and ch == "'":
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == "'":
                    i += 1
                    break
                i += 1
            continue

        if ch in "{([":
            stack.append((ch, line))
        elif ch in "})]":
            if not stack or stack[-1][0] != matching[ch]:
                expected = stack[-1][0] if stack else "none"
                errors.append(f"Line {line}: unexpected '{ch}' (open={expected})")
                return errors
            stack.pop()

        i += 1

    if block_comment_depth > 0:
        errors.append("Unterminated block comment")
    for opener, open_line in stack:
        errors.append(f"Line {open_line}: unclosed '{opener}'")
    return errors


class TestMobileV41StructureAndSyntax(unittest.TestCase):
    def test_required_ios_and_android_ui_files_exist(self) -> None:
        for path in IOS_REQUIRED_FILES + ANDROID_REQUIRED_FILES:
            self.assertTrue(path.is_file(), f"Missing required mobile v4.1 UI file: {path}")
            self.assertGreater(path.stat().st_size, 200, f"Unexpectedly empty file: {path}")

    def test_balanced_syntax_delimiters_for_all_swift_and_kotlin_files(self) -> None:
        swift_files = sorted(IOS_DIR.rglob("*.swift"))
        kotlin_files = sorted(list(ANDROID_DIR.rglob("*.kt")) + list(ANDROID_DIR.rglob("*.kts")))
        self.assertGreaterEqual(len(swift_files), 7)
        self.assertGreaterEqual(len(kotlin_files), 7)

        for sf in swift_files:
            errs = check_balanced_delimiters(sf.read_text(encoding="utf-8"), is_swift=True)
            self.assertEqual(errs, [], f"Delimiter error(s) in {sf.relative_to(REPO)}: {errs}")

        for kf in kotlin_files:
            errs = check_balanced_delimiters(kf.read_text(encoding="utf-8"), is_swift=False)
            self.assertEqual(errs, [], f"Delimiter error(s) in {kf.relative_to(REPO)}: {errs}")

    def test_ios_target_avoids_ios17_only_apis_and_inout_canvas_bugs(self) -> None:
        for sf in IOS_REQUIRED_FILES:
            src = sf.read_text(encoding="utf-8")
            self.assertNotIn("@Observable", src, f"iOS 17-only @Observable in {sf.name} breaks .iOS(.v16)")
            self.assertNotIn("ContentUnavailableView", src, f"iOS 17-only ContentUnavailableView in {sf.name}")
            self.assertNotIn(".sensoryFeedback", src, f"iOS 17-only .sensoryFeedback in {sf.name}")
            self.assertNotIn("inout GraphicsContext", src, f"SwiftUI Canvas context is immutable in {sf.name}")


class TestSilicaReticleDesignParity(unittest.TestCase):
    def test_shared_silica_hex_token_parity_between_ios_and_android(self) -> None:
        ios_theme = (IOS_UI_DIR / "SilicaTheme.swift").read_text(encoding="utf-8")
        android_theme = (ANDROID_UI_DIR / "SilicaTheme.kt").read_text(encoding="utf-8")

        for token_name, hex_val in SHARED_SILICA_HEX_TOKENS.items():
            self.assertIn(hex_val, ios_theme, f"iOS SilicaTheme.swift missing {token_name} ({hex_val})")
            self.assertIn(hex_val, android_theme, f"Android SilicaTheme.kt missing {token_name} ({hex_val})")
            compose_argb = "0xFF" + hex_val.lstrip("#")
            self.assertIn(
                compose_argb,
                android_theme,
                f"Android SilicaTheme.kt missing Compose Color({compose_argb}) for {token_name}",
            )

    def test_dark_light_themes_and_tabular_numeric_typography(self) -> None:
        ios_theme = (IOS_UI_DIR / "SilicaTheme.swift").read_text(encoding="utf-8")
        android_theme = (ANDROID_UI_DIR / "SilicaTheme.kt").read_text(encoding="utf-8")

        for tok in ("SilicaAppearance", "case dark", "case light", "ColorScheme", ".monospacedDigit()"):
            self.assertIn(tok, ios_theme, f"Missing iOS theme/tabular token: {tok}")

        for tok in (
            "SilicaThemeMode",
            "darkColorScheme",
            "lightColorScheme",
            "LocalSilicaColors",
            "CompositionLocalProvider",
            'fontFeatureSettings = "tnum"',
            "FontFamily.Monospace",
        ):
            self.assertIn(tok, android_theme, f"Missing Android theme/tabular token: {tok}")

    def test_chladni_standing_wave_modes_and_reduced_motion_parity(self) -> None:
        ios_wave = (IOS_UI_DIR / "ChladniWaveView.swift").read_text(encoding="utf-8")
        android_wave = (ANDROID_UI_DIR / "ChladniWaveCanvas.kt").read_text(encoding="utf-8")

        for m, n in ((2, 3), (3, 5), (4, 5), (3, 7)):
            self.assertIn(f"ChladniMode(m: {m}, n: {n})", ios_wave)
            self.assertIn(f"ChladniMode({m}, {n})", android_wave)

        for tok in ("TimelineView", "Canvas(", "accessibilityReduceMotion", "onTapGesture", "staticPhase"):
            self.assertIn(tok, ios_wave, f"Missing iOS Chladni capability: {tok}")

        for tok in (
            "Canvas(",
            "ANIMATOR_DURATION_SCALE",
            "isReducedMotionEnabled",
            "STATIC_PHASE",
            ".clickable",
            "HapticFeedbackType",
        ):
            self.assertIn(tok, android_wave, f"Missing Android Chladni capability: {tok}")

    def test_silicon_roof_gauge_vernier_and_slc_honesty_parity(self) -> None:
        ios_gauge = (IOS_UI_DIR / "SiliconRoofGaugeView.swift").read_text(encoding="utf-8")
        android_gauge = (ANDROID_UI_DIR / "SiliconRoofGauge.kt").read_text(encoding="utf-8")

        for tok in (
            "floorPercent: Double = 99.0",
            "goalPercent: Double = 99.9",
            "vernierMinPercent: Double = 98.0",
            "vernierMaxPercent: Double = 100.0",
            "floor 99.0",
            "goal 99.9",
            "\"DRAM\"",
            "\"*SLC\"",
            "GB/s",
            "t/s",
            "thermalState",
        ):
            self.assertIn(tok, ios_gauge, f"Missing iOS SiliconRoofGaugeView token: {tok}")

        for tok in (
            "FLOOR_PERCENT: Float = 99.0f",
            "GOAL_PERCENT: Float = 99.9f",
            "VERNIER_MIN_PERCENT: Float = 98.0f",
            "VERNIER_MAX_PERCENT: Float = 100.0f",
            "floor 99.0",
            "goal 99.9",
            "\"DRAM\"",
            "\"*SLC\"",
            "GB/s",
            "t/s",
            "Vulkan 1.4",
            "NNAPI",
        ):
            self.assertIn(tok, android_gauge, f"Missing Android SiliconRoofGauge token: {tok}")

    def test_accessibility_haptics_and_edge_to_edge_navigation(self) -> None:
        ios_all = "\n".join(p.read_text(encoding="utf-8") for p in IOS_REQUIRED_FILES)
        android_all = "\n".join(p.read_text(encoding="utf-8") for p in ANDROID_REQUIRED_FILES)

        for tok in (
            "accessibilityLabel",
            "accessibilityHint",
            "accessibilityValue",
            "UISelectionFeedbackGenerator",
            "UIImpactFeedbackGenerator",
            "UINotificationFeedbackGenerator",
            "TabView",
            '"Chat"',
            '"Silicon"',
            '"Models"',
        ):
            self.assertIn(tok, ios_all, f"Missing iOS accessibility/nav token: {tok}")

        for tok in (
            "contentDescription",
            "stateDescription",
            "WindowInsets.safeDrawing",
            "statusBarsPadding()",
            "navigationBarsPadding()",
            "imePadding()",
            "NavigationBar",
            '"Chat"',
            '"Silicon"',
            '"Models"',
        ):
            self.assertIn(tok, android_all, f"Missing Android accessibility/insets/nav token: {tok}")

    def test_zero_corny_rune_or_sand_codenames_in_mobile_ui(self) -> None:
        for path in IOS_REQUIRED_FILES + ANDROID_REQUIRED_FILES:
            lower = path.read_text(encoding="utf-8").lower()
            for term in BANNED_CODENAME_TERMS:
                self.assertNotIn(term, lower, f"Disallowed corny term {term!r} found in {path.relative_to(REPO)}")

    def test_android_offline_dictation_parity(self):
        app = (ANDROID_UI_DIR / "SandruneMobileApp.kt").read_text()
        controller = (ANDROID_UI_DIR / "LocalSpeechDictation.kt").read_text()
        state = (ANDROID_UI_DIR / "SandruneMobileState.kt").read_text()
        manifest = (ANDROID_DIR / "src/main/AndroidManifest.xml").read_text()
        self.assertIn("android.permission.RECORD_AUDIO", manifest)
        self.assertIn("android.speech.RecognitionService", manifest)
        self.assertEqual(app.count("permission.launch("), 1)
        self.assertIn("speech.start(draft) { permission.launch(", app)
        for token in ("Build.VERSION.SDK_INT < 31", "isOnDeviceRecognitionAvailable(context)",
                      "createOnDeviceSpeechRecognizer(context)", "EXTRA_PREFER_OFFLINE, true",
                      "EXTRA_PARTIAL_RESULTS, true", "originalDraft = draft", "update(originalDraft)",
                      "++generation", "old?.destroy()", "old?.cancel()", "abandonAudioFocusRequest",
                      "change < 0", "if (final) finalizedSegments.add(text)", "if (final) interrupt()", "local.stopListening()",
                      "handler.postDelayed(timeout, 3000L)", "handler.removeCallbacks",
                      "ERROR_RECOGNIZER_BUSY", "ERROR_INSUFFICIENT_PERMISSIONS"):
            self.assertIn(token, controller)
        self.assertIn("acceptSpeechResult(sessionId, activeSessionId, finalizeTimeout != null, final)", controller)
        self.assertIn("sessionId == activeSessionId && (!finishing || final)", state)
        self.assertLess(controller.index("activeSessionId = null"), controller.index("old?.cancel()"))
        self.assertIn("finalizedSegments + activeInterim", state)
        self.assertIn("originalDraft + separator + tail", state)
        for token in ("ON_PAUSE -> speech.pause()", "ON_STOP -> speech.interrupt()", "onDispose",
                      "if (value.text != draft.text) speech.interrupt()", "speech.cancel()", '"Stop" else "Mic"'):
            self.assertIn(token, app)
        cancel, send = app.split('key("cancel")', 1)[1].split('key("send")', 1)
        self.assertIn("speech.cancel()", cancel)
        self.assertNotIn("onSend", cancel)
        self.assertIn("if (!speech.active) onSend()", send)
        self.assertNotIn("speech.cancel()", send)
        self.assertLess(controller.index("focus = null"), controller.index("abandonAudioFocusRequest"))
        self.assertIn("runCatching { audio?.abandonAudioFocusRequest", controller)
        graceful = controller.split("fun stop()", 1)[1].split("fun interrupt(", 1)[0]
        self.assertIn("local.stopListening()", graceful)
        self.assertNotIn("activeSessionId = null", graceful)
        self.assertNotRegex(controller, r"createSpeechRecognizer|onSend|println|Log\.|java.io|https?:")

    def test_local_gguf_file_picker_parity_ios_and_android(self) -> None:
        ios_state = (IOS_UI_DIR / "SandruneMobileState.swift").read_text(encoding="utf-8")
        ios_app = (IOS_UI_DIR / "SandruneMobileAppView.swift").read_text(encoding="utf-8")
        android_state = (ANDROID_UI_DIR / "SandruneMobileState.kt").read_text(encoding="utf-8")
        android_app = (ANDROID_UI_DIR / "SandruneMobileApp.kt").read_text(encoding="utf-8")

        for tok in ("startAccessingSecurityScopedResource", "validateGGUFMagic", "sanitizeImportedFilename", "importLocalModel"):
            self.assertIn(tok, ios_state, f"Missing iOS GGUF import token: {tok}")
        for tok in (".fileImporter(", "UniformTypeIdentifiers", '"Import GGUF"'):
            self.assertIn(tok, ios_app, f"Missing iOS file picker token: {tok}")

        for tok in ("validateGgufMagic", "sanitizeImportedFilename", "importLocalModel", "sandrune_models"):
            self.assertIn(tok, android_state, f"Missing Android GGUF import token: {tok}")
        for tok in ("ActivityResultContracts.OpenDocument()", "rememberLauncherForActivityResult(", '"Import GGUF"'):
            self.assertIn(tok, android_app, f"Missing Android file picker token: {tok}")


class TestBridgePreservationProjectRefsAndHygiene(unittest.TestCase):
    def test_bridge_apis_preserved_and_bound_cleanly(self) -> None:
        ios_engine = (IOS_DIR / "Sources" / "SandruneKit" / "SandruneEngine.swift").read_text(encoding="utf-8")
        ios_state = (IOS_UI_DIR / "SandruneMobileState.swift").read_text(encoding="utf-8")
        for tok in (
            "public actor SandruneEngine",
            "public func load(",
            "public func generate(",
            "public func availableMemoryBytes() async -> UInt64",
            "public func memoryBudget(",
            "public func unload()",
        ):
            self.assertIn(tok, ios_engine)

        for call in ("engine.load(", "engine.generate(", "engine.availableMemoryBytes()", "engine.unload()"):
            self.assertIn(call, ios_state, f"iOS UI ViewModel missing SandruneEngine call: {call}")

        android_engine = (ANDROID_DIR / "kotlin" / "tech" / "kyanitelabs" / "sandrune" / "SandruneEngine.kt").read_text(
            encoding="utf-8"
        )
        android_state = (ANDROID_UI_DIR / "SandruneMobileState.kt").read_text(encoding="utf-8")
        for tok in (
            "class SandruneEngine",
            "fun open(",
            "fun generate(",
            "fun getMemoryInfo(): String",
            "fun queryMemoryInfo(): String",
            "override fun close()",
        ):
            self.assertIn(tok, android_engine)

        for call in ("SandruneEngine.open(", "engine.generate(", "SandruneEngine.queryMemoryInfo()", ".close()"):
            self.assertIn(call, android_state, f"Android UI controller missing SandruneEngine call: {call}")

    def test_package_gradle_and_manifest_references_resolve(self) -> None:
        pkg = (IOS_DIR / "Package.swift").read_text(encoding="utf-8")
        for rel in ("Sources/SandruneKit", "Tests/SandruneKitTests"):
            self.assertIn(f'path: "{rel}"', pkg)
            self.assertTrue((IOS_DIR / rel).is_dir(), f"Broken SwiftPM target path: {rel}")

        gradle = (ANDROID_DIR / "build.gradle.kts").read_text(encoding="utf-8")
        for tok in (
            'namespace = "tech.kyanitelabs.sandrune"',
            "compose = true",
            'kotlinCompilerExtensionVersion = "1.5.14"',
            "androidx.compose:compose-bom:",
            "androidx.compose.material3:material3",
            'manifest.srcFile("src/main/AndroidManifest.xml")',
            'kotlin.srcDirs("kotlin")',
            'path = file("CMakeLists.txt")',
        ):
            self.assertIn(tok, gradle, f"Missing expected Gradle Compose/project entry: {tok}")

        self.assertTrue((ANDROID_DIR / "src/main/AndroidManifest.xml").is_file())
        self.assertTrue((ANDROID_DIR / "kotlin").is_dir())
        self.assertTrue((ANDROID_DIR / "CMakeLists.txt").is_file())

        manifest_root = ET.parse(ANDROID_DIR / "src/main/AndroidManifest.xml").getroot()
        self.assertEqual(manifest_root.tag, "manifest")

    def test_strict_ascii_and_zero_law4_leaks_across_mobile_tree(self) -> None:
        leak_pat = re.compile(r"(?:/home/|/Users/|\bWave\s+[0-9]+[A-Z]?\b)", re.IGNORECASE)
        skip_dirs = {"build", ".gradle", ".build", "__pycache__", ".swiftpm", ".git"}
        source_exts = {
            ".swift", ".kt", ".kts", ".xml", ".py", ".md", ".properties",
            ".sh", ".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm",
            ".modulemap", ".plist", ".xcprivacy", ".txt", ".json", ".yml", ".yaml",
        }
        source_names = {"CMakeLists.txt", ".gitignore", ".gitattributes"}
        checked = 0
        for path in sorted(MOBILE_DIR.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = set(path.relative_to(MOBILE_DIR).parts[:-1])
            if rel_parts & skip_dirs:
                continue
            if path.suffix.lower() not in source_exts and path.name not in source_names:
                continue
            raw = path.read_bytes()
            non_ascii = [b for b in raw if b >= 128]
            self.assertEqual(
                len(non_ascii),
                0,
                f"Non-ASCII byte(s) found in {path.relative_to(REPO)}",
            )
            txt = raw.decode("utf-8")
            if path.resolve() != Path(__file__).resolve():
                m = leak_pat.search(txt)
                self.assertIsNone(
                    m,
                    f"Potential Law-4 leak ({m.group(0) if m else ''}) in {path.relative_to(REPO)}",
                )
            checked += 1
        self.assertGreaterEqual(checked, 20)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
