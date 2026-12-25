#!/usr/bin/env python3
"""Deterministic structural, parity, and hygiene tests for SandRunes v6.0 Mobile GUIs."""

from __future__ import annotations

import ast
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
    ANDROID_UI_DIR / "ChladniWaveCanvas.kt",
    ANDROID_UI_DIR / "SiliconRoofGauge.kt",
    ANDROID_UI_DIR / "SandruneMobileState.kt",
    ANDROID_UI_DIR / "LocalSpeechDictation.kt",
    ANDROID_UI_DIR / "SandruneMobileApp.kt",
]

# Canonical v6.2 mobile palette in declaration order (Kyanite Dichroic Obsidian dark + Sun-Bleached Gypsum light).
PALETTE = {
    "background": ("0B0E12", "F5F1E6"),
    "surface": ("11161D", "FAF8F1"),
    "surfaceHi": ("18202A", "E1DAC7"),
    "surfaceWell": ("070A0D", "EAE4D4"),
    "textPrimary": ("F4EFE2", "12171D"),
    "textMuted": ("AAB6C2", "3C4752"),
    "borderHairline": ("212C38", "CFC6B2"),
    "lineStrong": ("344659", "9C927E"),
    "accentCopper": ("EADBB8", "09586B"),
    "accentBright": ("DFC896", "08634B"),
    "sandGold": ("DFC896", "425900"),
    "euvCyan": ("4BC2D6", "09586B"),
    "roofVerified": ("56D6B4", "08634B"),
    "criticalRed": ("F26B7A", "B4233C"),
    "onAccent": ("0B0E12", "FAF8F1"),
    "textSecondary": ("AAB6C2", "3C4752"),
    "dieBackground": ("070A0D", "FAF8F1"),
    "dieTextPrimary": ("F4EFE2", "12171D"),
    "dieTextSecondary": ("AAB6C2", "3C4752"),
    "dieTextMuted": ("AAB6C2", "3C4752"),
    "diePanelTop": ("18202A", "FAF8F1"),
    "diePanelBottom": ("070A0D", "EAE4D4"),
    "dieDivider": ("212C38", "CFC6B2"),
    "dieTrackFill": ("344659", "9C927E"),
    "slcAmber": ("DFC896", "425900"),
    "slcBadgeText": ("DFC896", "425900"),
    "duneCream": ("EADBB8", "EADBB8"),
    "duneOchre": ("CBE84E", "425900"),
    "duneUmber": ("18202A", "18202A"),
    "focusRing": ("F4EFE2", "12171D"),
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
            self.assertTrue(path.is_file(), f"Missing required mobile v6.0 UI file: {path}")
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
            for symbol in ("@Bindable", ".symbolEffect(", ".contentTransition(.numericText",
                           ".containerRelativeFrame(", ".scrollTargetLayout(", ".scrollPosition(",
                           ".scrollTargetBehavior(", ".smooth(", ".snappy(", ".bouncy(",
                           ".phaseAnimator(", ".keyframeAnimator(", ".visualEffect(", ".onChange(of:initial:"):
                self.assertNotIn(symbol, src)
            self.assertNotRegex(src, r"\.onChange\([^\n]*(?:initial:|\)\s*\{\s*\w+\s*,\s*\w+\s+in)")
            self.assertNotIn("@Observable", src, f"iOS 17-only @Observable in {sf.name} breaks .iOS(.v16)")
            self.assertNotIn("ContentUnavailableView", src, f"iOS 17-only ContentUnavailableView in {sf.name}")
            self.assertNotIn(".sensoryFeedback", src, f"iOS 17-only .sensoryFeedback in {sf.name}")
            self.assertNotIn("inout GraphicsContext", src, f"SwiftUI Canvas context is immutable in {sf.name}")


class TestSilicaReticleDesignParity(unittest.TestCase):
    def test_shared_silica_hex_token_parity_between_ios_and_android(self) -> None:
        ios_theme = (IOS_UI_DIR / "SilicaTheme.swift").read_text(encoding="utf-8")
        android_theme = (ANDROID_UI_DIR / "SilicaTheme.kt").read_text(encoding="utf-8")

        self.assertEqual(len(PALETTE), 30)
        for index, mode in enumerate(("dark", "light")):
            swift = ios_theme.split(f"static let {mode} = SilicaHexPalette(", 1)[1].split("\n    )", 1)[0]
            compose = android_theme.split(f"val {mode.title()}SilicaColors = SilicaColors(", 1)[1].split("\n)", 1)[0]
            for field, pair in PALETTE.items():
                value = pair[index]
                name = re.sub("([A-Z])", r"_\1", field).upper()
                self.assertIn(f'public let {field}Hex: String', ios_theme)
                self.assertIn(f'{field}Hex: "#{value}"', swift)
                self.assertIn(f'{field}: Color {{ Color(silicaHex: hex.{field}Hex)', ios_theme)
                self.assertIn(f'{mode.upper()}_{name} = "#{value}"', android_theme)
                if f'{field} = Color(' in compose:
                    self.assertIn(f'{field} = Color(0xFF{value})', compose)
                else:
                    self.assertIn(f'{field}: Color get() = if (isDark) Color(0xFF{pair[0]}) '
                                  f'else Color(0xFF{pair[1]})', android_theme)
            for field in ("copper", "euvCyan", "roofOk", "fault", "gold", "line"):
                alpha = 0.12 if index else (0.14 if field == "euvCyan" else 0.16)
                name = re.sub("([A-Z])", r"_\1", field).upper()
                self.assertIn(f'public let {field}SoftAlpha: Double', ios_theme)
                self.assertIn(f'{field}SoftAlpha: {alpha}', swift)
                self.assertIn(f'{mode.upper()}_{name}_SOFT_ALPHA = {alpha}f', android_theme)
        self.assertNotIn("SilicaHexPalette.dark.", ios_theme)

    def test_ceramic_plate_motion_and_instrument(self) -> None:
        for files in (IOS_REQUIRED_FILES, ANDROID_REQUIRED_FILES):
            wave, gauge = (f.read_text() for f in files[1:3])
            self.assertNotRegex(wave + gauge, r"(?i)Color\.black|0xff[0-9a-f]{6}|#[0-9a-f]{6}")
            for token in ("dieBackground", "dieTextPrimary", "euvCyan", "5500", "abs(z)",
                          "gu*gu + gv*gv", "Pause ", "Resume "):
                self.assertIn(token, wave)
            for token in ("270", "135", "accentCopper", "euvCyan", "clampedFullFraction"):
                self.assertIn(token, gauge)
        swift = IOS_REQUIRED_FILES[1].read_text()
        kotlin = ANDROID_REQUIRED_FILES[1].read_text()
        self.assertIn(".allowsHitTesting(isInteractive && !reduceMotion)", swift)
        self.assertIn("guard isInteractive && !paused && !reduceMotion else { return }", swift)
        self.assertIn("LaunchedEffect(reduceMotion, isInteractive)", kotlin)
        self.assertIn("if (reduceMotion || paused || !isInteractive) return@LaunchedEffect", kotlin)
        self.assertIn("0..<12", IOS_REQUIRED_FILES[2].read_text())
        self.assertIn("repeat(12)", ANDROID_REQUIRED_FILES[2].read_text())

    def test_gauge_spoken_summary_parity(self) -> None:
        swift = IOS_REQUIRED_FILES[2].read_text().split("public var accessibilitySummary:", 1)[1].split("#if", 1)[0]
        kotlin = ANDROID_REQUIRED_FILES[2].read_text().split("val accessibilitySummary:", 1)[1].split("fun build", 1)[0]
        expected = ["Memory roof %.1f percent.", "Memory roof unavailable.", "using",
                    "%.1f gigabytes per second.", "Bandwidth unavailable.", "%.1f tokens per second.",
                    "System-level cache assisted.", "Direct DRAM path.",
                    "Floor 99.0 percent. Goal 99.9 percent.", "Thermal state"]
        for source in (swift, kotlin):
            phrases = re.findall(r'"([^"]*)"', source)
            start = phrases.index(expected[0])
            self.assertEqual(phrases[start:start + len(expected)], expected)
            self.assertIn('deviceName, kernelName, "using", backend', source)
        self.assertIn('joined(separator: " ")', swift)
        self.assertIn('joinToString(" ")', kotlin)
        self.assertIn("thermalLevel.label", swift)
        self.assertIn("thermalCelsius", kotlin)

    def test_dictation_only_updates_the_draft(self) -> None:
        ios = IOS_REQUIRED_FILES[-1].read_text()
        android = ANDROID_REQUIRED_FILES[-1].read_text()
        self.assertIn("dictate($viewModel.promptDraft)", ios)
        callback = android.split("LocalSpeechDictation(context) { value ->", 1)[1].split("}", 1)[0]
        self.assertIn("draft = value", callback)
        self.assertIn("onPromptChange(value.text)", callback)
        self.assertNotIn("onSend", callback)
        self.assertIn("sandruneDictation", ios)

    def test_rune_paths_are_identical_and_chamfered(self) -> None:
        ios = IOS_REQUIRED_FILES[-1].read_text()
        android = ANDROID_REQUIRED_FILES[-1].read_text()
        swift = ios.split("static let paths: [[[Int]]] = ", 1)[1].split("\n    ]", 1)[0] + "]"
        kotlin = android.split("private val runePaths = ", 1)[1].split("\n)", 1)[0] + ")"
        paths = ast.literal_eval(swift)
        self.assertEqual(paths, ast.literal_eval(re.sub(r"(?:listOf|intArrayOf)\(", "[", kotlin).replace(")", "]")))
        self.assertEqual(len(paths), 5)
        for rune in paths:
            for line in rune:
                self.assertEqual(len(line) % 2, 0)
                for i in range(2, len(line), 2):
                    dx, dy = abs(line[i]-line[i-2]), abs(line[i+1]-line[i-1])
                    self.assertTrue(dx == dy or not dx or not dy)
        for app in (ios, android):
            self.assertIn('"Roof", "Chat", "Models", "Code", "Evolve"', app)
            self.assertIn("active ==", app)

    def test_trace_is_display_only_and_memory_is_segmented(self) -> None:
        for files in (IOS_REQUIRED_FILES, ANDROID_REQUIRED_FILES):
            app = files[-1].read_text()
            trace = app.split("private struct AgentOutput" if files is IOS_REQUIRED_FILES
                              else "private fun AgentOutput", 1)[1].split("private fun sparkline", 1)[0]
            for token in ("reasoningText", "expanded", "<THINKING TRACE>", " tok", "euvCyan", "text"):
                self.assertIn(token, trace)
            self.assertNotRegex(trace, r"\b(?:execute|eval|generate|sendPrompt)\(")
            for token in ("sr.roof(", "WaferCursor", "0x2800", "sparkline", "MemoryRail",
                          "SandruneStreamSnapshot", "reasoningTokenCount", "StreamingOutput",
                          "stream?.reasoningText", "stream?.text"):
                self.assertIn(token, app)
            self.assertRegex(app, r"(?:repeat\(16\)|ForEach\(0\.\.<16)")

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

        for wave, app in ((ios_wave, IOS_REQUIRED_FILES[-1]), (android_wave, ANDROID_REQUIRED_FILES[-1])):
            source = app.read_text()
            for signal in ("roofPct", "thinkingActive", "streamingActive", "voiceListening"):
                self.assertIn(signal, wave)
                self.assertIn(signal, source)
            self.assertNotIn("waveModeIndex", source)
            self.assertNotIn("cycle Chladni", source)
            self.assertIn("togglePause()", wave)
            self.assertIn("frozenMode", wave)

        for tok in (".task(id:", "Canvas {", "accessibilityReduceMotion", "onTapGesture", "staticPhase"):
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
            "WaferRune",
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
            "WaferDock",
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
    def test_android_mesh_failure_logs_never_include_input_or_exception_text(self):
        # Android JSONTokener error messages contain the entire input, including
        # saved peer credentials or model stream text. Log only fixed labels and
        # exception class names; never raw host, URL, body, or message.
        files = {
            ANDROID_UI_DIR.parent / "SandruneMeshClient.kt": (
                "probeNodeManifest resolve failed", "mesh token validation failed",
                "topology resolve failed", "topology JSON parse failed",
                "stream line JSON parse failed",
            ),
            ANDROID_UI_DIR / "SandruneMobileApp.kt": ("failed to restore saved mesh peers",),
            ANDROID_UI_DIR / "SandruneMobileState.kt": ("memory snapshot parse failed",),
        }
        for path, labels in files.items():
            source = path.read_text(encoding="utf-8")
            for label in labels:
                with self.subTest(file=path.name, label=label):
                    lines = [line.strip() for line in source.splitlines()
                             if f'System.err.println("[SandRunes] {label}' in line]
                    self.assertEqual(len(lines), 1)
                    self.assertRegex(
                        lines[0],
                        r'^(?:\.onFailure \{ )?System\.err\.println\("\[SandRunes\] ' + re.escape(label)
                        + r'(?:: \$\{(?:it|err)\.javaClass\.simpleName\})?"\)(?: \})?$',
                    )

    def test_ios_diagnostic_logs_never_include_raw_endpoints_paths_or_error_messages(self):
        # Apple Unified Logging treats NSLog %@ arguments as public unredacted text.
        # Only fixed labels and integer error/status codes are permitted.
        pat = re.compile(
            r'^NSLog\("\[SandRunes\] [A-Za-z0-9 /_-]+(?: \((?:code=%ld|status=%d)\))?"'
            r'(?:, \((?:error|err) as NSError\)\.code|, Int\(status\))?\)$'
        )
        forbidden = ("%@", "localizedDescription", ".host", "canonicalHost", ".path", "peerID", "model.name")
        calls = []
        for path in sorted((IOS_DIR / "Sources").rglob("*.swift")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                stripped = line.strip()
                if "NSLog(" in stripped:
                    calls.append((path.name, lineno, stripped))
        self.assertGreaterEqual(len(calls), 27)
        for name, lineno, stmt in calls:
            with self.subTest(file=name, line=lineno):
                for bad in forbidden:
                    self.assertNotIn(bad, stmt)
                self.assertRegex(stmt, pat)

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
            'id("org.jetbrains.kotlin.plugin.compose")',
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
        skip_dirs = {"build", ".cxx", ".gradle", ".build", "__pycache__", ".swiftpm", ".git"}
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

    def test_tablet_ipad_adaptive_command_deck_parity(self) -> None:
        ios_app = (IOS_UI_DIR / "SandruneMobileAppView.swift").read_text(encoding="utf-8")
        ios_gauge = (IOS_UI_DIR / "SiliconRoofGaugeView.swift").read_text(encoding="utf-8")
        ios_wave = (IOS_UI_DIR / "ChladniWaveView.swift").read_text(encoding="utf-8")
        android_app = (ANDROID_UI_DIR / "SandruneMobileApp.kt").read_text(encoding="utf-8")
        android_gauge = (ANDROID_UI_DIR / "SiliconRoofGauge.kt").read_text(encoding="utf-8")
        android_wave = (ANDROID_UI_DIR / "ChladniWaveCanvas.kt").read_text(encoding="utf-8")

        # Width + height intrinsic viewport adaptation (portrait, landscape, phone landscape, iPad/tablet; zero device-name branching).
        self.assertIn("tabletLayoutMinWidth: CGFloat = 720", ios_app)
        self.assertIn("phoneLandscapeMaxHeight: CGFloat = 520", ios_app)
        self.assertIn("useTwoPane", ios_app)
        self.assertIn("isLandscapeTablet", ios_app)
        self.assertIn("isCompactHeight", ios_app)
        self.assertIn("AnyLayout(HStackLayout(spacing: 0))", ios_app)
        self.assertNotIn("userInterfaceIdiom", ios_app)

        self.assertIn("BoxWithConstraints", android_app)
        self.assertIn("widthDp >= 720f", android_app)
        self.assertIn("useTwoPane", android_app)
        self.assertIn("isLandscapeTablet", android_app)
        self.assertIn("isCompactHeight", android_app)
        self.assertIn("movableContentOf<", android_app)
        self.assertIn("rememberSaveable", android_app)

        # v6.2 Kyanite Dichroic Obsidian dark neutrals stay cool graphite/obsidian (zero brown/orange R > B drift).
        for neutral in ("background", "surface", "surfaceHi", "surfaceWell", "borderHairline", "lineStrong"):
            hx = PALETTE[neutral][0]
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            self.assertLessEqual(r, g, f"Dark neutral {neutral} (#{hx}) must stay v6.2 obsidian graphite (R <= G)")
            self.assertLessEqual(g, b, f"Dark neutral {neutral} (#{hx}) must stay v6.2 kyanite obsidian (G <= B)")

        # Physical Chladni grain morphing preserves grains across mode transitions + Dynamic Type min-height labels.
        self.assertNotIn(".task(id: mode)", ios_wave)
        self.assertNotIn(".frame(height: 48)", ios_wave)
        self.assertNotIn("remember(activeMode)", android_wave)
        self.assertNotIn(".height(48.dp)", android_wave)

        # Spring-gliding radial arc & vernier animations (disabled under Reduce Motion) + flush PCB bus docking.
        self.assertIn("RoofArcShape", ios_gauge)
        self.assertIn("reduceMotion ? nil : .spring", ios_gauge)
        self.assertIn("busStartX:", ios_gauge)
        self.assertIn("animateFloatAsState", android_gauge)
        self.assertIn("if (reduceMotion) snap() else spring", android_gauge)
        self.assertIn("usableW", android_gauge)

        # Photolithography hero, hardware telemetry strip, monolith art, split chat sidecar, and structured Code/Evolve.
        for tok in (
            "waferNavRail",
            "wideCommandHeader",
            "chatSiliconSidecar",
            "hardwareTelemetryStrip",
            "SilicaMonolithStrip",
            "editorialAnalysisCard",
            "LIVE SILICON TELEMETRY",
            "LOCAL MODEL SWITCHER",
            "CODE MODE / LOCAL ROOF RECEIPTS",
            "EVOLVE / LOCAL THROUGHPUT HISTORY",
            "0-based scale",
            "LIVE STREAM & TRACE MONITOR",
            "viewport: viewport",
        ):
            self.assertIn(tok, ios_app, f"Missing iOS iPad/tablet token: {tok}")

        for tok in (
            "WaferNavRail",
            "WideCommandHeader",
            "HardwareTelemetryStrip",
            "SilicaMonolithStrip",
            "LIVE SILICON TELEMETRY",
            "LOCAL MODEL SWITCHER",
            "CODE MODE / LOCAL ROOF RECEIPTS",
            "EVOLVE / LOCAL THROUGHPUT HISTORY",
            "0-based scale",
            "LIVE STREAM & TRACE MONITOR",
            "viewport = vp",
            "horizontalScroll(rememberScrollState())",
        ):
            self.assertIn(tok, android_app, f"Missing Android tablet token: {tok}")

        # Full Photolithography Hero + 3-tier optical Chladni wafer plate + finite stageHeight clamping.
        for src in (ios_gauge, android_gauge):
            self.assertIn("drawDune", src)
            self.assertIn("stageHeight", src)
            self.assertIn("360", src)
            self.assertIn("184", src)
            self.assertIn("ViewThatFits" if src is ios_gauge else "maxWidth >= 520.dp", src)
        for src in (ios_wave, android_wave):
            self.assertIn("energy", src)
            self.assertIn("minorStep", src)

        # Single-NavigationStack iOS identity preservation + Android rememberSaveable pause state.
        self.assertIn("SilicaNavBarVisibilityModifier", ios_app)
        self.assertIn("rememberSaveable", android_wave)

        # Static symbol-resolution guard: every referenced SilicaTextStyles.* / SilicaTypography.* member must exist.
        android_theme = (ANDROID_UI_DIR / "SilicaTheme.kt").read_text(encoding="utf-8")
        ios_theme = (IOS_UI_DIR / "SilicaTheme.swift").read_text(encoding="utf-8")
        kt_styles = set(re.findall(r"\bval\s+([A-Za-z0-9_]+)\s*=\s*TextStyle\(", android_theme))
        sw_styles = set(re.findall(r"\bpublic\s+static\s+let\s+([A-Za-z0-9_]+)\s*=\s*Font\.", ios_theme))
        for src in (android_app, android_gauge, android_wave):
            for used in re.findall(r"\bSilicaTextStyles\.([A-Za-z0-9_]+)", src):
                self.assertIn(used, kt_styles, f"Unresolved Kotlin SilicaTextStyles.{used}")
        for src in (ios_app, ios_gauge, ios_wave):
            for used in re.findall(r"\bSilicaTypography\.([A-Za-z0-9_]+)", src):
                self.assertIn(used, sw_styles, f"Unresolved Swift SilicaTypography.{used}")

        # Zero hardcoded hex colors or Color.black in any app/gauge/wave UI file.
        for src in (ios_app, ios_gauge, ios_wave, android_app, android_gauge, android_wave):
            self.assertNotRegex(src, r"(?i)Color\.black|0xff[0-9a-f]{6}|#[0-9a-f]{6}")

    def test_ascii_frame_and_background_parity(self) -> None:
        ios_theme = (IOS_UI_DIR / "SilicaTheme.swift").read_text(encoding="ascii")
        ios_app = (IOS_UI_DIR / "SandruneMobileAppView.swift").read_text(encoding="ascii")
        android_theme = (ANDROID_UI_DIR / "SilicaTheme.kt").read_text(encoding="ascii")
        android_app = (ANDROID_UI_DIR / "SandruneMobileApp.kt").read_text(encoding="ascii")

        for sym in ("SilicaAsciiBackground", "SilicaAsciiHeaderRail", "SilicaAsciiCornerOverlay"):
            self.assertIn(sym, ios_theme, f"Missing iOS ASCII primitive: {sym}")
        self.assertIn("SilicaAsciiBackground()", ios_app)
        self.assertIn("SilicaAsciiHeaderRail(", ios_app)
        # Ensure no opaque legacy tab backgrounds occlude the iOS ASCII backdrop.
        self.assertNotIn(".background(theme.background)", ios_app)
        self.assertNotIn(".background(theme.background.ignoresSafeArea())", ios_app)

        for sym in ("fun SilicaAsciiBackground(", "fun SilicaAsciiHeaderRail(", "fun Modifier.silicaAsciiFrame("):
            self.assertIn(sym, android_theme, f"Missing Android ASCII primitive: {sym}")
        self.assertIn(".clearAndSetSemantics {}", android_theme)
        self.assertIn("SilicaAsciiBackground(", android_app)
        self.assertIn('SilicaAsciiHeaderRail(title = "Live Stream", rightTag = "SSE")', android_app)
        self.assertIn('SilicaAsciiHeaderRail(title = "Active Model", rightTag = "GGUF")', android_app)
        self.assertIn(".silicaAsciiFrame(", android_app)
        self.assertIn("containerColor = Color.Transparent", android_app)

    def test_mobile_mesh_security_contracts(self) -> None:
        ios_mesh = (IOS_DIR / "Sources/SandruneKit/Mesh/SandruneMesh.swift").read_text(encoding="ascii")
        android_mesh = (ANDROID_DIR / "kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt").read_text(encoding="ascii")

        # Mobile parity: transport parity on DNS pinning + LAN-only mDNS/NSD discovery.
        self.assertIn('canon.hasSuffix(".ts.net") && checked.transport != .tailnet', ios_mesh)
        self.assertIn('canon.hasSuffix(".local") && checked.transport != .lan', ios_mesh)
        self.assertIn("classified.transport == .lan", ios_mesh)
        self.assertIn("vTransport == MeshTransport.TAILNET", android_mesh)
        self.assertIn("vTransport == MeshTransport.LAN", android_mesh)
        self.assertIn("if (transport != MeshTransport.LAN) return", android_mesh)

        # Bounded SSE line + total caps on iOS and Android; no unbounded bytes.lines/session.data/BufferedReader.readLine.
        non_comment_ios = "\n".join(ln for ln in ios_mesh.splitlines() if not ln.strip().startswith("//"))
        self.assertNotIn("bytes.lines", non_comment_ios)
        self.assertNotIn("session.data(for:", non_comment_ios)
        self.assertIn("maxSSELineBytes = 65_536", ios_mesh)
        self.assertIn("maxSSETotalBytes = 4 * 1024 * 1024", ios_mesh)
        self.assertIn("maxProbeBytes = 262_144", ios_mesh)
        self.assertNotIn("BufferedReader", android_mesh)
        self.assertIn("class BoundedInputStream", android_mesh)
        self.assertIn("fun readBoundedLine(", android_mesh)

        # iOS pinned HTTPS: timeout + .waiting/.cancelled handling + TXT control-char/length sanitization.
        self.assertIn("DispatchWorkItem", ios_mesh)
        self.assertIn("case .waiting(let err):", ios_mesh)
        self.assertIn("case .cancelled:", ios_mesh)
        self.assertIn(".prefix(128)", ios_mesh)

        # Android NSD node beacon probe offloaded to bounded background executor.
        self.assertIn("ThreadPoolExecutor(", android_mesh)
        self.assertIn("probeExecutor.execute", android_mesh)

        # iOS fail-closed unknown role decode, httpShouldSetCookies = false, URLRequest token sanitization.
        self.assertIn("DecodingError.dataCorruptedError", ios_mesh)
        self.assertIn("cfg.httpShouldSetCookies = false", ios_mesh)
        self.assertIn("sanitizeBearerToken(", ios_mesh)

        # iOS parses pinned-HTTPS SSE on raw UTF-8 bytes (0x0A) and strips 0x0D per line, so
        # CRLF-framed events are never merged by String's "\r\n" grapheme clustering; a trailing
        # CR is excluded from both the pinned and URLSession 64 KiB line caps.
        self.assertIn("for byte in respBody", ios_mesh)
        self.assertIn("(sseLine.last == 0x0D) ? sseLine.dropLast() : sseLine", ios_mesh)
        self.assertIn("(sseLine.last == 0x0D) ? sseLine.count - 1 : sseLine.count", ios_mesh)
        self.assertIn("(lineBuffer.last == 0x0D) ? lineBuffer.count - 1 : lineBuffer.count", ios_mesh)

        # iOS cancels the pinned-TLS connection and timeout work item when the Swift Task is cancelled.
        self.assertIn("withTaskCancellationHandler", ios_mesh)
        self.assertIn("PinnedHTTPSRequestController", ios_mesh)

        # Android readBoundedLine exempts AT MOST one trailing CR immediately before LF, so repeated
        # CR cannot bypass maxChars and an unterminated trailing CR at EOF fails closed.
        bounded_body = android_mesh.split("private fun readBoundedLine(", 1)[1].split("fun startLanDiscovery(", 1)[0]
        self.assertEqual(bounded_body.count('throw IllegalStateException("SSE line exceeded safety cap")'), 3)
        self.assertIn(
            "if (sb.length > maxChars + 1 || (sb.length == maxChars + 1 && ch != '\\r'.code)) {",
            bounded_body,
        )
        self.assertNotIn("sb.length >= maxChars", bounded_body)
        # EOF guard -> LF guard -> append guard, in that order.
        self.assertLess(bounded_body.index("if (ch < 0)"), bounded_body.index("if (ch == '\\n'.code)"))
        self.assertLess(bounded_body.index("if (ch == '\\n'.code)"), bounded_body.index("sb.append(ch.toChar())"))
        eof_branch = bounded_body.split("if (ch < 0) {", 1)[1].split("sawAny = true", 1)[0]
        self.assertIn("if (sb.length > maxChars) {", eof_branch)

        # Android startLanDiscovery captures ONE generation and fences both NSD browsers against it,
        # and no late failure from a superseded session may cancel the newer one.
        lan_body = android_mesh.split("fun startLanDiscovery(", 1)[1].split("fun stopLanDiscovery(", 1)[0]
        self.assertEqual(lan_body.count("val sessionGen = discoveryGeneration.incrementAndGet()"), 1)
        self.assertNotIn("val gen = discoveryGeneration.get()", lan_body)
        self.assertNotIn("discoveryGeneration.get() != gen", lan_body)
        self.assertGreaterEqual(lan_body.count("discoveryGeneration.get() != sessionGen"), 7)
        self.assertEqual(lan_body.count("if (discoveryGeneration.get() == sessionGen) stopLanDiscovery()"), 4)

        # iOS PinnedHTTPSRequestController uses explicit self in the send completion, and the
        # URLSession EOF flush rejects an over-cap unterminated line before it is parsed.
        pinned = ios_mesh.split("PinnedHTTPSRequestController", 1)[1]
        send_block = pinned.split(
            "conn.send(content: request, completion: .contentProcessed {", 1
        )[1].split("})", 1)[0]
        self.assertIn("self.finishLocked(.failure(err))", send_block)
        self.assertIn("self.receiveMoreLocked()", send_block)
        self.assertIn("if !done && lineBuffer.count > Self.maxSSELineBytes {", ios_mesh)

    def test_mobile_v62_semantic_roles_and_documents_engram_contract(self) -> None:
        ios_theme = (IOS_UI_DIR / "SilicaTheme.swift").read_text(encoding="ascii")
        ios_app = (IOS_UI_DIR / "SandruneMobileAppView.swift").read_text(encoding="ascii")
        ios_state = (IOS_UI_DIR / "SandruneMobileState.swift").read_text(encoding="ascii")
        ios_gauge = (IOS_UI_DIR / "SiliconRoofGaugeView.swift").read_text(encoding="ascii")
        ios_wave = (IOS_UI_DIR / "ChladniWaveView.swift").read_text(encoding="ascii")
        ios_dev = (IOS_UI_DIR / "SandruneDeviceView.swift").read_text(encoding="ascii")

        and_theme = (ANDROID_UI_DIR / "SilicaTheme.kt").read_text(encoding="ascii")
        and_app = (ANDROID_UI_DIR / "SandruneMobileApp.kt").read_text(encoding="ascii")
        and_state = (ANDROID_UI_DIR / "SandruneMobileState.kt").read_text(encoding="ascii")
        and_gauge = (ANDROID_UI_DIR / "SiliconRoofGauge.kt").read_text(encoding="ascii")
        and_wave = (ANDROID_UI_DIR / "ChladniWaveCanvas.kt").read_text(encoding="ascii")

        # Shift-left #287: petrol interactive chrome, static substrate, finite Chladni, themed modals, no v6.0 shell.
        self.assertIn(".tint(theme.euvCyan)", ios_app)
        self.assertNotIn(".tint(theme.accentCopper)", ios_app)
        self.assertNotIn("Silica Reticle v6.0", ios_app)
        self.assertNotIn("Silica Reticle v6.0", and_app)
        self.assertNotIn("Form {", ios_app)
        self.assertNotIn(".foregroundColor(.red)", ios_app)
        self.assertNotIn(".foregroundColor(.secondary)", ios_app)
        self.assertNotIn("TimelineView(", ios_theme)
        self.assertNotIn("while (true)", and_theme)
        self.assertNotIn("while !Task.isCancelled", ios_wave)
        self.assertNotIn("while (true)", and_wave)
        self.assertIn("primary = silicaColors.euvCyan", and_theme)
        self.assertNotIn("primary = silicaColors.accentCopper", and_theme)
        self.assertNotIn("theme.duneOchre.opacity(0.45)", ios_gauge)
        self.assertNotIn("colors.duneOchre.copy(alpha = 0.45f)", and_gauge)
        self.assertIn("SandruneBrandMark", ios_app)

        # Shift-left #286: user-visible Documents/Downloads scanning + foreground refresh + sibling .keng Engram wiring.
        self.assertIn("userDocumentsDirectory", ios_state)
        self.assertIn("resolveSiblingEngram", ios_state)
        self.assertIn("engramURL: resolvedEngram", ios_state)
        self.assertIn("phase == .active", ios_dev)
        self.assertIn(".refreshable", ios_app)
        self.assertIn("refreshModels()", ios_app)

        self.assertIn("DIRECTORY_DOWNLOADS", and_state)
        self.assertIn("DIRECTORY_DOCUMENTS", and_state)
        self.assertIn("resolveSiblingEngram", and_state)
        self.assertIn("engramPath = resolvedEngram", and_app)
        self.assertIn("Lifecycle.Event.ON_RESUME", and_app)

        # Bet #4 & Bet #5 mobile UI parity (Zero-Swap Envelope + Fleet Planner / Failover Drill)
        for ios_tok in ("02C // ZERO-SWAP ENVELOPE", "03B // FLEET PLANNER & FAILOVER DRILL", "TP >=40G:"):
            self.assertIn(ios_tok, ios_app)
        for and_tok in ("02C // ZERO-SWAP ENVELOPE", "03B // FLEET PLANNER & FAILOVER DRILL", "TP >=40G:"):
            self.assertIn(and_tok, and_app)
        self.assertIn("FITS_IN_VRAM_ZERO_SWAP", ios_state)
        self.assertIn("FITS_IN_VRAM_ZERO_SWAP", and_state)
        self.assertIn("evaluateFleetPlan", ios_state)
        self.assertIn("evaluateMobileFleetPlan", and_state)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
